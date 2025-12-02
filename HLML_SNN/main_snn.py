import os
import time
from types import SimpleNamespace
from typing import List, Tuple, Dict

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import yaml

from param_manager import ParamManager
from model.snn_model import create_snn_model
from model.snn_meta_hb import MetaLearner
from dataloader.cifar10 import split_cifar10_tasks


class ContinualTrainer:

    def __init__(self, config: SimpleNamespace):
        self.cfg = config

        self.param_manager = ParamManager(self.cfg)
        self.param_manager.save_config()

        self.device = torch.device(
            f"cuda:{self.cfg.gpu_id}" if torch.cuda.is_available() else "cpu"
        )

        dataset_name = self.cfg.dataset.lower()
        if dataset_name == "cifar10":
            self.tasks = split_cifar10_tasks(self.cfg.num_tasks, seed=self.cfg.seed)
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}. Only 'cifar10' is supported.")

        print(f"{dataset_name.upper()} task split (classes): {self.tasks}")

        self.model = create_snn_model(
            input_dim=self.cfg.input_dim,
            hidden_dims=list(map(int, self.cfg.hidden_dims.split(","))),
            output_dim=self.cfg.classes_per_task,
            num_timesteps=self.cfg.num_timesteps,
        ).to(self.device)

        self.meta_learner = MetaLearner(
            model=self.model,
            meta_lr=self.cfg.meta_lr,
            inner_steps=self.cfg.inner_steps,
            hebbian_lr=self.cfg.hebbian_lr,
            hebbian_decay=self.cfg.hebbian_decay,
            device=self.device,
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.meta_learner.meta_optimizer,
            T_0=self.cfg.epochs_per_task,
            T_mult=1,
            eta_min=self.cfg.min_meta_lr,
        )

        self.writer = SummaryWriter(log_dir=self.param_manager.result_dir)

        self.task_initial_val_accs: List[float] = []
        self.final_test_accs: List[float] = []
        self.test_accuracy_matrix: List[List[float]] = []
        self.total_avg_test_acc: float = 0.0

        self.task_losses: List[List[float]] = []
        self.task_training_times: List[float] = []
        self.cumulative_times: List[float] = []
        self.epoch_accuracies: List[List[float]] = []
        self.early_stopping_epochs: List[int] = []
        self.learning_rates: List[float] = []

        self.early_stop_patience = getattr(self.cfg, "early_stop_patience", 100)
        self.early_stop_min_delta = getattr(self.cfg, "early_stop_min_delta", 0.0001)
        self.best_val_metrics = {}
        self.best_model_params = {}

        self.initial_total_parameters = self._count_parameters()
        print(f"Initial total model parameters: {self.initial_total_parameters:,}")

        self.features_root = self.cfg.features_root
        self.task_support_sets: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def _count_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def _remap_global_to_local(
            self,
            global_labels: np.ndarray,
            task_classes: List[int],
    ) -> np.ndarray:
        mapping = {cls: idx for idx, cls in enumerate(task_classes)}
        return np.array([mapping[label] for label in global_labels])

    def _check_early_stopping(
            self,
            current_val_acc: float,
            task_id: int,
            current_epoch: int,
            current_lr: float
    ) -> Tuple[bool, bool]:

        if task_id not in self.best_val_metrics:
            self.best_val_metrics[task_id] = {
                "best_acc": current_val_acc,
                "best_epoch": current_epoch,
                "no_improve_count": 0
            }

            self.best_model_params[task_id] = {
                "model_params": [p.detach().clone() for p in self.model.parameters()],
                "optimizer_state": self.meta_learner.meta_optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict()
            }
            return False, True

        best_info = self.best_val_metrics[task_id]
        acc_improvement = current_val_acc - best_info["best_acc"]

        if acc_improvement > self.early_stop_min_delta:
            best_info["best_acc"] = current_val_acc
            best_info["best_epoch"] = current_epoch
            best_info["no_improve_count"] = 0
            self.best_model_params[task_id] = {
                "model_params": [p.detach().clone() for p in self.model.parameters()],
                "optimizer_state": self.meta_learner.meta_optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict()
            }
            return False, True
        else:
            best_info["no_improve_count"] += 1
            lr_condition = current_lr <= self.cfg.min_meta_lr and best_info[
                "no_improve_count"] >= self.early_stop_patience // 2
            if best_info["no_improve_count"] >= self.early_stop_patience or lr_condition:
                return True, False
            return False, False

    def _direct_evaluate(self, task_id: int, x_eval: np.ndarray, y_eval: np.ndarray) -> float:

        x_eval_t = torch.from_numpy(x_eval).float().to(self.device)
        y_eval_t = torch.from_numpy(y_eval).long().to(self.device)

        with torch.no_grad():
            params = [p for p in self.model.meta_params]
            params = self.meta_learner._compose_params_with_head(params, task_id)

            logits = self.meta_learner.functional_forward(x_eval_t, params)
            preds = torch.argmax(logits, dim=1)
            acc = (preds == y_eval_t).float().mean().item()

        return acc

    def evaluate_task(
            self,
            task_id: int,
            x_sup: np.ndarray,
            y_sup: np.ndarray,
            x_eval: np.ndarray,
            y_eval: np.ndarray,
    ) -> float:

        self.model.eval()

        fast_params = self.meta_learner.adapt_to_task(
            x_support=x_sup,
            task_id=task_id,
            return_params=True,
        )

        x_eval_t = torch.from_numpy(x_eval).float().to(self.device)
        y_eval_t = torch.from_numpy(y_eval).long().to(self.device)

        with torch.no_grad():
            logits = self.meta_learner.functional_forward(x_eval_t, fast_params)
            preds = torch.argmax(logits, dim=1)
            acc = (preds == y_eval_t).float().mean().item()

        return acc

    def _split_task_data(
            self,
            x: np.ndarray,
            y: np.ndarray,
            val_ratio: float = 0.2,
            support_ratio: float = 0.2,
            seed: int = 42,
    ) -> Tuple[np.ndarray, ...]:
        np.random.seed(seed)

        x_train, x_val, y_train, y_val = train_test_split(
            x,
            y,
            test_size=val_ratio,
            random_state=seed,
            stratify=y,
        )

        x_sup, x_qry, y_sup, y_qry = train_test_split(
            x_train,
            y_train,
            test_size=1 - support_ratio,
            random_state=seed,
            stratify=y_train,
        )

        return x_sup, y_sup, x_qry, y_qry, x_val, y_val

    def _train_task(
            self,
            current_task: Dict,
            task_id: int,
            x_val_train: np.ndarray,
            y_val_train: np.ndarray,
    ):
        x_sup, y_sup = current_task["support"]
        x_qry, y_qry = current_task["query"]

        x_sup_t = torch.from_numpy(x_sup).float().to(self.device)
        y_sup_t = torch.from_numpy(y_sup).long().to(self.device)
        x_qry_t = torch.from_numpy(x_qry).float().to(self.device)
        y_qry_t = torch.from_numpy(y_qry).long().to(self.device)

        pbar = tqdm(range(self.cfg.epochs_per_task), desc=f"Task {task_id + 1} Training")
        task_losses: List[float] = []
        task_epoch_accs: List[float] = []

        self.best_val_metrics[task_id] = {
            "best_acc": 0.0,
            "best_epoch": 0,
            "no_improve_count": 0
        }

        for epoch in pbar:
            loss = self.meta_learner.meta_train_step(current_task)
            self.scheduler.step()

            current_lr = self.meta_learner.meta_optimizer.param_groups[0]["lr"]
            self.learning_rates.append(current_lr)
            self.writer.add_scalar(f"Task{task_id + 1}/Meta_Learning_Rate", current_lr, epoch)

            task_losses.append(loss)
            self.writer.add_scalar(f"Task{task_id + 1}/Loss", loss, epoch)

            self.model.eval()
            val_acc = self._direct_evaluate(task_id, x_val_train, y_val_train)
            self.model.train()

            task_epoch_accs.append(val_acc)
            self.writer.add_scalar(f"Task{task_id + 1}/Val_Accuracy", val_acc, epoch)

            early_stop, is_best = self._check_early_stopping(val_acc, task_id, epoch, current_lr)
            best_info = self.best_val_metrics[task_id]

            pbar.set_postfix(
                loss=f"{loss:.6f}",
                val_acc=f"{val_acc * 100:.1f}%",
                best_val=f"{best_info['best_acc'] * 100:.1f}%",
                no_improve=f"{best_info['no_improve_count']}/{self.early_stop_patience}",
                lr=f"{current_lr:.5f}",
            )

            if early_stop:
                best_params = self.best_model_params[task_id]
                for p, best_p in zip(self.model.parameters(), best_params["model_params"]):
                    p.data.copy_(best_p.data)
                self.meta_learner.meta_optimizer.load_state_dict(best_params["optimizer_state"])
                self.scheduler.load_state_dict(best_params["scheduler_state"])
                print(
                    f"\nTask {task_id + 1} early stopped at epoch {epoch + 1} "
                    f"(best at epoch {best_info['best_epoch'] + 1}, "
                    f"best val acc: {best_info['best_acc'] * 100:.1f}%)"
                )
                break

        actual_epochs = len(task_epoch_accs)
        return task_losses, task_epoch_accs, actual_epochs

    def _evaluate_all_tasks_test(self, current_task_id: int, task_data: Dict[int, Tuple[np.ndarray, ...]]):

        test_accs: List[float] = []

        for task_id in range(current_task_id + 1):
            _, _, test_feats, test_labels = task_data[task_id]

            if task_id == current_task_id:
                x_sup, y_sup = self.task_support_sets[task_id]
                acc = self.evaluate_task(task_id, x_sup, y_sup, test_feats, test_labels)
            else:
                acc = self._direct_evaluate(task_id, test_feats, test_labels)

            test_accs.append(acc)
            print(
                f"After learning Task {current_task_id + 1}, "
                f"test accuracy of Task {task_id + 1}: {acc * 100:.1f}%"
            )

        test_accs.extend([0.0] * (self.cfg.num_tasks - current_task_id - 1))
        self.test_accuracy_matrix.append(test_accs)

    def _final_evaluation_test(self, task_data: Dict[int, Tuple[np.ndarray, ...]]):
        print("\n=== Final test accuracy of each task after all tasks are learned ===")
        self.final_test_accs = []

        for task_id in range(self.cfg.num_tasks):
            _, _, test_feats, test_labels = task_data[task_id]

            acc = self._direct_evaluate(task_id, test_feats, test_labels)

            self.final_test_accs.append(acc)
            print(f"Final test accuracy of Task {task_id + 1}: {acc * 100:.1f}%")

    def _calculate_averages(self):
        self.total_avg_test_acc = float(np.mean(self.final_test_accs))

    def run_continual_learning(self):
        task_data: Dict[int, Tuple[np.ndarray, ...]] = {}
        cumulative_time = 0.0

        for task_id in range(self.cfg.num_tasks):
            train_feats = np.load(os.path.join(self.features_root, f"task_{task_id}_train_feats.npy"))
            train_labels_global = np.load(os.path.join(self.features_root, f"task_{task_id}_train_labels.npy"))
            test_feats = np.load(os.path.join(self.features_root, f"task_{task_id}_test_feats.npy"))
            test_labels_global = np.load(os.path.join(self.features_root, f"task_{task_id}_test_labels.npy"))

            current_classes = self.tasks[task_id]
            train_labels = self._remap_global_to_local(train_labels_global, current_classes)
            test_labels = self._remap_global_to_local(test_labels_global, current_classes)

            task_data[task_id] = (train_feats, train_labels, test_feats, test_labels)
            print(
                f"Loaded features for Task {task_id}: "
                f"Train set {train_feats.shape}, Test set {test_feats.shape}"
            )

        for task_id in range(self.cfg.num_tasks):
            train_feats, train_labels, test_feats, test_labels = task_data[task_id]
            current_classes = self.tasks[task_id]
            x_sup, y_sup, x_qry, y_qry, x_val_train, y_val_train = self._split_task_data(
                train_feats,
                train_labels,
                val_ratio=0.2,
                support_ratio=0.2,
                seed=self.cfg.seed,
            )

            self.task_support_sets[task_id] = (x_sup, y_sup)

            print(
                f"\n=== Start training Task {task_id + 1}/{self.cfg.num_tasks} "
                f"(classes: {current_classes}) ==="
            )
            self.model.ensure_head(task_id)

            current_task = {
                "support": (x_sup, y_sup),
                "query": (x_qry, y_qry),
                "task_id": task_id,
            }

            init_val_acc = self._direct_evaluate(task_id, x_val_train, y_val_train)
            self.task_initial_val_accs.append(init_val_acc)
            print(f"Initial validation accuracy of Task {task_id + 1}: {init_val_acc * 100:.1f}%")

            self.writer.add_scalar(
                f"Task{task_id + 1}/Initial_Val_Accuracy", init_val_acc, 0
            )

            start_time = time.time()
            task_losses, task_epoch_accs, actual_epochs = self._train_task(
                current_task, task_id, x_val_train, y_val_train
            )
            end_time = time.time()

            task_time = end_time - start_time
            cumulative_time += task_time

            self.task_training_times.append(task_time)
            self.cumulative_times.append(cumulative_time)
            self.task_losses.append(task_losses)
            self.epoch_accuracies.append(task_epoch_accs)
            self.early_stopping_epochs.append(actual_epochs)

            print(
                f"Task {task_id + 1} training completed, actual epochs: "
                f"{actual_epochs}/{self.cfg.epochs_per_task}"
            )
            print(f"Task {task_id + 1} training time: {task_time:.2f}s")
            print(f"Cumulative training time: {cumulative_time:.2f}s")

            self._evaluate_all_tasks_test(task_id, task_data)

        self._final_evaluation_test(task_data)
        self._calculate_averages()

        print("\n=== Experimental statistical metrics ===")
        print(f"Average final test accuracy: {self.total_avg_test_acc * 100:.1f}%")
        print(f"Initial total model parameters: {self.initial_total_parameters:,}")
        print(f"Average task training time: {np.mean(self.task_training_times):.2f}s")

        self.param_manager.save_results(
            final_test_accs=self.final_test_accs,
            task_initial_val_accs=self.task_initial_val_accs,
            avg_test_acc=self.total_avg_test_acc,
            task_training_times=self.task_training_times,
            cumulative_times=self.cumulative_times,
            epoch_accuracies=self.epoch_accuracies,
        )


def load_config(config_path: str) -> SimpleNamespace:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
    seed = cfg_dict.get("seed", 0)

    dataset_name = cfg_dict.get("dataset", "cifar10").lower()

    if "features_root" in cfg_dict:
        cfg_dict["features_root"] = cfg_dict["features_root"].format(
            seed=seed,
            dataset=dataset_name
        )
    if "output_root" in cfg_dict:
        cfg_dict["output_root"] = cfg_dict["output_root"].format(
            seed=seed,
            dataset=dataset_name
        )

    return SimpleNamespace(**cfg_dict)


def main():
    config_path = "configs/cifar10_hlml.yaml"

    cfg = load_config(config_path)
    trainer = ContinualTrainer(cfg)

    dataset_display = cfg.dataset.upper()
    print(f"=== Start {dataset_display} continual learning experiment ===")

    trainer.run_continual_learning()

    print(f"=== Experiment completed, results saved in: {trainer.param_manager.result_dir} ===")


if __name__ == "__main__":
    main()