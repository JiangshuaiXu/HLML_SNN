import os
from typing import List, Optional
import numpy as np


class ParamManager:
    def __init__(self, args):
        self.args = args
        self.result_dir = args.output_root
        os.makedirs(self.result_dir, exist_ok=True)

    def save_config(self):
        config_path = os.path.join(self.result_dir, "configs.txt")
        with open(config_path, "w") as f:
            f.write("=== Experiment Parameter Configuration ===\n")
            for k, v in vars(self.args).items():
                f.write(f"{k}: {v}\n")

    def save_results(
            self,
            final_test_accs: List[float],
            task_initial_val_accs: List[float],
            avg_test_acc: float = None,
            task_training_times: List[float] = None,
            cumulative_times: List[float] = None,
            epoch_accuracies: List[List[float]] = None,
    ):
        results_path = os.path.join(self.result_dir, "results.txt")
        with open(results_path, "w") as f:
            f.write("=== Initial Validation Accuracy for Each Task ===\n")
            for i, acc in enumerate(task_initial_val_accs, 1):
                f.write(f"Task {i}: {acc * 100:.1f}%\n")

            f.write("\n=== Final Test Accuracy for Each Task (After All Tasks Learned) ===\n")
            for i, acc in enumerate(final_test_accs, 1):
                f.write(f"Task {i}: {acc * 100:.1f}%\n")

            if avg_test_acc is not None:
                f.write(f"\nAverage Final Test Accuracy: {avg_test_acc * 100:.1f}%\n")

            if task_training_times and cumulative_times:
                f.write("\n=== Training Time Statistics ===\n")
                for i, (task_time, cum_time) in enumerate(zip(task_training_times, cumulative_times), 1):
                    f.write(f"Task {i}: Training Time {task_time:.2f}s, Cumulative Time {cum_time:.2f}s\n")
                f.write(f"Average Task Training Time: {np.mean(task_training_times):.2f}s\n")

            if epoch_accuracies:
                f.write("\n=== Epoch-Validation Accuracy Statistics for Each Task (In-Training Validation Set) ===\n")
                for task_id, accs in enumerate(epoch_accuracies, 1):
                    key_epochs = []
                    total_epochs = len(accs)

                    if total_epochs <= 15:
                        key_epochs = list(range(total_epochs))
                    else:
                        step = total_epochs // 15
                        key_epochs = list(range(0, total_epochs, step)) + [total_epochs - 1]

                    f.write(f"Task {task_id}:\n")
                    for e in key_epochs:
                        f.write(f"  Epoch {e + 1}: Validation Accuracy {accs[e] * 100:.1f}%\n")
                    f.write(f"  Actual Training Epochs {total_epochs}: Final Validation Accuracy {accs[-1] * 100:.1f}%\n")

    def get_result_dir(self) -> str:
        return self.result_dir