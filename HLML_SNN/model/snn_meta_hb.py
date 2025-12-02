import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
import numpy as np

from model.snn_model import SNN


class MetaLearner:
    def __init__(
            self,
            model: SNN,
            meta_lr: float = 5e-4,
            inner_steps: int = 3,
            hebbian_lr: float = 0.01,
            hebbian_decay: float = 0.9,
            device: torch.device = torch.device("cpu"),
            debug_mode: bool = False,
    ):
        self.model = model.to(device)
        self.meta_optimizer = torch.optim.Adam(self.model.meta_params, lr=meta_lr)

        self.hebbian_lr_base = hebbian_lr
        self.hebbian_decay = hebbian_decay
        self.inner_steps = inner_steps

        self.device = device
        self._debug_mode = debug_mode

    def _compose_params_with_head(
            self,
            base_params: List[torch.Tensor],
            task_id: Optional[int],
    ) -> List[torch.Tensor]:

        if task_id is None:
            raise ValueError("task_id cannot be None")

        head_W, head_b = self.model.get_head_params(task_id)

        if len(base_params) > 0:
            device = base_params[0].device
        else:
            device = self.device

        head_W = head_W.to(device)
        head_b = head_b.to(device)

        requires_grad = any(p.requires_grad for p in base_params)

        if requires_grad:
            return list(base_params) + [head_W, head_b]
        else:
            return list(base_params) + [head_W.detach(), head_b.detach()]

    def functional_forward(
            self,
            x: torch.Tensor,
            params: List[torch.Tensor]
    ) -> torch.Tensor:

        x = x.to(self.device)

        return self.model.functional_forward(x, params)

    def get_hebbian_activities(
            self,
            x: torch.Tensor,
            params: List[torch.Tensor],
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:

        x = x.to(self.device)

        activities = self.model.get_hebbian_activities(x, params, detach=False)

        if self._debug_mode and len(activities) > 0:
            print(f"\n=== Hebbian Activities Debug ===")
            for i, (pre, post) in enumerate(activities):
                print(f"Layer {i}:")
                print(f"  pre shape: {pre.shape}, range: [{pre.min():.4f}, {pre.max():.4f}], device: {pre.device}")
                print(f"  post shape: {post.shape}, range: [{post.min():.4f}, {post.max():.4f}], device: {post.device}")

        return activities

    def _hebbian_update_once(
            self,
            fast_params: List[torch.Tensor],
            activities: List[Tuple[torch.Tensor, torch.Tensor]],
            lr: float,
            max_norm: float = 1.0,
    ) -> List[torch.Tensor]:

        new_params: List[torch.Tensor] = []
        num_layers = len(self.model.linear_layers)

        for layer_idx in range(num_layers):
            w_idx = 2 * layer_idx
            b_idx = 2 * layer_idx + 1

            W = fast_params[w_idx]
            b = fast_params[b_idx]

            pre_act, post_act = activities[layer_idx]

            device = W.device
            pre_act = pre_act.to(device)
            post_act = post_act.to(device)

            B = pre_act.size(0)
            dW = lr * (post_act.T @ pre_act) / B
            db = lr * post_act.mean(dim=0)
            dW = dW - 0.01 * lr * W
            dW = torch.clamp(dW, -max_norm, max_norm)
            db = torch.clamp(db, -max_norm, max_norm)
            new_W = W + dW
            new_b = b + db

            new_params.extend([new_W, new_b])

            if self._debug_mode:
                print(f"\nLayer {layer_idx} Hebbian Update:")
                print(f"  W shape: {W.shape}, norm: {W.norm():.4f}, device: {W.device}")
                print(f"  dW norm: {dW.norm():.6f}, db norm: {db.norm():.6f}")
                print(f"  new_W norm: {new_W.norm():.4f}")

        return new_params

    def inner_hebbian_update_with_grad(
            self,
            x_support: torch.Tensor,
            task_id: int,
    ) -> List[torch.Tensor]:

        x_support = x_support.to(self.device)

        shared_params = [p.to(self.device) for p in self.model.meta_params]
        fast_params = self._compose_params_with_head(shared_params, task_id)

        lr = self.hebbian_lr_base
        for step in range(self.inner_steps):
            if self._debug_mode:
                print(f"\n=== Inner Step {step + 1}/{self.inner_steps}, lr={lr:.6f} ===")

            activities = self.get_hebbian_activities(x_support, fast_params)

            fast_params = self._hebbian_update_once(fast_params, activities, lr)

            lr *= self.hebbian_decay

        return fast_params

    def inner_hebbian_update_no_grad(
            self,
            x_support: torch.Tensor,
            task_id: int,
    ) -> List[torch.Tensor]:

        if isinstance(x_support, np.ndarray):
            x_support = torch.from_numpy(x_support).float()
        x_support = x_support.to(self.device)

        shared_params = [p.detach().clone().to(self.device) for p in self.model.meta_params]
        fast_params = self._compose_params_with_head(shared_params, task_id)

        lr = self.hebbian_lr_base
        with torch.no_grad():
            for _ in range(self.inner_steps):
                activities = self.get_hebbian_activities(x_support, fast_params)
                fast_params = self._hebbian_update_once(fast_params, activities, lr)
                lr *= self.hebbian_decay

        return fast_params

    def meta_train_step(
            self,
            current_task: Dict[str, Tuple[torch.Tensor, torch.Tensor]]
    ) -> float:

        self.meta_optimizer.zero_grad()

        x_sup, y_sup = current_task["support"]
        x_qry, y_qry = current_task["query"]
        task_id = current_task.get("task_id", 0)

        if isinstance(x_sup, np.ndarray):
            x_sup = torch.from_numpy(x_sup).float()
        if isinstance(x_qry, np.ndarray):
            x_qry = torch.from_numpy(x_qry).float()
        if isinstance(y_sup, np.ndarray):
            y_sup = torch.from_numpy(y_sup).long()
        if isinstance(y_qry, np.ndarray):
            y_qry = torch.from_numpy(y_qry).long()

        x_sup = x_sup.to(self.device)
        x_qry = x_qry.to(self.device)
        y_qry = y_qry.to(self.device)

        fast_params = self.inner_hebbian_update_with_grad(x_sup, task_id)

        logits_q = self.functional_forward(x_qry, fast_params)
        loss = F.cross_entropy(logits_q, y_qry)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.model.meta_params, max_norm=1.0)

        self.meta_optimizer.step()

        if self._debug_mode:
            grad_norms = [p.grad.norm().item() if p.grad is not None else 0.0
                          for p in self.model.meta_params]
            print(
                f"\nMeta gradients: min={min(grad_norms):.6f}, max={max(grad_norms):.6f}, mean={np.mean(grad_norms):.6f}")

        return loss.item()

    def adapt_to_task(
            self,
            x_support: torch.Tensor,
            task_id: Optional[int] = None,
            return_params: bool = False,
    ):

        if task_id is None:
            raise ValueError("adapt_to_task requires task_id")

        fast_params = self.inner_hebbian_update_no_grad(x_support, task_id)

        if return_params:
            return fast_params

        with torch.no_grad():
            num_shared = len(self.model.meta_params)

            for p_model, p_fast in zip(self.model.meta_params, fast_params[:num_shared]):
                p_model.data.copy_(p_fast.data)

            head_W_fast, head_b_fast = fast_params[-2], fast_params[-1]
            head_W, head_b = self.model.get_head_params(task_id)
            head_W.data.copy_(head_W_fast.data)
            head_b.data.copy_(head_b_fast.data)



