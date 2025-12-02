import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class SurrogateHeaviside(torch.autograd.Function):

    @staticmethod
    def forward(ctx, input: torch.Tensor, alpha: float = 4.0) -> torch.Tensor:
        ctx.save_for_backward(input)
        ctx.alpha = alpha
        return (input >= 0).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        (input,) = ctx.saved_tensors
        alpha = ctx.alpha
        grad = alpha * torch.sigmoid(alpha * input) * (1 - torch.sigmoid(alpha * input))
        return grad_output * grad, None


def spike_fn(x, alpha=4.0):
    return SurrogateHeaviside.apply(x, alpha)


class ImprovedLIFNeuron(nn.Module):

    def __init__(
            self,
            tau_mem: float = 2.0,
            tau_syn: float = 1.0,
            v_threshold: float = 1.0,
            v_reset: float = 0.0,
    ):
        super().__init__()
        self.v_threshold = v_threshold
        self.v_reset = v_reset
        self.register_buffer("tau_mem", torch.tensor(tau_mem, dtype=torch.float32))
        self.register_buffer("tau_syn", torch.tensor(tau_syn, dtype=torch.float32))

    def forward(
            self,
            input_current: torch.Tensor,
            syn_state: Optional[torch.Tensor] = None,
            mem_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha = torch.exp(-1.0 / self.tau_syn)
        beta = torch.exp(-1.0 / self.tau_mem)

        B, N = input_current.shape
        device = input_current.device

        if syn_state is None:
            syn_state = torch.zeros(B, N, device=device)
        if mem_state is None:
            mem_state = torch.zeros(B, N, device=device)

        syn_state = alpha * syn_state + input_current

        mem_state = beta * mem_state + syn_state

        spike = spike_fn(mem_state - self.v_threshold, alpha=2.0)

        mem_state = mem_state - spike * self.v_threshold * 0.8

        return spike, syn_state, mem_state


class SNN(nn.Module):
    def __init__(
            self,
            input_dim: int,
            hidden_dims: List[int],
            output_dim: int,
            num_timesteps: int = 20,
            tau_mem: float = 2.0,
            tau_syn: float = 1.0,
            dropout: float = 0.1,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.num_timesteps = num_timesteps

        layer_dims = [input_dim] + hidden_dims + [output_dim]
        self.linear_layers = nn.ModuleList()
        self.lif_layers = nn.ModuleList()

        for i in range(len(layer_dims) - 1):
            self.linear_layers.append(
                nn.Linear(layer_dims[i], layer_dims[i + 1])
            )
            self.lif_layers.append(
                ImprovedLIFNeuron(
                    tau_mem=tau_mem,
                    tau_syn=tau_syn,
                    v_threshold=1.0,
                    v_reset=0.0,
                )
            )

        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict()

        self.meta_params = nn.ParameterList()
        for layer in self.linear_layers[:-1]:
            self.meta_params.extend([layer.weight, layer.bias])

    def apply_params(self, params: List[torch.Tensor]) -> None:
        for p_model, p_new in zip(self.meta_params, params):
            p_model.data.copy_(p_new.data.to(p_model.device))

    def rate_encoding(self, x: torch.Tensor) -> torch.Tensor:

        x = (x - x.min()) / (x.max() - x.min() + 1e-8)

        B, D = x.shape
        device = x.device

        spike_counts = (x * self.num_timesteps).int()

        spike_trains = torch.zeros(self.num_timesteps, B, D, device=device)

        for t in range(self.num_timesteps):
            spike_trains[t] = (t < spike_counts).float()

        return spike_trains

    def get_hebbian_activities(
            self,
            x: torch.Tensor,
            params: List[torch.Tensor],
            detach: bool = True,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        B = x.size(0)
        device = x.device
        num_layers = len(self.linear_layers)

        params = [p.to(device) for p in params]

        spike_seq = self.rate_encoding(x)

        T = spike_seq.size(0)

        syn_states = [None] * num_layers
        mem_states = [None] * num_layers

        pre_spike_sum = [
            torch.zeros(B, self.linear_layers[i].in_features, device=device)
            for i in range(num_layers)
        ]
        post_spike_sum = [
            torch.zeros(B, self.linear_layers[i].out_features, device=device)
            for i in range(num_layers)
        ]

        for t in range(T):
            inp = spike_seq[t]

            for layer_idx in range(num_layers):
                pre_spike_sum[layer_idx] += inp

                W, b = params[2 * layer_idx], params[2 * layer_idx + 1]
                z = F.linear(inp, W, b)

                spk, syn_states[layer_idx], mem_states[layer_idx] = self.lif_layers[layer_idx](
                    z, syn_states[layer_idx], mem_states[layer_idx]
                )

                post_spike_sum[layer_idx] += spk
                inp = spk

        activities = []
        for i in range(num_layers):
            pre_rate = pre_spike_sum[i] / T
            post_rate = post_spike_sum[i] / T

            pre_avg = pre_rate.mean(dim=0, keepdim=True)
            post_avg = post_rate.mean(dim=0, keepdim=True)

            if detach:
                pre_avg = pre_avg.detach()
                post_avg = post_avg.detach()

            activities.append((pre_avg, post_avg))

        return activities

    def functional_forward(
            self,
            x: torch.Tensor,
            params: List[torch.Tensor]
    ) -> torch.Tensor:

        B = x.size(0)
        device = x.device
        num_layers = len(self.linear_layers)

        params = [p.to(device) for p in params]

        spike_seq = self.rate_encoding(x)

        T = spike_seq.size(0)

        syn_states = [None] * num_layers
        mem_states = [None] * num_layers

        last_mem_acc = torch.zeros(
            B, self.linear_layers[-1].out_features, device=device
        )

        for t in range(T):
            inp = spike_seq[t]

            for layer_idx in range(num_layers):
                W, b = params[2 * layer_idx], params[2 * layer_idx + 1]
                z = F.linear(inp, W, b)

                spk, syn_states[layer_idx], mem_states[layer_idx] = self.lif_layers[layer_idx](
                    z, syn_states[layer_idx], mem_states[layer_idx]
                )

                if layer_idx == num_layers - 1:
                    last_mem_acc += mem_states[layer_idx]

                inp = spk

        logits = last_mem_acc / T
        return logits

    def forward(
            self,
            x: torch.Tensor,
            state_cache: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, dict]:
        B, device = x.size(0), x.device

        if state_cache is None:
            state_cache = {
                "syn_states": [None] * len(self.lif_layers),
                "mem_states": [None] * len(self.lif_layers),
            }

        output_sum = torch.zeros(B, self.output_dim, device=device)

        spike_trains = self.rate_encoding(x)

        for t in range(self.num_timesteps):
            inp = spike_trains[t]

            for i, linear in enumerate(self.linear_layers):
                z = linear(inp)

                if i < len(self.linear_layers) - 1:
                    z = self.dropout(z)

                syn_state = state_cache["syn_states"][i]
                mem_state = state_cache["mem_states"][i]

                spk, new_syn, new_mem = self.lif_layers[i](z, syn_state, mem_state)
                state_cache["syn_states"][i] = new_syn
                state_cache["mem_states"][i] = new_mem
                inp = spk

            output_sum += state_cache["mem_states"][-1]

        return output_sum / self.num_timesteps, state_cache

    def ensure_head(self, task_id: int) -> nn.Linear:
        key = str(task_id)
        if key not in self.heads:
            in_dim = self.hidden_dims[-1] if len(self.hidden_dims) > 0 else self.input_dim
            out_dim = self.output_dim
            head = nn.Linear(in_dim, out_dim)
            nn.init.xavier_uniform_(head.weight, gain=0.5)
            nn.init.zeros_(head.bias)
            self.heads[key] = head
        return self.heads[key]

    def get_head_params(self, task_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        head = self.ensure_head(task_id)
        return head.weight, head.bias

    def head_parameter_list(self, task_id: int) -> List[torch.Tensor]:
        head = self.ensure_head(task_id)
        return [head.weight, head.bias]


def create_snn_model(
        input_dim: int = 512,
        hidden_dims: List[int] = [256],
        output_dim: int = 10,
        num_timesteps: int = 20,
        tau_mem: float = 2.0,
        tau_syn: float = 1.0,
        dropout: float = 0.1,
) -> SNN:
    return SNN(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        output_dim=output_dim,
        num_timesteps=num_timesteps,
        tau_mem=tau_mem,
        tau_syn=tau_syn,
        dropout=dropout,
    )