import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrainableMemory(nn.Module):
    """
    Flat key-value memory module injected into one transformer layer.

    Forward input:  h  [batch, seq, d_model]
    Forward output: delta [batch, seq, d_model]  (added residually by the wrapper)

    Dense dot-product search over all slots -- fine for <=100k slots, not for billions.
    """

    def __init__(self, d_model: int, num_slots: int, key_dim: int, top_k: int):
        super().__init__()
        self.d_model = d_model
        self.num_slots = num_slots
        self.key_dim = key_dim
        self.top_k = top_k

        self.router = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, key_dim),
            nn.GELU(),
            nn.Linear(key_dim, key_dim),
        )

        self.keys = nn.Parameter(
            torch.randn(num_slots, key_dim) / math.sqrt(key_dim)
        )

        # sparse=True: only retrieved rows receive gradients each step
        self.values = nn.Embedding(num_slots, d_model, sparse=True)
        nn.init.normal_(self.values.weight, mean=0.0, std=0.02)

        self.value_proj = nn.Linear(d_model, d_model, bias=False)

        self.gate = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )

        # debug stats (no grad, for logging only)
        self.last_unique_ids: int = 0
        self.last_gate_mean: float = 0.0
        self.enabled: bool = True

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return torch.zeros_like(h)

        h_float = h.float()

        q = self.router(h_float)
        q = F.normalize(q, dim=-1)

        keys = F.normalize(self.keys.float(), dim=-1)
        scores = torch.einsum("btd,nd->btn", q, keys)

        top_scores, top_ids = torch.topk(scores, self.top_k, dim=-1)
        weights = F.softmax(top_scores, dim=-1)

        vals = self.values(top_ids)                              # [B, T, k, d]
        mixed = torch.sum(vals * weights.unsqueeze(-1), dim=2)  # [B, T, d]

        delta = self.value_proj(mixed)
        gate = self.gate(h_float)
        delta = gate * delta

        with torch.no_grad():
            self.last_unique_ids = int(top_ids.unique().numel())
            self.last_gate_mean = float(gate.mean().detach().cpu())

        return delta.to(dtype=h.dtype)
