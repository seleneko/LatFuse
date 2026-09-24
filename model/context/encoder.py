from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

ENCODER_KINDS = ("linear", "mmdynamics")


class LinearEncoder(nn.Module):

    def __init__(self, d_enc: int, d_x: int, bias: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(d_enc, d_x, bias=bias)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor | None]:
        return self.proj(x), None


class MMDynamicsEncoder(nn.Module):

    def __init__(
        self,
        d_enc: int,
        d_x: int,
        dropout: float = 0.5,
        gate: bool = True,
    ) -> None:
        super().__init__()

        self.gate = nn.Linear(d_enc, d_enc) if gate else None
        self.proj = nn.Linear(d_enc, d_x)
        self.drop = nn.Dropout(dropout)
        for lin in (self.gate, self.proj):
            if lin is not None:
                nn.init.xavier_normal_(lin.weight)
                nn.init.zeros_(lin.bias)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor | None]:
        g_mean = None
        if self.gate is not None:
            g = torch.sigmoid(self.gate(x))
            x = x * g
            g_mean = g.mean(dim=-1)
        return self.drop(torch.relu(self.proj(x))), g_mean


def build_encoder(
    kind: str,
    d_enc: int,
    d_x: int,
    *,
    bias: bool = False,
    dropout: float = 0.5,
    gate: bool = True,
) -> nn.Module:

    if kind == "linear":
        return LinearEncoder(d_enc, d_x, bias=bias)
    if kind == "mmdynamics":
        return MMDynamicsEncoder(d_enc, d_x, dropout=dropout, gate=gate)
    raise ValueError(f"context.encoder must be one of {ENCODER_KINDS}, got {kind!r}")
