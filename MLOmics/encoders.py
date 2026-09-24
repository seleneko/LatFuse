from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..model.encoders import OmicsPerceiverEncoder, PerceiverConfig


class LinearLayer(nn.Module):

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.clf = nn.Sequential(nn.Linear(in_dim, out_dim))
        nn.init.xavier_normal_(self.clf[0].weight)
        nn.init.zeros_(self.clf[0].bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.clf(x)


class FrontEncoder(nn.Module):
    kind = ""

    def __init__(self, in_dims: Sequence[int], *, hidden: int, dropout: float):
        super().__init__()
        self.in_dims = [int(d) for d in in_dims]
        if not self.in_dims or any(d < 1 for d in self.in_dims):
            raise ValueError("in_dims must contain positive feature widths")
        if hidden < 1:
            raise ValueError("hidden must be positive")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be in [0, 1]")
        self.M = len(self.in_dims)
        self.hidden = int(hidden)
        self.p_drop = float(dropout)

    @property
    def out_dim(self) -> list[int]:
        return [self.hidden] * self.M

    @property
    def n_tokens(self) -> int:
        return 1

    def _check(self, xs: Sequence[Tensor]) -> None:
        if len(xs) != self.M:
            raise ValueError(f"expected all {self.M} omics tensors, got {len(xs)}")
        for m, (x, width) in enumerate(zip(xs, self.in_dims)):
            if x.ndim != 2 or x.shape[1] != width:
                raise ValueError(f"omics {m}: expected (B, {width}), got {tuple(x.shape)}")
            if x.shape[0] != xs[0].shape[0]:
                raise ValueError("omics tensors must share the batch size")

    def describe(self) -> dict:
        return {"kind": self.kind, "hidden": self.hidden, "dropout": self.p_drop,
                "gate": self.kind == "mmdynamics", "input_dims": self.in_dims,
                "output_dims": self.out_dim, "n_tokens": self.n_tokens,
                "n_params": sum(p.numel() for p in self.parameters())}


class MMDynamicsEncoder(FrontEncoder):

    kind = "mmdynamics"

    def __init__(self, in_dims: Sequence[int], *, hidden: int, dropout: float):
        super().__init__(in_dims, hidden=hidden, dropout=dropout)
        self.gate = nn.ModuleList(LinearLayer(d, d) for d in self.in_dims)
        self.encode = nn.ModuleList(LinearLayer(d, self.hidden) for d in self.in_dims)

    def forward(self, xs: Sequence[Tensor]):
        self._check(xs)
        zs = []
        gate_l1 = xs[0].new_zeros(())
        for m, x in enumerate(xs):
            gate = torch.sigmoid(self.gate[m](x))
            feature = F.relu(self.encode[m](x * gate))
            zs.append(F.dropout(feature, self.p_drop, training=self.training))
            gate_l1 = gate_l1 + gate.mean()
        return zs, {"gate_l1": gate_l1}


class LinearEncoder(FrontEncoder):

    kind = "linear"

    def __init__(self, in_dims: Sequence[int], *, hidden: int, dropout: float):
        super().__init__(in_dims, hidden=hidden, dropout=dropout)
        self.encode = nn.ModuleList(LinearLayer(d, self.hidden) for d in self.in_dims)

    def forward(self, xs: Sequence[Tensor]):
        self._check(xs)
        return [F.dropout(F.relu(self.encode[m](x)), self.p_drop, training=self.training)
                for m, x in enumerate(xs)], {}


class PerceiverEncoder(FrontEncoder):
    kind = "perceiver"

    def __init__(self, in_dims: Sequence[int], *, hidden: int, config: PerceiverConfig | None = None):
        config = config if config is not None else PerceiverConfig()
        super().__init__(in_dims, hidden=hidden, dropout=config.dropout)
        self.perceiver = OmicsPerceiverEncoder(self.in_dims, output_dim=self.hidden, config=config)

    @property
    def n_tokens(self) -> int:
        return self.perceiver.n_tokens

    def forward(self, xs: Sequence[Tensor]):
        return self.perceiver(xs), {}

    def describe(self) -> dict:
        return {**super().describe(), **self.perceiver.describe()}


ENCODERS = {"mmdynamics": MMDynamicsEncoder, "linear": LinearEncoder, "perceiver": PerceiverEncoder}


def build_encoder(kind: str, in_dims: Sequence[int], *, hidden: int, dropout: float,
                  perceiver: PerceiverConfig | None = None):
    if kind not in ENCODERS:
        raise ValueError(f"unknown encoder {kind!r}; choose from {sorted(ENCODERS)}")
    if kind == "perceiver":
        return PerceiverEncoder(in_dims, hidden=hidden, config=perceiver)
    return ENCODERS[kind](in_dims, hidden=hidden, dropout=dropout)
