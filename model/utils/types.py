from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch import Tensor


@dataclass(frozen=True)
class LatticeTopology:


    M: int
    K: int
    support: Tensor
    order: Tensor
    order_slices: Tensor
    subset: Tensor
    mobius: Tensor
    order_weights: Tensor
    edge_pairs: Tensor
    edge_src: Tuple[Tensor, ...]
    edge_mod: Tuple[Tensor, ...]
    edge_tgt: Tuple[Tensor, ...]
    names: Tuple[str, ...]

    def __post_init__(self) -> None:
        K, M = self.K, self.M
        assert self.support.shape == (K, M) and self.support.dtype is torch.bool
        assert self.order.shape == (K,)
        assert torch.equal(self.order, self.support.sum(1).long())
        assert bool((self.order[1:] >= self.order[:-1]).all()), "order must be sorted"
        assert self.subset.shape == (K, K) and self.subset.dtype is torch.bool
        assert self.mobius.shape == (K, K)
        assert self.order_weights.shape == (K,)
        assert self.edge_pairs.shape == (M * 2 ** (M - 1), 2)
        assert len(self.edge_src) == len(self.edge_mod) == len(self.edge_tgt) == M
        assert len(self.names) == K


@dataclass(frozen=True)
class MaskSet:


    token_valid: Tensor
    subset_valid: Tensor
    union_valid: Tensor
    n_valid_union: Tensor
    n_valid_subset: Tensor

    def __post_init__(self) -> None:
        assert self.token_valid.dtype is torch.bool
        B, _, N = self.token_valid.shape
        assert self.subset_valid.shape[0] == B and self.subset_valid.shape[2] == N
        assert self.union_valid.shape == (B, N)
        assert self.n_valid_union.shape == (B,)
        assert self.n_valid_subset.shape == self.subset_valid.shape[:2]
        assert torch.equal(self.union_valid, self.subset_valid[:, -1])


@dataclass(frozen=True)
class KVCache:


    k: Tensor
    v: Tensor
    key_valid: Tensor

    def __post_init__(self) -> None:
        assert self.k.shape == self.v.shape and self.k.ndim == 5
        assert self.key_valid.shape == self.k.shape[:3]


@dataclass(frozen=True)
class ContextCache:
    x: Tensor
    kv: KVCache


@dataclass(frozen=True)
class FusionOutput:


    o_task: Tensor
    o_subset: Tensor
    p: Tensor
    h: Tensor
    c_M: Tensor
    valid_mask: Tensor
    order_weights: Tensor
    subset: Tensor
    edge_pairs: Tensor
    gamma_e: Tensor
    subset_valid: Tensor
    n_valid_subset: Tensor
    feature_gate_mean: Tensor | None = None

    def __post_init__(self) -> None:
        assert self.p.shape == self.h.shape
        assert self.o_task.shape[0] == self.h.shape[0] == self.o_subset.shape[0]
        assert self.gamma_e.shape == (self.h.shape[0], self.edge_pairs.shape[0])
        assert self.subset.shape == (self.h.shape[1], self.h.shape[1])
        if self.feature_gate_mean is not None:
            assert self.feature_gate_mean.ndim == 2 and self.feature_gate_mean.shape[0] == self.h.shape[0]
