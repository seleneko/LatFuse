from __future__ import annotations

import math

import torch
import torch.nn as nn
from ..utils.types import MaskSet
from torch import Tensor


_KINDS = ("sinusoidal", "learned", "none")


def sinusoidal_table(n: int, dim: int) -> Tensor:

    if dim % 2:
        raise ValueError(f"sinusoidal table requires even dim, got {dim}")
    pe = torch.zeros(n, dim)
    position = torch.arange(0, n, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float) * -(math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class IndexEmbedding(nn.Module):

    def __init__(
        self,
        n: int,
        dim: int,
        kind: str,
        *,
        init_std: float = 0.02,
        no_decay: bool = False,
    ) -> None:
        super().__init__()

        if kind not in _KINDS:
            raise ValueError(f"kind must be one of {'|'.join(_KINDS)}, got {kind!r}")
        self.n, self.dim, self.kind = n, dim, kind
        self.no_decay = bool(no_decay)
        if kind == "sinusoidal":
            self.register_buffer("table", sinusoidal_table(n, dim), persistent=False)
        elif kind == "none":
            self.register_buffer("table", torch.zeros(n, dim), persistent=False)
        else:
            self.table = nn.Parameter(torch.empty(n, dim))
            nn.init.normal_(self.table, std=init_std)

    def forward(self, index: Tensor | None = None, *, length: int | None = None) -> Tensor:

        if index is not None and length is not None:
            raise ValueError("pass at most one of index / length")
        if index is not None:
            return self.table[index]
        if length is not None:
            if length > self.n:
                raise ValueError(f"length={length} exceeds table rows n={self.n}")
            return self.table[:length]
        return self.table

    def extra_repr(self) -> str:
        return f"n={self.n}, dim={self.dim}, kind={self.kind}, no_decay={self.no_decay}"


def build_pos_gate(pos_gate, M: int) -> Tensor:

    if len(pos_gate) != M:
        raise ValueError(f"len(pos_gate)={len(pos_gate)} must equal M={M}")
    return torch.tensor(tuple(float(g) for g in pos_gate), dtype=torch.float32).view(1, M, 1, 1)


def no_decay_parameters(root: nn.Module) -> list[nn.Parameter]:
    return [
        m.table
        for m in root.modules()
        if isinstance(m, IndexEmbedding) and m.no_decay and isinstance(m.table, nn.Parameter)
    ]


def no_decay_param_ids(root: nn.Module) -> set[int]:
    return {id(p) for p in no_decay_parameters(root)}


_NEIGHBOURHOODS = ("point", "band", "global")


def build_masks(token_valid: Tensor, support: Tensor) -> MaskSet:


    if token_valid.dtype is not torch.bool:
        raise TypeError(f"token_valid must be bool, got {token_valid.dtype}")
    if token_valid.ndim != 3:
        raise ValueError(f"token_valid must be (B,M,N), got {tuple(token_valid.shape)}")
    if token_valid.shape[1] != support.shape[1]:
        raise ValueError(f"token_valid M={token_valid.shape[1]} != support M={support.shape[1]}")

    # Keep a position when any modality in the subset has a valid token there.
    subset_valid = (support[None, :, :, None] & token_valid[:, None, :, :]).any(dim=2)
    union_valid = token_valid.any(dim=1)
    n_valid_union = union_valid.sum(-1).clamp(min=1).to(torch.float32)
    n_valid_subset = subset_valid.sum(-1).clamp(min=1).to(torch.float32)
    return MaskSet(token_valid, subset_valid, union_valid, n_valid_union, n_valid_subset)


def subset_support(subset_valid: Tensor, lo: int, hi: int) -> Tensor:
    return subset_valid[:, lo:hi, :]


def neighbourhood_mask(N: int, kind: str, radius: int = 0, device=None) -> Tensor:

    if kind == "global":
        return torch.ones(N, N, dtype=torch.bool, device=device)
    if kind == "point":
        return torch.eye(N, dtype=torch.bool, device=device)
    if kind == "band":
        idx = torch.arange(N, device=device)
        return (idx[:, None] - idx[None, :]).abs() <= radius
    raise ValueError(f"kind must be one of {'|'.join(_NEIGHBOURHOODS)}, got {kind!r}")


def cross_attn_allow(geo: Tensor, key_valid: Tensor) -> Tensor:
    return geo & key_valid.unsqueeze(-2)


def null_augmented_softmax(scores: Tensor, allow: Tensor) -> Tensor:


    s = scores.masked_fill(~allow, float("-inf"))
    # A null slot with score 0 gives fully masked rows zero content weight.
    z = torch.zeros_like(s[..., :1])
    w = torch.softmax(torch.cat([s, z], dim=-1), dim=-1)
    return w[..., :-1]


def guarded_softmax(scores: Tensor, allow: Tensor) -> Tensor:

    any_k = allow.any(dim=-1, keepdim=True)
    s = scores.masked_fill(~allow, float("-inf"))
    s = torch.where(any_k, s, torch.zeros_like(s))
    return torch.softmax(s, dim=-1) * any_k.to(scores.dtype)


def masked_zero(x: Tensor, valid: Tensor) -> Tensor:
    return x.masked_fill(~valid.unsqueeze(-1), 0.0)


def masked_mean(x: Tensor, valid: Tensor, n_valid: Tensor | None = None) -> Tensor:

    num = masked_zero(x, valid).sum(dim=-2)
    den = n_valid if n_valid is not None else valid.sum(-1).clamp(min=1)
    return num / den.to(x.dtype).unsqueeze(-1)


def masked_gram(p: Tensor, valid: Tensor, n_valid: Tensor) -> Tensor:

    p_m = masked_zero(p, valid[:, None, :].expand(-1, p.shape[1], -1))
    return torch.einsum("bsnd, btnd -> bst", p_m, p_m) / n_valid[:, None, None].to(p.dtype)
