from __future__ import annotations

import math
from itertools import combinations

import torch
import torch.nn as nn
from ..utils.types import LatticeTopology
from torch import Tensor


def _build_support(M: int) -> Tensor:

    rows = []
    for size in range(1, M + 1):
        for combo in combinations(range(M), size):
            mask = [False] * M
            for i in combo:
                mask[i] = True
            rows.append(mask)
    return torch.tensor(rows, dtype=torch.bool)


def build_topology(M: int) -> LatticeTopology:

    if M < 2:
        raise ValueError(f"M must be >= 2, got {M}")
    support = _build_support(M)
    K = support.shape[0]
    order = support.sum(1).long()

    order_slices = torch.zeros(M, 2, dtype=torch.long)
    start = 0
    for r in range(1, M + 1):
        n_r = math.comb(M, r)
        order_slices[r - 1, 0] = start
        order_slices[r - 1, 1] = start + n_r
        start += n_r
    assert start == K

    # subset[S, T] records whether T is contained in S; mobius uses the same axes.
    subset = (support[None, :, :] <= support[:, None, :]).all(-1)
    diff = (support[:, None, :] & ~support[None, :, :]).sum(-1)
    mobius = subset.float() * ((-1.0) ** diff.float())

    order_weights = torch.zeros(K, dtype=torch.float32)
    for k in range(K):
        r = int(order[k])
        order_weights[k] = 1.0 / (M * math.comb(M, r))

    bit_to_index = {int((support[k].long() * (2 ** torch.arange(M))).sum()): k for k in range(K)}

    edge_src, edge_mod, edge_tgt = [], [], []
    for r in range(1, M + 1):
        lo, hi = int(order_slices[r - 1, 0]), int(order_slices[r - 1, 1])
        src, mod, tgt = [], [], []
        for local, k in enumerate(range(lo, hi)):
            bits = int((support[k].long() * (2 ** torch.arange(M))).sum())
            for m in range(M):
                if not support[k, m]:
                    continue
                pred_bits = bits ^ (1 << m)
                src.append(bit_to_index[pred_bits] if pred_bits else -1)
                mod.append(m)
                tgt.append(local)
        edge_src.append(torch.tensor(src, dtype=torch.long))
        edge_mod.append(torch.tensor(mod, dtype=torch.long))
        edge_tgt.append(torch.tensor(tgt, dtype=torch.long))

    pairs = []
    for r in range(1, M + 1):
        lo = int(order_slices[r - 1, 0])
        pairs.append(torch.stack([edge_src[r - 1], lo + edge_tgt[r - 1]], dim=1))
    edge_pairs = torch.cat(pairs, dim=0)

    names = tuple("".join(str(m) for m in range(M) if support[k, m]) for k in range(K))

    topo = LatticeTopology(
        M=M,
        K=K,
        support=support,
        order=order,
        order_slices=order_slices,
        subset=subset,
        mobius=mobius,
        order_weights=order_weights,
        edge_pairs=edge_pairs,
        edge_src=tuple(edge_src),
        edge_mod=tuple(edge_mod),
        edge_tgt=tuple(edge_tgt),
        names=names,
    )
    _check_topology(topo)
    return topo


def _check_topology(t: LatticeTopology) -> None:

    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(f"topology invariant violated: {msg}")

    M, K = t.M, t.K
    need(K == 2**M - 1, f"K={K} != 2^{M}-1")
    need(bool(t.support.any(dim=1).all()), "the empty subset must not be enumerated")
    need(len({tuple(row.tolist()) for row in t.support}) == K, "subsets must be unique")
    need(int(t.order.min()) == 1 and int(t.order.max()) == M, "orders must span 1..M")

    need(
        torch.equal(t.support, _build_support(M)),
        "enumeration is not size-graded lexicographic",
    )

    for r in range(1, M + 1):
        lo, hi = int(t.order_slices[r - 1, 0]), int(t.order_slices[r - 1, 1])
        need(bool((t.order[lo:hi] == r).all()), f"order slice {r} is not homogeneous")
        need(hi - lo == math.comb(M, r), f"|G_{r}| != C({M},{r})")
        if r > 1:
            need(lo == int(t.order_slices[r - 2, 1]), f"order slice {r} is not contiguous")
    need(
        int(t.order_slices[0, 0]) == 0 and int(t.order_slices[M - 1, 1]) == K,
        "order slices do not cover [0,K)",
    )

    need(
        torch.equal(t.subset, (t.support[None, :, :] <= t.support[:, None, :]).all(-1)),
        "subset relation does not match the support enumeration",
    )
    need(bool(t.subset.diagonal().all()), "subset relation must be reflexive")
    need(int(t.subset.sum()) == 3**M - 2**M, "wrong number of subset pairs")
    need(bool(t.subset[K - 1].all()), "the full set must contain every subset")

    zeta = t.subset.to(t.mobius.dtype)
    need(torch.equal(zeta @ t.mobius, torch.eye(K, dtype=t.mobius.dtype)), "zeta @ mobius != I")
    need(float(t.mobius.triu(1).abs().sum()) == 0.0, "mobius is not lower-triangular")
    need(torch.equal(t.mobius.diagonal(), torch.ones(K)), "mobius diagonal != 1")

    need(abs(float(t.order_weights.sum()) - 1.0) < 1e-6, "order_weights do not sum to 1")
    for k in range(K):
        want = 1.0 / (M * math.comb(M, int(t.order[k])))
        need(abs(float(t.order_weights[k]) - want) < 1e-6, f"order_weights[{k}] != 1/(M|G_r|)")

    n_edges = 0
    for r in range(1, M + 1):
        src, mod, tgt = t.edge_src[r - 1], t.edge_mod[r - 1], t.edge_tgt[r - 1]
        lo, hi = int(t.order_slices[r - 1, 0]), int(t.order_slices[r - 1, 1])
        g_r = hi - lo
        E_r = src.numel()
        seg = t.edge_pairs[n_edges : n_edges + E_r]
        need(
            torch.equal(seg[:, 0], src) and torch.equal(seg[:, 1], lo + tgt),
            f"order {r}: edge_pairs does not match the per-order edge tables",
        )
        n_edges += E_r
        need(E_r == g_r * r, f"order {r}: E_r={E_r} != |G_r|*r={g_r * r}")
        need(
            torch.equal(tgt, torch.arange(g_r).repeat_interleave(r)),
            f"order {r}: edges are not target-major with r consecutive rows per target",
        )
        gtgt = lo + tgt
        need(bool((t.order[gtgt] == r).all()), f"order {r}: target order mismatch")
        if r == 1:
            need(bool((src == -1).all()), "order 1 sources must be the empty-set sentinel")
            one_hot = t.support[gtgt]
        else:
            need(
                bool((src >= 0).all()) and int(src.max()) < lo,
                f"order {r}: sources must live in the completed prefix",
            )
            need(bool((t.order[src] == r - 1).all()), f"order {r}: sources must be order r-1")
            need(bool((t.support[src] <= t.support[gtgt]).all()), f"order {r}: src not a subset")
            one_hot = t.support[gtgt] & ~t.support[src]
        need(bool((one_hot.sum(-1) == 1).all()), f"order {r}: set difference is not a singleton")
        need(bool((one_hot.long().argmax(-1) == mod).all()), f"order {r}: edge_mod mismatch")

    need(n_edges == M * 2 ** (M - 1), f"total edges {n_edges} != M*2^(M-1)")
    need(t.edge_pairs.shape[0] == n_edges, "edge_pairs must enumerate every cover edge")


class Topology(nn.Module):

    def __init__(self, M: int) -> None:
        super().__init__()
        t = build_topology(M)
        self.M, self.K = t.M, t.K
        self.names = t.names
        for name in (
            "support",
            "order",
            "order_slices",
            "subset",
            "mobius",
            "order_weights",
            "edge_pairs",
        ):
            self.register_buffer(name, getattr(t, name), persistent=False)
        for r in range(1, M + 1):
            self.register_buffer(f"edge_src_r{r}", t.edge_src[r - 1], persistent=False)
            self.register_buffer(f"edge_mod_r{r}", t.edge_mod[r - 1], persistent=False)
            self.register_buffer(f"edge_tgt_r{r}", t.edge_tgt[r - 1], persistent=False)
        self._spans = tuple(
            (int(t.order_slices[r, 0]), int(t.order_slices[r, 1])) for r in range(M)
        )

    def edges(self, r: int) -> tuple[Tensor, Tensor, Tensor]:
        return (
            getattr(self, f"edge_src_r{r}"),
            getattr(self, f"edge_mod_r{r}"),
            getattr(self, f"edge_tgt_r{r}"),
        )

    def order_span(self, r: int) -> tuple[int, int]:
        return self._spans[r - 1]

    def extra_repr(self) -> str:
        return f"M={self.M}, K={self.K}, names={self.names}"
