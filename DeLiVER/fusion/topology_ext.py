from __future__ import annotations

import math
from typing import List

import torch
from torch import Tensor


def proper_subset_count(M: int) -> int:

    return 2 ** M - 2


def proper_edge_count(M: int) -> int:

    return M * 2 ** (M - 1) - M


def trunc_order_weights(order: Tensor, M: int) -> Tensor:

    Kp = proper_subset_count(M)
    w = torch.zeros(Kp, dtype=torch.float32)
    for k in range(Kp):
        r = int(order[k])
        assert 1 <= r <= M - 1, f"subset {k} has order {r}, expected 1..{M - 1}"
        w[k] = 1.0 / ((M - 1) * math.comb(M, r))
    assert abs(float(w.sum()) - 1.0) < 1e-6
    return w


def loo_subset_indices(support: Tensor, order: Tensor, M: int) -> List[List[Tensor]]:

    Kp = proper_subset_count(M)
    out: List[List[Tensor]] = []
    for j in range(M):
        per_r: List[Tensor] = []
        for r in range(1, M):
            idx = [
                k
                for k in range(Kp)
                if int(order[k]) == r and not bool(support[k, j])
            ]
            assert len(idx) == math.comb(M - 1, r)
            per_r.append(torch.tensor(idx, dtype=torch.long))
        out.append(per_r)
    return out


def loo_full_indices(support: Tensor, order: Tensor, M: int) -> List[Tensor]:

    return [torch.cat(per_r) for per_r in loo_subset_indices(support, order, M)]
