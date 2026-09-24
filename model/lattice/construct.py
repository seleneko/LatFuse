from __future__ import annotations

import torch
import torch.nn as nn
from ..utils.layers import masked_zero
from ..lattice.refine import EdgeRefiner
from ..lattice.topology import Topology
from ..config import FusionConfig
from ..utils.types import KVCache, MaskSet
from torch import Tensor


class SubsetConstructor(nn.Module):


    def __init__(self, cfg: FusionConfig, topology: Topology) -> None:
        super().__init__()

        self.topology = topology
        self.refiner = EdgeRefiner(cfg)
        self.M, self.K, self.d_h = cfg.M, cfg.K, cfg.d_h

    def forward(self, kv: KVCache, masks: MaskSet) -> tuple[Tensor, Tensor]:

        B, _, N = kv.key_valid.shape
        topo = self.topology
        slabs: list[Tensor] = []
        gamma_by_order: list[Tensor] = []
        h_done: Tensor | None = None

        for r in range(1, self.M + 1):
            src, mod, tgt = topo.edges(r)
            lo, hi = topo.order_span(r)
            g_r = hi - lo
            E_r = src.numel()

            if r == 1:
                h_prev = kv.k.new_zeros(B, E_r, N, self.d_h)
            else:
                h_prev = h_done.index_select(1, src)

            tgt_global = lo + tgt
            target_valid = masks.subset_valid.index_select(1, tgt_global)

            z, gamma_e = self.refiner(h_prev, mod, kv, target_valid)
            gamma_by_order.append(gamma_e)


            # Topology groups each target's r incoming edges in consecutive slots.
            h_r = z.view(B, g_r, r, N, self.d_h).mean(dim=2)

            h_r = masked_zero(h_r, masks.subset_valid[:, lo:hi])
            slabs.append(h_r)
            h_done = h_r if h_done is None else torch.cat([h_done, h_r], dim=1)

        return torch.cat(slabs, dim=1), torch.cat(gamma_by_order, dim=1)
