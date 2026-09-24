from __future__ import annotations

import math

import torch
import torch.nn as nn
from ..config import FusionConfig
from ..utils.layers import masked_mean, masked_zero
from ..lattice.topology import Topology
from ..utils.types import MaskSet
from torch import Tensor


class MobiusReadout(nn.Module):


    def __init__(self, cfg: FusionConfig, topology: Topology) -> None:
        super().__init__()

        self.topology = topology
        self.M = cfg.M
        d_h, d_u = cfg.d_h, cfg.readout.d_u
        self.d_u = d_u
        self.task_mode = cfg.head.task_mode

        self.W_mob = nn.ModuleList(nn.Linear(d_h, d_u, bias=False) for _ in range(self.M))

        d_ff = max(1, int(round(d_u * cfg.readout.ffn_mult)))
        self.chi = nn.Sequential(
            nn.Linear(d_u, d_ff, bias=False),
            nn.ReLU(),
            nn.Linear(d_ff, d_u, bias=False),
        )

        self.ln_psi = nn.LayerNorm(2 * d_u)
        self.psi = nn.Sequential(nn.Linear(2 * d_u, d_ff), nn.ReLU(), nn.Linear(d_ff, d_u))

        self.ln_task = nn.LayerNorm(d_u) if cfg.readout.pretask_norm else None
        self.W_task = nn.Linear(d_u, cfg.head.d_out, bias=True)

    def _mobius_components(self, h: Tensor) -> Tensor:

        # Use at least float32 for the alternating sum to limit cancellation error.
        acc = torch.promote_types(h.dtype, torch.float32)
        with torch.autocast(device_type=h.device.type, enabled=False):
            return torch.einsum("st, btnd -> bsnd", self.topology.mobius.to(acc), h.to(acc)).to(h.dtype)

    def _predict_task(self, c_r: Tensor, masks: MaskSet) -> Tensor:

        if self.task_mode == "global":
            pooled = masked_mean(c_r, masks.union_valid, masks.n_valid_union)
            if self.ln_task is not None:
                pooled = self.ln_task(pooled)
            return self.W_task(pooled)

        cc = self.ln_task(c_r) if self.ln_task is not None else c_r
        return masked_zero(self.W_task(cc), masks.union_valid)

    def forward(
        self,
        h: Tensor,
        masks: MaskSet,
    ) -> tuple[Tensor, Tensor, Tensor]:

        B, K, N, _ = h.shape
        topo = self.topology

        p = self._mobius_components(h)

        c_r = h.new_zeros(B, N, self.d_u)
        zero_g_r = h.new_zeros(B, N, self.d_u)
        for r in range(1, self.M + 1):
            lo, hi = topo.order_span(r)
            u_S = self.W_mob[r - 1](p[:, lo:hi])
            g_r = (u_S + self.chi(u_S)).sum(dim=1) / math.sqrt(hi - lo)

            # Subtract the response at g_r == 0 to preserve c_r when this order adds nothing.
            c_r = (
                c_r
                + g_r
                + self.psi(self.ln_psi(torch.cat([c_r, g_r], dim=-1)))
                - self.psi(self.ln_psi(torch.cat([c_r, zero_g_r], dim=-1)))
            )

        return self._predict_task(c_r, masks), p, c_r


class SubsetPredictor(nn.Module):

    def __init__(self, cfg: FusionConfig) -> None:
        super().__init__()

        self.task_mode = cfg.head.task_mode
        self.ln_subset = nn.LayerNorm(cfg.d_h)
        self.W_subset = nn.Linear(cfg.d_h, cfg.head.d_out, bias=True)

    def forward(self, h: Tensor, masks: MaskSet) -> Tensor:

        if self.task_mode == "global":
            h_bar = masked_mean(self.ln_subset(h), masks.subset_valid, masks.n_valid_subset)
            return self.W_subset(h_bar)

        return masked_zero(self.W_subset(self.ln_subset(h)), masks.subset_valid)
