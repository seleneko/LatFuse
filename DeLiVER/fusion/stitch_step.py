from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from ...model.lattice.construct import SubsetConstructor
from ...model.context.context import ModalityContext
from ...model.utils.layers import build_masks
from ...model.utils.heads import SubsetPredictor
from ...model.utils.heads import MobiusReadout
from ...model.lattice.topology import Topology
from ...model.config import FusionConfig

from .topology_ext import (
    loo_full_indices,
    proper_edge_count,
    proper_subset_count,
    trunc_order_weights,
)


class StitchStep(nn.Module):


    def __init__(
        self,
        num_modalities: int,
        channels: int,
        num_classes: int,
        d_x: int = 64,
        d_h: int = 64,
        d_u: Optional[int] = None,
        heads: int = 8,
        refiner_steps: int = 2,
        ffn_mult: float = 4.0,
        max_len: int = 4096,
    ) -> None:
        super().__init__()
        M = int(num_modalities)
        if M < 3:
            raise ValueError(f"StitchStep requires at least 3 modalities, got {M}")
        self.M = M
        self.Kp = proper_subset_count(M)
        self.Ep = proper_edge_count(M)

        cfg = FusionConfig(
            d_enc=[int(channels)] * M,
            M=M,
            d_x=int(d_x),
            d_h=int(d_h),
            H=int(heads),
            tower={"kind": "identity"},
            context={"encoder": "linear", "proj_bias": False, "input_layernorm": False},
            embed={
                "pi_z_kind": "none",
                "mu_kind": "learned",
                "pos_gate": (0.0,) * M,
                "max_len": int(max_len),
            },
            refiner={
                "T": int(refiner_steps),
                "neighbourhood": "point",
                "ffn_mult": float(ffn_mult),
            },
            readout={"d_u": d_u, "ffn_mult": float(ffn_mult)},
            head={"task_mode": "positionwise", "d_out": int(num_classes)},
        )
        sub_cfg = FusionConfig(
            d_enc=[int(channels)] * (M - 1),
            M=M - 1,
            d_x=int(d_x),
            d_h=int(d_h),
            H=int(heads),
            embed={"pi_z_kind": "none", "pos_gate": (0.0,) * (M - 1)},

            readout={"d_u": d_u, "ffn_mult": float(ffn_mult)},
            head={"task_mode": "positionwise", "d_out": int(channels)},
        )
        self.cfg, self.sub_cfg = cfg, sub_cfg

        self.topology = Topology(M)
        self.context = ModalityContext(cfg)
        self.construct = SubsetConstructor(cfg, self.topology)
        self.predictor = SubsetPredictor(cfg)
        self.sub_topology = Topology(M - 1)
        self.readout = MobiusReadout(sub_cfg, self.sub_topology)
        # Start the added residual branch at zero to preserve its input features.
        nn.init.zeros_(self.readout.W_task.weight)
        nn.init.zeros_(self.readout.W_task.bias)


        support = self.topology.support.cpu()
        order = self.topology.order.cpu()
        assert bool(support[-1].all()), "The top slot must be the last row in cardinality-graded enumeration"
        assert int(order[self.Kp]) == M
        loo_full = loo_full_indices(support, order, M)
        sub_support = self.sub_topology.support.cpu()
        for j in range(M):
            cols = [c for c in range(M) if c != j]

            assert torch.equal(support[loo_full[j]][:, cols], sub_support), (
                f"receiver {j}: leave-one-out row order mismatch vs Topology(M-1)"
            )
            self.register_buffer(f"loo_full_j{j}", loo_full[j], persistent=False)


        self.register_buffer(
            "order_weights_trunc", trunc_order_weights(order, M), persistent=False
        )
        self.register_buffer(
            "subset_proper", self.topology.subset[: self.Kp, : self.Kp].clone(), persistent=False
        )
        self.register_buffer(
            "edge_pairs_proper", self.topology.edge_pairs[: self.Ep].clone(), persistent=False
        )
        assert int(self.edge_pairs_proper[:, 1].max()) < self.Kp


    def _mobius_fp32(self, h_proper: Tensor) -> Tensor:

        mob = self.topology.mobius[: self.Kp, : self.Kp].float()
        if h_proper.is_cuda:
            with torch.cuda.amp.autocast(enabled=False):
                return torch.einsum("st,btnd->bsnd", mob, h_proper.float())
        return torch.einsum("st,btnd->bsnd", mob, h_proper.float())


    def forward(
        self, feats: List[Tensor], H: int, W: int
    ) -> Tuple[List[Tensor], Optional[Dict[str, Tensor]]]:
        assert len(feats) == self.M, f"expected {self.M} streams, got {len(feats)}"
        B, N, _ = feats[0].shape
        device = feats[0].device


        token_valid = torch.ones(B, self.M, N, dtype=torch.bool, device=device)
        masks = build_masks(token_valid, self.topology.support)
        sub_masks = build_masks(token_valid[:, : self.M - 1], self.sub_topology.support)

        x, _ = self.context(list(feats), masks.token_valid)
        kv = self.construct.refiner.build_kv(x, masks.token_valid)
        h, gamma_e = self.construct(kv, masks)

        deltas: List[Tensor] = []
        for j in range(self.M):
            # Receiver j reads only subsets that exclude its own modality stream.
            h_sub = h.index_select(1, getattr(self, f"loo_full_j{j}"))
            o_task, _, _ = self.readout(h_sub, sub_masks)
            deltas.append(o_task)

        aux: Optional[Dict[str, Tensor]] = None
        if self.training:
            o_subset = self.predictor(h, masks)[:, : self.Kp]
            subset_logits = o_subset.permute(0, 1, 3, 2).reshape(B, self.Kp, -1, H, W)
            aux = {
                "subset_logits": subset_logits,
                "gamma_e": gamma_e[:, : self.Ep],
                "p": self._mobius_fp32(h[:, : self.Kp]),
            }
        return deltas, aux
