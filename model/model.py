from __future__ import annotations

from typing import Sequence

import torch.nn as nn
from .lattice.construct import SubsetConstructor
from .context.context import ModalityContext
from .utils.layers import build_masks
from .utils.heads import MobiusReadout, SubsetPredictor
from .lattice.topology import Topology
from .config import FusionConfig
from .utils.types import FusionOutput
from torch import Tensor


class LatFuse(nn.Module):


    def __init__(self, **cfg_kwargs) -> None:
        super().__init__()
        cfg = cfg_kwargs.get("config")
        if cfg is None:
            cfg = FusionConfig(**cfg_kwargs)
        self.config = cfg

        self.topology = Topology(cfg.M)
        assert abs(float(self.topology.order_weights.sum()) - 1.0) < 1e-6
        self.context = ModalityContext(cfg)
        self.construct = SubsetConstructor(cfg, self.topology)
        self.readout = MobiusReadout(cfg, self.topology)
        self.predictor = SubsetPredictor(cfg)

    def forward(
        self,
        e: Sequence[Tensor],
        token_valid: Tensor,
    ) -> FusionOutput:

        masks = build_masks(token_valid, self.topology.support)
        x, feature_gate_mean = self.context(e, masks.token_valid)
        kv = self.construct.refiner.build_kv(x, masks.token_valid)
        h, gamma_e = self.construct(kv, masks)
        o_task, p, c_M = self.readout(h, masks)
        o_subset = self.predictor(h, masks)
        return FusionOutput(
            o_task=o_task,
            o_subset=o_subset,
            p=p,
            h=h,
            c_M=c_M,
            valid_mask=masks.union_valid,
            order_weights=self.topology.order_weights,
            subset=self.topology.subset,
            edge_pairs=self.topology.edge_pairs,
            gamma_e=gamma_e,
            subset_valid=masks.subset_valid,
            n_valid_subset=masks.n_valid_subset,
            feature_gate_mean=feature_gate_mean,
        )

    def no_weight_decay_ids(self) -> set[int]:
        from .utils.layers import no_decay_param_ids

        return no_decay_param_ids(self)
