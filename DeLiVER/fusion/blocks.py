from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch.nn as nn
from torch import Tensor

from semseg.models.backbones.stitchfusion import MLP, Attention, Bi_direct_adapter
from semseg.models.layers import DropPath

from .stitch_step import StitchStep


class BlockLatticeStitch(nn.Module):
    def __init__(
        self,
        dim: int,
        head: int,
        sr_ratio: int = 1,
        dpr: float = 0.0,
        num_modalities: int = 2,
        num_classes: int = 25,
        stitch_kwargs: Optional[dict] = None,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, head, sr_ratio)
        self.drop_path = DropPath(dpr) if dpr > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * 4))


        for i in range(num_modalities):
            for j in range(num_modalities):
                if i < j:
                    setattr(self, f"adap_t_mlp{i + 1}{j + 1}", Bi_direct_adapter(dim))


        self.stitch = StitchStep(
            num_modalities=num_modalities,
            channels=dim,
            num_classes=num_classes,
            **(stitch_kwargs or {}),
        )

    def forward(
        self, inputs: List[Tensor], H: int, W: int
    ) -> Tuple[List[Tensor], Optional[Dict[str, Tensor]]]:
        outputs = [x.clone() for x in inputs]


        for i in range(len(inputs)):
            x = outputs[i]
            outputs[i] = x + self.drop_path(self.attn(self.norm1(x), H, W))


        deltas, aux = self.stitch(outputs, H, W)
        for j in range(len(outputs)):
            outputs[j] = outputs[j] + self.drop_path(deltas[j])


        outputs_orig_beforeMLP = outputs
        for i in range(len(inputs)):
            x = outputs[i]
            outputs[i] = x + self.drop_path(self.mlp(self.norm2(x), H, W))
        for i in range(len(inputs)):
            x_ori = outputs_orig_beforeMLP[i]
            for j in range(len(inputs)):
                if i != j:
                    xi = outputs[j]
                    if i < j:
                        adap_t_mlp = getattr(self, f"adap_t_mlp{i + 1}{j + 1}")
                    else:
                        adap_t_mlp = getattr(self, f"adap_t_mlp{j + 1}{i + 1}")
                    outputs[j] = xi + self.drop_path(adap_t_mlp(self.norm2(x_ori)))

        return outputs, aux
