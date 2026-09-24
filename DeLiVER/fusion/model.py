from __future__ import annotations

import math
from typing import List

import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F

from semseg.models.base import load_dualpath_model
from semseg.models.heads import SegFormerHead
from semseg.models.layers import trunc_normal_

from .backbone import LatFuseBackbone
from .stitch_step import StitchStep


class LatFuseSegmentation(nn.Module):
    def __init__(
        self,
        backbone: str = "B2",
        num_classes: int = 25,
        modals: List[str] = ("img", "depth", "event", "lidar"),
        stitch: dict = None,
    ) -> None:
        super().__init__()
        variant = str(backbone)
        self.modals = list(modals)
        self.backbone = LatFuseBackbone(variant, self.modals, num_classes, stitch)
        self.decode_head = SegFormerHead(
            self.backbone.channels, 256 if variant in ("B0", "B1") else 512, num_classes
        )
        self._selective_init()


    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out // m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def _selective_init(self) -> None:
        for name, m in self.named_modules():
            if "stitch" in name.split("."):
                continue
            self._init_weights(m)


    def forward(self, x: List[Tensor]):
        feats, aux = self.backbone(x)
        y = self.decode_head(feats)
        y = F.interpolate(y, size=x[0].shape[2:], mode="bilinear", align_corners=False)
        if self.training and aux is not None:
            return y, aux
        return y

    def init_pretrained(self, pretrained: str = None) -> None:


        if pretrained:
            load_dualpath_model(self.backbone, pretrained)

    @property
    def stitch_module(self) -> StitchStep:
        for m in self.modules():
            if isinstance(m, StitchStep):
                return m
        raise RuntimeError("no StitchStep found in model")
