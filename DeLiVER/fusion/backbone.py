from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from semseg.models.backbones.stitchfusion import (
    Block_every_one,
    FeatureCross,
    PatchEmbed,
    mit_settings,
)

from .blocks import BlockLatticeStitch


class LatFuseBackbone(nn.Module):
    def __init__(
        self,
        model_name: str = "B2",
        modals: Optional[List[str]] = None,
        num_classes: int = 25,
        stitch: Optional[dict] = None,
    ) -> None:
        super().__init__()
        modals = list(modals) if modals is not None else ["img", "depth", "event", "lidar"]
        assert model_name in mit_settings, f"Model name should be in {list(mit_settings)}"
        embed_dims, depths = mit_settings[model_name]


        self.modals = modals[1:] if len(modals) > 1 else []
        self.num_modals = len(self.modals)
        self.channels = embed_dims
        self.num_stages = 4
        drop_path_rate = 0.1

        stitch = dict(stitch or {})
        site_stage = int(stitch.pop("stage", 4))
        site_block = int(stitch.pop("block_index", -1))
        assert 1 <= site_stage <= 4, f"stitch stage must be 1..4, got {site_stage}"
        self.stitch_site = (site_stage, site_block % depths[site_stage - 1])

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        pano_1 = [1, 2, 5, 8]
        pano_2 = [8, 4, 2, 1]

        cur = 0
        for i in range(self.num_stages):
            if i > 0:
                cur += depths[i - 1]
            patch_embed = PatchEmbed(
                3 if i == 0 else embed_dims[i - 1],
                embed_dims[i],
                7 if i == 0 else 3,
                4 if i == 0 else 2,
                7 // 2 if i == 0 else 3 // 2,
            )
            blocks = []
            for j in range(depths[i]):
                if (i + 1) == self.stitch_site[0] and j == self.stitch_site[1]:
                    blocks.append(
                        BlockLatticeStitch(
                            embed_dims[i],
                            pano_1[i],
                            pano_2[i],
                            dpr[cur + j],
                            self.num_modals + 1,
                            num_classes,
                            stitch_kwargs=stitch,
                        )
                    )
                else:
                    blocks.append(
                        Block_every_one(
                            embed_dims[i], pano_1[i], pano_2[i], dpr[cur + j], self.num_modals + 1
                        )
                    )
            block = nn.ModuleList(blocks)
            norm = nn.LayerNorm(embed_dims[i])

            setattr(self, f"patch_embed{i + 1}", patch_embed)
            setattr(self, f"block{i + 1}", block)
            setattr(self, f"norm{i + 1}", norm)

        feature_cross = FeatureCross(self.channels, num_modals=self.num_modals + 1)
        setattr(self, "feature_cross", feature_cross)

    def forward(self, x: List[Tensor]) -> Tuple[List[Tensor], Optional[Dict[str, Tensor]]]:
        x_in = [t.clone() for t in x]
        B = x[0].shape[0]
        outs: List[Tensor] = []
        aux: Optional[Dict[str, Tensor]] = None

        for i in range(self.num_stages):
            patch_embed = getattr(self, f"patch_embed{i + 1}")
            for kk in range(len(x)):
                x_in[kk], H, W = patch_embed(x_in[kk])

            block = getattr(self, f"block{i + 1}")
            for blk in block:
                out = blk(x_in, H, W)
                if isinstance(out, tuple):
                    x_in, blk_aux = out
                    if blk_aux is not None:
                        aux = blk_aux
                else:
                    x_in = out

            norm = getattr(self, f"norm{i + 1}")
            for kk in range(len(x)):
                x_in[kk] = norm(x_in[kk]).reshape(B, H, W, -1).permute(0, 3, 1, 2)

            x_fusion = self.feature_cross(x_in, layer_idx=i)
            outs.append(x_fusion)

        return outs, aux
