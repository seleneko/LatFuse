from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn

from ..model import FusionConfig, LatFuse
from ..model.encoders import PerceiverConfig
from ..model.utils.layers import no_decay_param_ids
from .encoders import build_encoder


class OmicsLatFuse(nn.Module):
    def __init__(self, in_dims: Sequence[int], config: FusionConfig, *,
                 encoder: str = "mmdynamics", encoder_dim: int = 1000,
                 encoder_dropout: float = 0.5, perceiver: PerceiverConfig | None = None):
        super().__init__()
        self.encoder = build_encoder(encoder, in_dims, hidden=encoder_dim,
                                     dropout=encoder_dropout, perceiver=perceiver)
        if config.M != len(in_dims) or list(config.d_enc) != self.encoder.out_dim:
            raise ValueError("FusionConfig M/d_enc must match the front encoder")
        if self.encoder.n_tokens > 1 and config.head.task_mode != "global":
            raise ValueError("multi-token omics classification requires a global head")
        if config.embed.max_len < self.encoder.n_tokens:
            raise ValueError("embed.max_len must cover all front encoder tokens")
        self.fusion = LatFuse(config=config)

    def forward(self, xs: Sequence[Tensor]):
        features, auxiliary = self.encoder(xs)
        tokens = [feature.unsqueeze(1) if feature.ndim == 2 else feature for feature in features]
        token_valid = xs[0].new_ones(xs[0].shape[0], len(tokens), self.encoder.n_tokens, dtype=torch.bool)
        return self.fusion(tokens, token_valid), auxiliary

    def no_weight_decay_ids(self) -> set[int]:
        return no_decay_param_ids(self)


def classification_logits(output) -> Tensor:
    logits = output.o_task
    if logits.ndim == 2:
        return logits
    if logits.ndim == 3 and logits.shape[1] == 1:
        return logits[:, 0]
    raise ValueError(f"expected (B, C) or (B, 1, C) logits, got {tuple(logits.shape)}")
