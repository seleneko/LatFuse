from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
from ..model import FusionConfig, LatFuse
from ..model.encoders import OmicsPerceiverEncoder, PerceiverConfig
from ..model.utils.layers import no_decay_param_ids
from ..model.utils.types import FusionOutput


@dataclass(frozen=True)
class BrcaOutput:

    logits: torch.Tensor
    fusion: FusionOutput


class BrcaModel(nn.Module):

    def __init__(
        self,
        config: FusionConfig,
        input_dropout: float = 0.5,
        num_class: int = 5,
        *,
        perceiver: PerceiverConfig | None = None,
        input_dims: Sequence[int] | None = None,
    ) -> None:
        super().__init__()

        self.fuser = LatFuse(config=config)
        cfg = self.fuser.config

        if cfg.M != 3:
            raise ValueError("BRCA expects three modalities")
        if cfg.head.task_mode != "global":
            raise ValueError(
                f"BRCA has one label per sample; head.task_mode must be 'global', "
                f"got {cfg.head.task_mode!r}"
            )
        if cfg.head.d_out != num_class:
            raise ValueError(f"head.d_out={cfg.head.d_out} must equal num_class={num_class}")

        self.drop = nn.Dropout(input_dropout)
        self.perceiver = None
        self.n_tokens = 1
        if perceiver is not None:
            if input_dims is None or len(input_dims) != cfg.M:
                raise ValueError("Perceiver requires the raw input_dims for all three BRCA modalities")
            if len(set(cfg.d_enc)) != 1 or cfg.context.encoder != "linear":
                raise ValueError("Perceiver requires equal d_enc widths and a linear fusion context")
            if cfg.embed.max_len < perceiver.num_latents:
                raise ValueError("embed.max_len must cover all Perceiver latent tokens")
            self.perceiver = OmicsPerceiverEncoder(input_dims, output_dim=cfg.d_enc[0], config=perceiver)
            self.n_tokens = self.perceiver.n_tokens

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        x3: torch.Tensor,
        token_valid: torch.Tensor,
    ) -> BrcaOutput:

        if token_valid.dtype is not torch.bool:
            raise TypeError("BRCA token_valid must be bool")
        if token_valid.shape != (x1.shape[0], 3, 1):
            raise ValueError("BRCA token_valid must have shape (B, 3, 1), marking whole modalities")
        if self.perceiver is None:
            e = [self.drop(x).unsqueeze(1) for x in (x1, x2, x3)]
        else:
            xs = [self.drop(x.masked_fill(~token_valid[:, m, :], 0.0))
                  for m, x in enumerate((x1, x2, x3))]
            e = self.perceiver(xs)
            token_valid = token_valid.expand(-1, -1, self.n_tokens)
        fused = self.fuser(e, token_valid=token_valid)

        if fused.o_task.dim() != 2:
            raise ValueError(
                f"expected global o_task (B, d_out), got {tuple(fused.o_task.shape)}"
            )
        return BrcaOutput(logits=fused.o_task, fusion=fused)

    def no_weight_decay_ids(self) -> set[int]:
        return no_decay_param_ids(self)
