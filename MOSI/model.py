from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.nn as nn
from ..model import FusionConfig, LatFuse
from ..model.utils.types import FusionOutput


@dataclass(frozen=True)
class MosiOutput:

    pred: torch.Tensor
    fusion: FusionOutput


class MosiModel(nn.Module):

    def __init__(
        self,
        config: FusionConfig,
        use_bert: bool = False,
        bert_name: str = "bert-base-uncased",
    ) -> None:
        super().__init__()
        self.use_bert = use_bert
        self.fuser = LatFuse(config=config)
        if config.head.task_mode != "global" or config.head.d_out != 1:
            raise ValueError("MOSI requires a global scalar task head")

        self.bert = None
        if use_bert:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from transformers import BertModel

            self.bert = BertModel.from_pretrained(bert_name, add_pooling_layer=False)
            self.bert_ln = nn.LayerNorm(self.bert.config.hidden_size)
            d_text = self.fuser.config.d_enc[0]
            assert d_text == self.bert.config.hidden_size, (
                f"d_enc[0]={d_text} must equal BERT hidden size "
                f"{self.bert.config.hidden_size} when use_bert=True"
            )

    def forward(
        self,
        text: torch.Tensor,
        audio: torch.Tensor,
        vision: torch.Tensor,
        token_valid: torch.Tensor,
        text_bert: torch.Tensor | None = None,
    ) -> MosiOutput:
        if self.use_bert:
            if text_bert is None:
                raise ValueError("use_bert=True requires text_bert (B,3,N) ids")
            ids, attn, types = text_bert[:, 0, :], text_bert[:, 1, :], text_bert[:, 2, :]
            hidden = self.bert(
                input_ids=ids, attention_mask=attn, token_type_ids=types
            ).last_hidden_state
            text_feat = self.bert_ln(hidden)
        else:
            text_feat = text

        fused = self.fuser(
            [text_feat, audio, vision],
            token_valid=token_valid,
        )
        return MosiOutput(pred=fused.o_task.squeeze(-1), fusion=fused)
