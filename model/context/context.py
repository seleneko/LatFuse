from __future__ import annotations

import torch
import torch.nn as nn
from ..utils.layers import IndexEmbedding, build_pos_gate, masked_zero
from ..context.encoder import build_encoder
from ..context.tower import build_tower
from ..config import FusionConfig
from torch import Tensor


class ModalityContext(nn.Module):

    def __init__(self, cfg: FusionConfig) -> None:
        super().__init__()

        M, d_x = cfg.M, cfg.d_x
        self.M, self.d_x, self.n_max = M, d_x, cfg.embed.max_len

        self.in_ln = nn.ModuleList(
            nn.LayerNorm(cfg.d_enc[m]) if cfg.context.input_layernorm else nn.Identity()
            for m in range(M)
        )
        self.proj = nn.ModuleList(
            build_encoder(
                cfg.context.encoder,
                cfg.d_enc[m],
                d_x,
                bias=cfg.context.proj_bias,
                dropout=cfg.context.encoder_dropout,
                gate=cfg.context.encoder_gate,
            )
            for m in range(M)
        )
        self.towers = nn.ModuleList(build_tower(cfg.tower, d_x) for _ in range(M))

        self.pi_x = IndexEmbedding(cfg.embed.max_len, d_x, "sinusoidal")
        self.mu = IndexEmbedding(
            M,
            d_x,
            cfg.embed.mu_kind,
            init_std=cfg.embed.learned_std,
            no_decay=cfg.embed.mu_no_decay,
        )
        self.register_buffer("pos_gate", build_pos_gate(cfg.embed.pos_gate, M), persistent=False)

    def forward(self, e, token_valid: Tensor) -> tuple[Tensor, Tensor | None]:

        if len(e) != self.M:
            raise ValueError(f"expected {self.M} encoder outputs, got {len(e)}")
        N = e[0].shape[1]
        if N > self.n_max:
            raise ValueError(f"N={N} exceeds embed.max_len={self.n_max}")
        pi = self.pi_x(length=N)
        mu = self.mu()

        outs, gates = [], []
        for m in range(self.M):
            if e[m].shape[1] != N:
                raise ValueError(f"modality {m} has N={e[m].shape[1]}, expected {N}")
            valid_m = token_valid[:, m, :]
            u = self.in_ln[m](e[m])
            u, g = self.proj[m](u)
            u = masked_zero(u, valid_m)
            u = masked_zero(u + self.pos_gate[0, m] * pi.unsqueeze(0), valid_m)
            u = self.towers[m](u, valid_m)
            u = u + mu[m].view(1, 1, -1)
            outs.append(masked_zero(u, valid_m))
            if g is not None:
                n_valid = valid_m.sum(-1).clamp(min=1).to(g.dtype)
                gates.append((g * valid_m.to(g.dtype)).sum(-1) / n_valid)
        feature_gate_mean = torch.stack(gates, dim=1) if gates else None
        return torch.stack(outs, dim=1), feature_gate_mean

    def no_weight_decay(self) -> set[str]:
        return {"mu.table"} if isinstance(self.mu.table, nn.Parameter) else set()
