from __future__ import annotations

import math

import torch
import torch.nn as nn
from ..utils.layers import guarded_softmax, masked_zero
from ..config import TowerConfig
from torch import Tensor


class _SelfAttn(nn.Module):

    def __init__(self, d_x: int, H: int, dropout: float = 0.0) -> None:
        super().__init__()

        assert d_x % H == 0, f"H={H} must divide d_x={d_x}"
        self.H, self.d_k = H, d_x // H
        self.scale = 1.0 / math.sqrt(self.d_k)
        self.W_Q = nn.Linear(d_x, d_x, bias=False)
        self.W_K = nn.Linear(d_x, d_x, bias=False)
        self.W_V = nn.Linear(d_x, d_x, bias=False)
        self.W_O = nn.Linear(d_x, d_x, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)
        for lin in (self.W_Q, self.W_K, self.W_V, self.W_O):
            nn.init.normal_(lin.weight, std=0.02)

    def forward(self, u: Tensor, key_valid: Tensor) -> Tensor:

        B, N, d_x = u.shape
        H, d_k = self.H, self.d_k
        Q = self.W_Q(u).view(B, N, H, d_k).permute(0, 2, 1, 3)
        Kt = self.W_K(u).view(B, N, H, d_k).permute(0, 2, 1, 3)
        V = self.W_V(u).view(B, N, H, d_k).permute(0, 2, 1, 3)
        scores = torch.einsum("bhqd, bhkd -> bhqk", Q, Kt) * self.scale
        allow = key_valid[:, None, None, :].expand_as(scores)
        attn = self.attn_drop(guarded_softmax(scores, allow))
        out = torch.einsum("bhqk, bhkd -> bhqd", attn, V)
        out = out.permute(0, 2, 1, 3).reshape(B, N, d_x)
        return self.out_drop(self.W_O(out))


class TowerBlock(nn.Module):

    def __init__(
        self,
        d_x: int,
        H: int,
        ffn_mult: float = 4.0,
        attn_dropout: float = 0.0,
        ffn_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        d_ff = max(1, int(round(d_x * ffn_mult)))
        self.ln1 = nn.LayerNorm(d_x)
        self.attn = _SelfAttn(d_x, H, dropout=attn_dropout)
        self.ln2 = nn.LayerNorm(d_x)
        self.ffn = nn.Sequential(
            nn.Linear(d_x, d_ff),
            nn.ReLU(),
            nn.Dropout(ffn_dropout),
            nn.Linear(d_ff, d_x),
            nn.Dropout(ffn_dropout),
        )

    def forward(self, h: Tensor, key_valid: Tensor) -> Tensor:
        h = h + self.attn(self.ln1(h), key_valid)
        h = h + self.ffn(self.ln2(h))
        return masked_zero(h, key_valid)


class ContextTower(nn.Module):

    def __init__(
        self,
        d_x: int,
        H: int,
        L_m: int = 1,
        ffn_mult: float = 4.0,
        attn_dropout: float = 0.0,
        ffn_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.blocks = nn.ModuleList(
            TowerBlock(d_x, H, ffn_mult, attn_dropout, ffn_dropout) for _ in range(L_m)
        )

    def forward(self, h: Tensor, key_valid: Tensor) -> Tensor:

        h = masked_zero(h, key_valid)
        for blk in self.blocks:
            h = blk(h, key_valid)
        return h


class IdentityTower(nn.Module):

    def forward(self, h: Tensor, key_valid: Tensor) -> Tensor:
        return masked_zero(h, key_valid)


class BiLSTMTower(nn.Module):

    def __init__(self, d_x: int, dropout: float = 0.1) -> None:
        super().__init__()

        assert d_x % 2 == 0, f"d_x={d_x} must be even for a bidirectional LSTM"
        self.lstm = nn.LSTM(d_x, d_x // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.gamma = nn.Parameter(torch.ones(d_x))
        self.beta = nn.Parameter(torch.zeros(d_x))
        self.drop = nn.Dropout(dropout)

    def forward(self, h: Tensor, key_valid: Tensor) -> Tensor:

        N = h.shape[1]
        counts = key_valid.long().sum(dim=1)
        lengths = counts.clamp(min=1)
        pos = torch.arange(N, device=h.device)[None, :]

        prefix = bool(((pos < counts[:, None]) == key_valid).all())
        if not prefix:
            raise ValueError(
                "BiLSTMTower requires prefix-contiguous validity; interior holes make "
                "pack_padded_sequence consume the wrong frames."
            )
        h = masked_zero(h, key_valid)
        packed = nn.utils.rnn.pack_padded_sequence(
            h, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=N)
        out = self.drop(out * self.gamma + self.beta)
        return masked_zero(out, key_valid)


def build_tower(cfg: TowerConfig, d_x: int) -> nn.Module:

    if cfg.kind == "transformer":
        if cfg.L_m == 0:
            return IdentityTower()
        return ContextTower(
            d_x,
            cfg.H if cfg.H is not None else 8,
            cfg.L_m,
            cfg.ffn_mult,
            cfg.attn_dropout,
            cfg.ffn_dropout,
        )
    if cfg.kind == "identity":
        return IdentityTower()
    if cfg.kind == "bilstm":
        return BiLSTMTower(d_x, cfg.bilstm_dropout)
    raise ValueError(f"tower.kind must be transformer|identity|bilstm, got {cfg.kind!r}")
