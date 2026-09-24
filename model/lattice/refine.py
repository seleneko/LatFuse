from __future__ import annotations

import math

import torch
import torch.nn as nn
from ..utils.layers import (
    IndexEmbedding,
    cross_attn_allow,
    masked_zero,
    neighbourhood_mask,
    null_augmented_softmax,
)
from ..config import FusionConfig
from ..utils.types import KVCache
from torch import Tensor


class EdgeRefiner(nn.Module):


    def __init__(self, cfg: FusionConfig) -> None:
        super().__init__()

        d_h, d_x, H = cfg.d_h, cfg.d_x, cfg.refiner.H
        self.d_h, self.d_x, self.H = d_h, d_x, H
        self.d_k = d_h // H
        self.scale = 1.0 / math.sqrt(self.d_k)
        self.T = cfg.refiner.T
        self.mode = cfg.refiner.neighbourhood
        self.band_radius = cfg.refiner.band_radius
        self.force_dense = cfg.refiner.force_dense
        self.n_max = cfg.embed.max_len

        self.pi_z = IndexEmbedding(cfg.embed.max_len, d_h, cfg.embed.pi_z_kind)

        self.ln_kv = nn.LayerNorm(d_x) if cfg.refiner.kv_layernorm else nn.Identity()
        self.ln_q = nn.LayerNorm(d_h)
        self.ln_phi = nn.LayerNorm(d_h)
        self.W_Q = nn.Linear(d_h, d_h, bias=False)
        self.W_K = nn.Linear(d_x, d_h, bias=False)
        self.W_V = nn.Linear(d_x, d_h, bias=False)
        self.W_O = nn.Linear(d_h, d_h, bias=False)
        for lin in (self.W_Q, self.W_K, self.W_V, self.W_O):
            nn.init.normal_(lin.weight, std=0.02)

        d_ff = max(1, int(round(d_h * cfg.refiner.ffn_mult)))
        self.phi = nn.Sequential(nn.Linear(d_h, d_ff), nn.ReLU(), nn.Linear(d_ff, d_h))

    def build_kv(self, x: Tensor, token_valid: Tensor) -> KVCache:

        x = masked_zero(self.ln_kv(x), token_valid)
        B, M, N, _ = x.shape
        H, d_k = self.H, self.d_k
        k = self.W_K(x).view(B, M, N, H, d_k)
        v = self.W_V(x).view(B, M, N, H, d_k)
        return KVCache(k=k, v=v, key_valid=token_valid)

    def _geo(self, N: int, device) -> Tensor | None:

        if self.mode == "global":
            return None
        return neighbourhood_mask(N, self.mode, self.band_radius, device=device)

    def _point_attention(
        self, Q: Tensor, k_e: Tensor, v_e: Tensor, kvalid: Tensor
    ) -> tuple[Tensor, Tensor]:

        B, E, N, _, _ = Q.shape
        s = (Q * k_e).sum(-1) * self.scale

        # One content key and a null key with score 0 give softmax([s, 0])[0] = sigmoid(s).
        content_mass = torch.sigmoid(s) * kvalid.unsqueeze(-1).to(s.dtype)
        ctx = (content_mass.unsqueeze(-1) * v_e).reshape(B, E, N, self.d_h)
        return ctx, 1.0 - content_mass

    def _dense_attention(
        self, Q: Tensor, k_e: Tensor, v_e: Tensor, allow: Tensor
    ) -> tuple[Tensor, Tensor]:

        B, E, N, _, _ = Q.shape
        Qp = Q.permute(0, 1, 3, 2, 4)
        Kp = k_e.permute(0, 1, 3, 2, 4)
        Vp = v_e.permute(0, 1, 3, 2, 4)
        scores = torch.einsum("behqd, behkd -> behqk", Qp, Kp) * self.scale
        w = null_augmented_softmax(scores, allow[:, :, None, :, :])
        out = torch.einsum("behqk, behkd -> behqd", w, Vp)
        ctx = out.permute(0, 1, 3, 2, 4).reshape(B, E, N, self.d_h)
        return ctx, (1.0 - w.sum(-1)).permute(0, 1, 3, 2)

    def forward(
        self,
        h_pred: Tensor,
        add_mod: Tensor,
        kv: KVCache,
        target_subset_valid: Tensor,
    ) -> tuple[Tensor, Tensor]:


        B, E, N, d_h = h_pred.shape
        H, d_k = self.H, self.d_k

        z = masked_zero(h_pred, target_subset_valid)
        pi = self.pi_z(length=N).view(1, 1, N, d_h)

        k_e = kv.k.index_select(1, add_mod)
        v_e = kv.v.index_select(1, add_mod)
        kvalid = kv.key_valid.index_select(1, add_mod)

        pointwise = self.mode == "point" and not self.force_dense
        geo = None if pointwise else self._geo(N, z.device)
        allow = None
        if not pointwise:
            if geo is None:
                geo = torch.ones(N, N, dtype=torch.bool, device=z.device)
            allow = cross_attn_allow(geo, kvalid)

        null_sum = z.new_zeros(B, E, N, H)
        for _ in range(self.T):
            zt = self.ln_q(z + pi)
            Q = self.W_Q(zt).view(B, E, N, H, d_k)
            if pointwise:
                ctx, null_mass = self._point_attention(Q, k_e, v_e, kvalid)
            else:
                ctx, null_mass = self._dense_attention(Q, k_e, v_e, allow)
            null_sum = null_sum + null_mass

            a = self.W_O(ctx)


            # Subtract the baseline so a == 0 leaves the incoming state unchanged.
            base = self.phi(self.ln_phi(z))
            z = z + a
            z = z + self.phi(self.ln_phi(z)) - base
            z = masked_zero(z, target_subset_valid)

        tv = target_subset_valid.unsqueeze(-1).to(null_sum.dtype)
        n_valid = target_subset_valid.sum(-1).clamp(min=1).to(null_sum.dtype)
        null_mean = (null_sum * tv).sum(dim=(2, 3)) / (float(self.T * self.H) * n_valid)

        gamma_e = 1.0 - null_mean
        return z, gamma_e
