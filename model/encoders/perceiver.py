from __future__ import annotations

from dataclasses import asdict
from typing import Sequence

from torch import Tensor, nn

from .config import PerceiverConfig
from ..utils.layers import IndexEmbedding, no_decay_param_ids


class _AttentionBlock(nn.Module):

    def __init__(self, config: PerceiverConfig):
        super().__init__()
        dim = config.d_latent
        self.query_norm = nn.LayerNorm(dim)
        self.key_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, config.heads, dropout=config.dropout,
                                               batch_first=True)
        self.residual_dropout = nn.Dropout(config.dropout)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * config.ffn_mult)), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(int(dim * config.ffn_mult), dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, queries: Tensor, inputs: Tensor) -> Tensor:
        keys = self.key_norm(inputs)
        update, _ = self.attention(self.query_norm(queries), keys, keys, need_weights=False)
        queries = queries + self.residual_dropout(update)
        return queries + self.ffn(self.ffn_norm(queries))


class _ModalityPerceiver(nn.Module):
    def __init__(self, n_features: int, output_dim: int, config: PerceiverConfig):
        super().__init__()
        self.value_embedding = nn.Linear(1, config.d_latent)
        self.feature_embedding = IndexEmbedding(n_features, config.d_latent, "learned",
                                                 no_decay=True)
        self.cross_attention = _AttentionBlock(config)
        self.latent_blocks = nn.ModuleList(_AttentionBlock(config) for _ in range(config.depth))
        self.output = nn.Sequential(nn.LayerNorm(config.d_latent),
                                    nn.Linear(config.d_latent, output_dim))

    def forward(self, x: Tensor, queries: Tensor) -> Tensor:
        inputs = self.value_embedding(x.unsqueeze(-1)) + self.feature_embedding().unsqueeze(0)
        latents = self.cross_attention(queries, inputs)
        for block in self.latent_blocks:
            latents = block(latents, latents)
        return self.output(latents)


class OmicsPerceiverEncoder(nn.Module):

    def __init__(self, in_dims: Sequence[int], *, output_dim: int,
                 config: PerceiverConfig | None = None):
        super().__init__()
        self.config = config if config is not None else PerceiverConfig()
        self.in_dims = list(in_dims)
        if not self.in_dims or any(isinstance(d, bool) or not isinstance(d, int) or d < 1
                                   for d in self.in_dims):
            raise ValueError("in_dims must contain positive integer feature widths")
        if isinstance(output_dim, bool) or not isinstance(output_dim, int) or output_dim < 1:
            raise ValueError("output_dim must be a positive integer")
        self.output_dim = output_dim
        self.latent_queries = IndexEmbedding(self.n_tokens, self.config.d_latent, "learned",
                                              no_decay=True)
        self.modalities = nn.ModuleList(
            _ModalityPerceiver(width, output_dim, self.config) for width in self.in_dims
        )

    @property
    def n_tokens(self) -> int:
        return self.config.num_latents

    @property
    def out_dim(self) -> list[int]:
        return [self.output_dim] * len(self.in_dims)

    def forward(self, xs: Sequence[Tensor]) -> list[Tensor]:
        if len(xs) != len(self.in_dims):
            raise ValueError(f"expected {len(self.in_dims)} omics tensors, got {len(xs)}")
        for m, (x, width) in enumerate(zip(xs, self.in_dims)):
            if x.ndim != 2 or x.shape[1] != width:
                raise ValueError(f"omics {m}: expected (B, {width}), got {tuple(x.shape)}")
            if x.shape[0] != xs[0].shape[0]:
                raise ValueError("omics tensors must share the batch size")
        # Shared queries give each latent position the same starting point across modalities.
        queries = self.latent_queries().unsqueeze(0).expand(xs[0].shape[0], -1, -1)
        return [encoder(x, queries) for encoder, x in zip(self.modalities, xs)]

    def no_weight_decay_ids(self) -> set[int]:
        return no_decay_param_ids(self)

    def describe(self) -> dict:
        return {"kind": "perceiver", "perceiver": asdict(self.config),
                "input_dims": self.in_dims, "output_dims": self.out_dim,
                "n_tokens": self.n_tokens, "shared_latent_queries": True,
                "feature_identity": "learned", "gate": False,
                "n_params": sum(p.numel() for p in self.parameters())}
