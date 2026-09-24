from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class PerceiverConfig:
    num_latents: int = 8
    d_latent: int = 128
    heads: int = 4
    depth: int = 2
    dropout: float = 0.1
    ffn_mult: float = 4.0

    def __post_init__(self) -> None:
        for name in ("num_latents", "d_latent", "heads", "depth"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"Perceiver {name} must be a positive integer, got {value!r}")
        if self.d_latent < 2:
            raise ValueError("Perceiver d_latent must be >= 2; width-one LayerNorm erases the inputs")
        if self.d_latent % self.heads:
            raise ValueError("Perceiver heads must divide d_latent")
        if not 0.0 <= self.dropout <= 1.0:
            raise ValueError("Perceiver dropout must be in [0, 1]")
        if not math.isfinite(self.ffn_mult) or self.ffn_mult <= 0 or int(self.d_latent * self.ffn_mult) < 1:
            raise ValueError("Perceiver ffn_mult must be finite and produce a positive FFN width")


_CLI_FIELDS = {"latents": "num_latents", "dim": "d_latent", "heads": "heads",
               "depth": "depth", "dropout": "dropout", "ffn_mult": "ffn_mult"}
PERCEIVER_ARG_DEFAULTS = {
    f"perceiver_{arg}": asdict(PerceiverConfig())[field] for arg, field in _CLI_FIELDS.items()
}


def add_perceiver_args(parser) -> None:
    group = parser.add_argument_group("Perceiver front encoder (--encoder perceiver)")
    helps = {
        "latents": "latent tokens per modality, retained through fusion",
        "dim": "internal feature-token and latent width",
        "heads": "Perceiver attention heads (must divide --perceiver-dim)",
        "depth": "latent self-attention blocks after input cross-attention",
        "dropout": "Perceiver attention and FFN dropout",
        "ffn_mult": "Perceiver FFN width multiplier",
    }
    for arg in _CLI_FIELDS:
        group.add_argument(f"--perceiver-{arg.replace('_', '-')}",
                           type=float if arg in ("dropout", "ffn_mult") else int,
                           default=PERCEIVER_ARG_DEFAULTS[f"perceiver_{arg}"], help=helps[arg])


def perceiver_config_from_args(args) -> PerceiverConfig:
    return PerceiverConfig(**{field: getattr(args, f"perceiver_{arg}")
                              for arg, field in _CLI_FIELDS.items()})
