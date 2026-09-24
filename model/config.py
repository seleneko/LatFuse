from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple


@dataclass
class TowerConfig:

    L_m: int = 1
    H: Optional[int] = None
    ffn_mult: float = 4.0
    attn_dropout: float = 0.0
    ffn_dropout: float = 0.0
    kind: str = "transformer"
    bilstm_dropout: float = 0.1


@dataclass
class ContextConfig:

    input_layernorm: bool = False
    proj_bias: bool = False
    encoder: str = "linear"
    encoder_dropout: float = 0.5
    encoder_gate: bool = True


@dataclass
class EmbedConfig:

    pi_z_kind: str = "sinusoidal"
    mu_kind: str = "learned"
    pos_gate: Optional[Tuple[float, ...]] = None
    learned_std: float = 0.02
    mu_no_decay: bool = True
    max_len: int = 512


@dataclass
class RefinerConfig:

    T: int = 2
    H: Optional[int] = None
    ffn_mult: float = 4.0
    neighbourhood: str = "point"
    band_radius: int = 2
    force_dense: bool = False
    kv_layernorm: bool = False


@dataclass
class ReadoutConfig:

    d_u: Optional[int] = None
    ffn_mult: float = 4.0
    pretask_norm: bool = False


@dataclass
class HeadConfig:

    task_mode: str = "global"
    d_out: int = 1


_SUB_CONFIG_CLASSES: dict[str, type] = {
    "tower": TowerConfig,
    "context": ContextConfig,
    "embed": EmbedConfig,
    "refiner": RefinerConfig,
    "readout": ReadoutConfig,
    "head": HeadConfig,
}


@dataclass
class FusionConfig:


    d_enc: List[int]

    M: int = 3
    d_x: int = 256
    d_h: int = 256
    H: int = 8

    tower: TowerConfig = field(default_factory=TowerConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    refiner: RefinerConfig = field(default_factory=RefinerConfig)
    readout: ReadoutConfig = field(default_factory=ReadoutConfig)
    head: HeadConfig = field(default_factory=HeadConfig)

    def __post_init__(self) -> None:
        self._normalize_inputs()
        self._resolve_defaults()
        self._validate()

    def _normalize_inputs(self) -> None:

        for name, cls in _SUB_CONFIG_CLASSES.items():
            val = getattr(self, name)
            if isinstance(val, dict):
                object.__setattr__(self, name, cls(**val))

        if not isinstance(self.d_enc, list):
            object.__setattr__(self, "d_enc", list(self.d_enc))
        gate = self.embed.pos_gate
        gate = (1.0,) * self.M if gate is None else tuple(float(g) for g in gate)
        object.__setattr__(self.embed, "pos_gate", gate)

    def _resolve_defaults(self) -> None:

        if self.readout.d_u is None:
            object.__setattr__(self.readout, "d_u", self.d_h)
        if self.tower.H is None:
            object.__setattr__(self.tower, "H", self.H)
        if self.refiner.H is None:
            object.__setattr__(self.refiner, "H", self.H)

        object.__setattr__(self, "K", 2**self.M - 1)
        object.__setattr__(self, "d_k", self.d_h // self.H)

    def _validate(self) -> None:
        def _bad(msg: str) -> None:
            raise ValueError(msg)

        if self.M < 2:
            _bad(f"M must be >= 2, got {self.M}")
        if len(self.d_enc) != self.M:
            _bad(f"len(d_enc)={len(self.d_enc)} must equal M={self.M}")
        if any(d <= 0 for d in self.d_enc):
            _bad(f"d_enc entries must be > 0, got {self.d_enc}")
        if self.d_x % 2:
            _bad(f"d_x={self.d_x} must be even (pi_x is fixed sinusoidal)")
        if self.embed.pi_z_kind == "sinusoidal" and self.d_h % 2:
            _bad(f"d_h={self.d_h} must be even for sinusoidal pi_z")
        if self.embed.mu_kind == "sinusoidal" and self.d_x % 2:
            _bad(f"d_x={self.d_x} must be even for sinusoidal mu")
        if self.d_h % self.H:
            _bad(f"H={self.H} must divide d_h={self.d_h}")
        if self.d_x % self.tower.H:
            _bad(f"tower.H={self.tower.H} must divide d_x={self.d_x}")
        if self.d_h % self.refiner.H:
            _bad(f"refiner.H={self.refiner.H} must divide d_h={self.d_h}")
        if self.refiner.T < 1:
            _bad(f"refiner.T must be >= 1, got {self.refiner.T}")
        if self.tower.L_m < 0:
            _bad(f"tower.L_m must be >= 0, got {self.tower.L_m}")
        if self.tower.kind not in ("transformer", "identity", "bilstm"):
            _bad(f"tower.kind must be one of transformer|identity|bilstm, got {self.tower.kind!r}")
        if self.refiner.neighbourhood not in ("point", "band", "global"):
            _bad(
                "refiner.neighbourhood must be one of point|band|global, "
                f"got {self.refiner.neighbourhood!r}"
            )
        if self.refiner.band_radius < 0:
            _bad(f"refiner.band_radius must be >= 0, got {self.refiner.band_radius}")
        if self.embed.pi_z_kind not in ("sinusoidal", "none"):
            _bad(f"embed.pi_z_kind must be one of sinusoidal|none, got {self.embed.pi_z_kind!r}")
        if self.embed.mu_kind not in ("learned", "sinusoidal", "none"):
            _bad(
                f"embed.mu_kind must be one of learned|sinusoidal|none, "
                f"got {self.embed.mu_kind!r}"
            )
        if self.context.encoder not in ("linear", "mmdynamics"):
            _bad(f"context.encoder must be one of linear|mmdynamics, got {self.context.encoder!r}")
        if not 0.0 <= self.context.encoder_dropout <= 1.0:
            _bad(f"context.encoder_dropout must be in [0, 1], got {self.context.encoder_dropout}")
        if len(self.embed.pos_gate) != self.M:
            _bad(f"len(embed.pos_gate)={len(self.embed.pos_gate)} must equal M={self.M}")
        if self.embed.max_len < 1:
            _bad(f"embed.max_len must be >= 1, got {self.embed.max_len}")
        if self.head.task_mode not in ("global", "positionwise"):
            _bad(f"head.task_mode must be one of global|positionwise, got {self.head.task_mode!r}")
        if self.head.d_out < 1:
            _bad(f"head.d_out must be >= 1, got {self.head.d_out}")
        for _name, _mult in (
            ("tower", self.tower.ffn_mult),
            ("refiner", self.refiner.ffn_mult),
            ("readout", self.readout.ffn_mult),
        ):
            if _mult <= 0:
                _bad(f"{_name}.ffn_mult must be > 0, got {_mult}")
        for _fname in ("attn_dropout", "ffn_dropout"):
            _p = getattr(self.tower, _fname)
            if not 0.0 <= _p <= 1.0:
                _bad(f"tower.{_fname} must be in [0, 1], got {_p}")


def default_mosi_config(d_enc: Sequence[int] = (768, 5, 20)) -> FusionConfig:
    return FusionConfig(d_enc=list(d_enc))
