from __future__ import annotations

from collections.abc import Mapping

STITCH_FIELDS = frozenset({
    "STAGE", "BLOCK_INDEX", "D_X", "D_H", "D_U", "HEADS",
    "REFINER_STEPS", "FFN_MULT", "MAX_LEN",
})
AUX_FIELDS = frozenset({"LAMBDA_SUBSET", "LAMBDA_GATE", "LAMBDA_DECORR", "TARGET_PRIOR"})


def _section(cfg: Mapping, name: str, allowed: frozenset[str]) -> Mapping:
    value = cfg.get(name, {})
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    unknown = set(value) - allowed
    if unknown:
        keys = ", ".join(sorted(str(key) for key in unknown))
        raise ValueError(f"Unsupported {name} field(s): {keys}. Allowed: {', '.join(sorted(allowed))}")
    return value


def validate_config(cfg: dict, *, require_target_prior: bool = True) -> None:

    if not isinstance(cfg, Mapping):
        raise ValueError("The YAML configuration must be a mapping")
    stitch = _section(cfg, "STITCH", STITCH_FIELDS)
    missing = {"D_X", "D_H"} - set(stitch)
    if missing:
        raise ValueError(f"STITCH must explicitly define {', '.join(sorted(missing))}; D_X is context width and D_H is subset-state width")
    aux = _section(cfg, "LOSS_AUX", AUX_FIELDS)
    for name in ("LAMBDA_SUBSET", "LAMBDA_GATE", "LAMBDA_DECORR"):
        if float(aux.get(name, 0.0)) < 0:
            raise ValueError(f"LOSS_AUX.{name} must be nonnegative")
    if require_target_prior and float(aux.get("LAMBDA_GATE", 0.0)) > 0 and not aux.get("TARGET_PRIOR"):
        raise ValueError("LOSS_AUX.TARGET_PRIOR is required when LAMBDA_GATE > 0")
    model = cfg.get("MODEL", {})
    if "BACKBONE" in model and model["BACKBONE"] not in {"B0", "B1", "B2", "B3", "B4", "B5"}:
        raise ValueError("MODEL.BACKBONE must be a MiT variant B0..B5")


def stitch_kwargs(cfg: dict) -> dict:
    validate_config(cfg)
    s = cfg["STITCH"]
    return {
        "stage": int(s.get("STAGE", 4)),
        "block_index": int(s.get("BLOCK_INDEX", -1)),
        "d_x": int(s["D_X"]),
        "d_h": int(s["D_H"]),
        "d_u": int(s["D_U"]) if s.get("D_U") is not None else None,
        "heads": int(s.get("HEADS", 8)),
        "refiner_steps": int(s.get("REFINER_STEPS", 2)),
        "ffn_mult": float(s.get("FFN_MULT", 4.0)),
        "max_len": int(s.get("MAX_LEN", 4096)),
    }
