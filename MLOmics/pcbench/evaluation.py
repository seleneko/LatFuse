from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .metrics import (
    aggregate_repeats,
    pooled_oof_metrics,
    supervised_metrics,
)

ENVELOPE_VERSION = "1.0"


def score_folds(
    per_fold: Sequence[Dict[str, Any]],
    oof_true: Sequence[np.ndarray],
    oof_pred: Sequence[np.ndarray],
) -> Dict[str, Any]:
    yt = np.concatenate(list(oof_true))
    yp = np.concatenate(list(oof_pred))

    return {
        "aggregate": aggregate_repeats(list(per_fold)),
        "pooled": pooled_oof_metrics(yt, yp),
        "per_fold": list(per_fold),
    }


def fold_metrics(y_true, y_pred, repeat: int, fold: int) -> Dict[str, Any]:
    m = supervised_metrics(y_true, y_pred)
    m.update(repeat=int(repeat), fold=int(fold))
    return m


def build_result(
    baseline: str,
    scored: Dict[str, Any],
    protocol: Dict[str, Any],
    baseline_kind: str = "predictor",
    fitted_on: str = "train",
    latent_dim: Optional[int] = None,
    runtime_seconds: Optional[float] = None,
    dataset: str = "Pan-cancer",
    **extra: Any,
) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        **extra,
        "envelope_version": ENVELOPE_VERSION,
        "baseline": baseline,
        "dataset": dataset,
        "baseline_kind": baseline_kind,
        "fitted_on": fitted_on,
        "transductive": fitted_on == "all",
        "latent_dim": latent_dim,
        "protocol": protocol,
        "runtime_seconds": (
            round(float(runtime_seconds), 1) if runtime_seconds is not None else None
        ),
    }
    res.update(scored)
    return res


def slug(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name)


def _atomic_write(path: str, write_body) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w") as fh:
            write_body(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def write_result(result: Dict[str, Any], output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    name = slug(result["baseline"])

    json_path = os.path.join(output_dir, f"{name}.json")
    _atomic_write(
        json_path,
        lambda fh: json.dump(result, fh, indent=2, default=float, allow_nan=False),
    )

    perfold_path = os.path.join(output_dir, f"perfold_{name}.csv")
    if result.get("per_fold"):
        _atomic_write(perfold_path,
                      lambda fh: pd.DataFrame(result["per_fold"]).to_csv(fh, index=False))
    elif os.path.exists(perfold_path):
        os.remove(perfold_path)

    return json_path


def write_oof_rows(rows: Sequence[Dict[str, Any]], output_dir: str,
                   baseline: str) -> str:

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"oof_{slug(baseline)}.csv")
    _atomic_write(path, lambda fh: pd.DataFrame(list(rows)).to_csv(fh, index=False))
    return path
