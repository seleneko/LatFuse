from __future__ import annotations

from typing import Any, Dict, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
)

ArrayLike = Union[Sequence[Any], np.ndarray]


def supervised_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = np.unique(y_true)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", labels=labels,
                              zero_division=0))
    out: Dict[str, Any] = {
        "acc": acc,
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted",
                                      labels=labels, zero_division=0)),
        "macro_f1": macro_f1,
        "weighted_precision": float(
            precision_score(y_true, y_pred, average="weighted", labels=labels,
                            zero_division=0)
        ),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", labels=labels,
                            zero_division=0)
        ),
        "weighted_recall": float(
            recall_score(y_true, y_pred, average="weighted", labels=labels,
                         zero_division=0)
        ),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro",
                                           labels=labels, zero_division=0)),


        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "n_classes": int(len(labels)),
        "n_samples": int(len(y_true)),
    }
    return out


def aggregate_repeats(fold_metrics: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not fold_metrics:
        return {}
    df = pd.DataFrame(list(fold_metrics))
    if "repeat" not in df.columns:
        raise KeyError("fold_metrics entries must carry a 'repeat' key")
    keys = [
        c
        for c in df.columns
        if c not in {"repeat", "fold"}
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    per_repeat = df.groupby("repeat")[keys].mean()
    out: Dict[str, Any] = {
        "n_repeats": int(per_repeat.shape[0]),
        "n_folds_total": int(df.shape[0]),
    }
    for k in keys:
        out[f"{k}_mean"] = float(per_repeat[k].mean())
        out[f"{k}_sd"] = float(per_repeat[k].std(ddof=1)) if per_repeat.shape[0] > 1 else 0.0
    return out


def pooled_oof_metrics(
    y_true: ArrayLike, y_pred_oof: ArrayLike
) -> Dict[str, Any]:
    return supervised_metrics(y_true, y_pred_oof)
