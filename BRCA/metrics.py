from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

HIGHER_IS_BETTER = {
    "ACC": True,
    "F1_weighted": True,
    "F1_macro": True,
}


def _to_int(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x).reshape(-1).astype(np.int64)


def eval_brca_classification(preds, truth) -> dict[str, float]:

    preds = _to_int(preds)
    truth = _to_int(truth)
    if preds.shape != truth.shape:
        raise ValueError(f"preds {preds.shape} != truth {truth.shape}")

    return {
        "ACC": float(accuracy_score(truth, preds)),
        "F1_weighted": float(f1_score(truth, preds, average="weighted", zero_division=0)),
        "F1_macro": float(f1_score(truth, preds, average="macro", zero_division=0)),
    }


def format_metrics(m: dict[str, float]) -> str:
    return (
        f"ACC={100 * m['ACC']:.2f} "
        f"F1w={100 * m['F1_weighted']:.2f} "
        f"F1m={100 * m['F1_macro']:.2f}"
    )
