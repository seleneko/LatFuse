from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

HIGHER_IS_BETTER = {
    "MAE": False,
    "Corr": True,
    "Acc_7": True,
    "Acc_5": True,
    "Has0_Acc_2": True,
    "Has0_F1": True,
    "Non0_Acc_2": True,
    "Non0_F1": True,
}


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)


def multiclass_acc(preds: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sum(np.round(preds) == np.round(truth)) / float(len(truth)))


def eval_mosi_regression(preds, truth) -> dict[str, float]:
    preds = _to_numpy(preds)
    truth = _to_numpy(truth)

    mae = float(np.mean(np.abs(preds - truth)))

    if np.std(preds) < 1e-8 or np.std(truth) < 1e-8:
        corr = 0.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            corr = float(np.corrcoef(preds, truth)[0, 1])

    acc_7 = multiclass_acc(np.clip(preds, -3.0, 3.0), np.clip(truth, -3.0, 3.0))
    acc_5 = multiclass_acc(np.clip(preds, -2.0, 2.0), np.clip(truth, -2.0, 2.0))

    has0_truth = truth >= 0
    has0_preds = preds >= 0
    has0_acc_2 = float(accuracy_score(has0_truth, has0_preds))
    has0_f1 = float(f1_score(has0_truth, has0_preds, average="weighted", zero_division=0))

    non_zeros = np.nonzero(truth != 0)[0]
    if non_zeros.size == 0:
        non0_acc_2 = float("nan")
        non0_f1 = float("nan")
    else:
        non0_truth = truth[non_zeros] > 0
        non0_preds = preds[non_zeros] > 0
        non0_acc_2 = float(accuracy_score(non0_truth, non0_preds))
        non0_f1 = float(f1_score(non0_truth, non0_preds, average="weighted", zero_division=0))

    return {
        "MAE": mae,
        "Corr": corr,
        "Acc_7": acc_7,
        "Acc_5": acc_5,
        "Has0_Acc_2": has0_acc_2,
        "Has0_F1": has0_f1,
        "Non0_Acc_2": non0_acc_2,
        "Non0_F1": non0_f1,
    }


def format_metrics(m: dict[str, float]) -> str:
    return (
        f"MAE={m['MAE']:.4f} Corr={m['Corr']:.4f} "
        f"Acc7={100 * m['Acc_7']:.2f} Acc5={100 * m['Acc_5']:.2f} "
        f"Acc2(has0/non0)={100 * m['Has0_Acc_2']:.2f}/{100 * m['Non0_Acc_2']:.2f} "
        f"F1(has0/non0)={100 * m['Has0_F1']:.2f}/{100 * m['Non0_F1']:.2f}"
    )
