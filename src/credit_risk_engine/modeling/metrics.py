from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve


def ks_statistic(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 20):
    order = np.argsort(p, kind="stable")
    chunks = np.array_split(order, n_bins)
    return [(float(p[c].mean()), float(y[c].mean()), len(c)) for c in chunks if len(c)]


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 20) -> float:
    bins = calibration_bins(y, p, n_bins)
    n = sum(b[2] for b in bins)
    return float(sum(cnt / n * abs(pred - obs) for pred, obs, cnt in bins))


def summarize(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    auc = float(roc_auc_score(y, p))
    return {
        "auc": auc,
        "gini": 2 * auc - 1,
        "ks": ks_statistic(y, p),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ece": ece(y, p),
        "mean_predicted": float(p.mean()),
        "observed_rate": float(np.mean(y)),
        "n": int(len(y)),
    }
