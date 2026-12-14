from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 20260606
INTERVAL_METRICS = ("AUC", "MCC", "ACC", "Sensitivity", "Specificity", "PPV", "NPV", "F1")


def metrics_at_threshold(y_true, y_score, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_score, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not np.isfinite(p).all():
        raise ValueError("Labels and scores must be finite 1D arrays of equal length.")
    if not np.isin(y, [0, 1]).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected binary labels and scores in [0, 1].")
    pred = p >= threshold
    tn = int(np.sum(~pred & (y == 0)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tp = int(np.sum(pred & (y == 1)))
    div = lambda a, b: a / b if b else float("nan")
    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {
        "AUC": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "MCC": float((tp * tn - fp * fn) / denom) if denom else 0.0,
        "ACC": div(tp + tn, len(y)),
        "Sensitivity": div(tp, tp + fn),
        "Specificity": div(tn, tn + fp),
        "PPV": div(tp, tp + fp),
        "NPV": div(tn, tn + fn),
        "F1": div(2 * tp, 2 * tp + fp + fn),
        "Brier": float(np.mean((p - y) ** 2)),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


def oof_cutoff(labels, probabilities) -> tuple[float, float]:
    fpr, tpr, thresholds = roc_curve(labels, probabilities, drop_intermediate=False)
    finite = np.flatnonzero(np.isfinite(thresholds))
    j = tpr - fpr
    ties = finite[np.isclose(j[finite], j[finite].max(), rtol=0.0, atol=1e-12)]
    best = ties[thresholds[ties].argmax()]
    return float(thresholds[best]), float(j[best])


def cluster_bootstrap(records: pd.DataFrame, rng: np.random.Generator, n_boot: int = BOOTSTRAP_N) -> list[np.ndarray]:
    by_outcome: list[list[np.ndarray]] = [[], []]
    labels = records["label"].to_numpy()
    for ix in records.groupby("patient_group", sort=True).indices.values():
        if len(np.unique(labels[ix])) != 1:
            raise ValueError("Inconsistent outcome within patient_group.")
        by_outcome[int(labels[ix[0]])].append(ix)
    return [
        np.concatenate([grp[i] for grp in by_outcome for i in rng.integers(len(grp), size=len(grp))])
        for _ in range(n_boot)
    ]


def evaluate(pred: pd.DataFrame, threshold: float, draws: list[np.ndarray]) -> dict:
    y = pred["label"].to_numpy()
    p = pred["score"].to_numpy()
    point = metrics_at_threshold(y, p, threshold)
    boot = pd.DataFrame([metrics_at_threshold(y[ix], p[ix], threshold) for ix in draws])
    row = {"N_records": len(pred), "N_patients": pred["patient_group"].nunique(), "Threshold": threshold, **point}
    for metric in INTERVAL_METRICS:
        lo, hi = boot[metric].dropna().quantile([0.025, 0.975])
        row[f"{metric}_L95"] = float(lo)
        row[f"{metric}_U95"] = float(hi)
    return row
