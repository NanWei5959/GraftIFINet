from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

RANDOM_STATE = 0


@dataclass
class Config:
    feature_csv: Path
    label_file: Path
    combat_file: Path
    output_root: Path
    pvalue_threshold: float = 0.05
    spearman_threshold: float = 0.90
    spearman_topn: int = 30
    mrmr_n_features: int = 10
    lasso_cv: int = 10
    random_state: int = RANDOM_STATE


def two_group_test(x0: np.ndarray, x1: np.ndarray) -> Tuple[float, str]:
    x0 = np.asarray(x0, dtype=float)
    x1 = np.asarray(x1, dtype=float)
    x0, x1 = x0[np.isfinite(x0)], x1[np.isfinite(x1)]
    if len(x0) < 2 or len(x1) < 2:
        return 1.0, "insufficient"
    normal0 = normal1 = False
    if len(x0) >= 3 and len(x1) >= 3:
        try:
            normal0 = stats.shapiro(x0).pvalue > 0.05
            normal1 = stats.shapiro(x1).pvalue > 0.05
        except Exception:
            pass
    try:
        if normal0 and normal1:
            p, method = stats.ttest_ind(x0, x1, equal_var=False, nan_policy="omit").pvalue, "welch_t"
        else:
            p, method = stats.mannwhitneyu(x0, x1, alternative="two-sided").pvalue, "mannwhitney_u"
    except Exception:
        p, method = 1.0, "failed"
    return (float(p) if np.isfinite(p) else 1.0), method


def univariate_filter(
    df: pd.DataFrame, cols: Sequence[str], label_col: str, train_mask: pd.Series, p_threshold: float
) -> Tuple[List[str], pd.DataFrame]:
    train = df.loc[train_mask]
    y = train[label_col].astype(int)
    rows = []
    for col in cols:
        p, method = two_group_test(train.loc[y == 0, col].to_numpy(), train.loc[y == 1, col].to_numpy())
        rows.append({"feature_name": col, "pvalue": p, "test": method})
    stats_df = pd.DataFrame(rows).sort_values(["pvalue", "feature_name"])
    return stats_df.loc[stats_df["pvalue"] < p_threshold, "feature_name"].tolist(), stats_df


def spearman_filter(
    train_df: pd.DataFrame, features: Sequence[str], pvalues: pd.Series, threshold: float, topn: int
) -> Tuple[List[str], pd.DataFrame]:
    ordered = sorted(features, key=lambda f: (float(pvalues.get(f, 1.0)), f))
    corr = train_df[list(ordered)].corr(method="spearman").abs().fillna(0.0)
    kept, removed, rows = [], set(), []
    for f in ordered:
        if f in removed:
            continue
        kept.append(f)
        for other in corr.index[(corr.loc[f] > threshold) & (corr.index != f)]:
            if other not in kept and other not in removed:
                removed.add(other)
                rows.append({"removed_feature": other, "kept_feature": f, "abs_spearman": float(corr.loc[f, other])})
        if len(kept) >= topn:
            break
    return kept, pd.DataFrame(rows)


def mrmr_mid_selection(X: pd.DataFrame, y: pd.Series, n_features: int, random_state: int) -> Tuple[List[str], pd.DataFrame]:
    if X.shape[1] <= n_features:
        return list(X.columns), pd.DataFrame()
    rel = pd.Series(mutual_info_classif(X, y.astype(int), random_state=random_state), index=X.columns).fillna(0.0)
    red = X.corr(method="spearman").abs().fillna(0.0)
    candidates = list(X.columns)
    selected, rows = [], []
    while candidates and len(selected) < n_features:
        best = max(
            candidates,
            key=lambda f: float(rel.loc[f]) - (float(red.loc[f, selected].mean()) if selected else 0.0),
        )
        r_val = float(rel.loc[best])
        d_val = float(red.loc[best, selected].mean()) if selected else 0.0
        selected.append(best)
        candidates.remove(best)
        rows.append({"rank": len(selected), "feature_name": best, "score": r_val - d_val,
                     "mutual_information": r_val, "mean_abs_spearman_to_selected": d_val})
    return selected, pd.DataFrame(rows)


def build_fixed_models(random_state: int = RANDOM_STATE) -> Dict[str, object]:
    models: Dict[str, object] = {
        "LR": LogisticRegression(C=0.1, penalty="l2", solver="liblinear", class_weight="balanced", max_iter=1000, random_state=random_state),
        "SVM": SVC(C=0.5, kernel="linear", class_weight="balanced", probability=True, max_iter=5000, random_state=random_state),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=1, max_features="sqrt", min_samples_leaf=2, min_samples_split=4, class_weight="balanced", random_state=random_state),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=200, max_depth=3, max_features="sqrt", min_samples_leaf=8, min_samples_split=4, class_weight="balanced", random_state=random_state),
        "NaiveBayes": GaussianNB(var_smoothing=1e-9),
        "AdaBoost": AdaBoostClassifier(n_estimators=50, learning_rate=0.1, random_state=random_state),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=50, learning_rate=0.1, max_depth=2, min_samples_split=6, min_samples_leaf=5, subsample=1.0, random_state=random_state),
    }
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    models["XGBoost"] = XGBClassifier(
        n_estimators=10, max_depth=1, learning_rate=0.1, min_child_weight=2, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=5, objective="binary:logistic",
        eval_metric="logloss", random_state=random_state,
    )
    models["LightGBM"] = LGBMClassifier(
        n_estimators=10, learning_rate=0.05, max_depth=3, num_leaves=5, min_child_samples=3,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=5, class_weight="balanced",
        random_state=random_state, verbose=-1,
    )
    return models
