from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import warnings

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_v] = "1"
warnings.filterwarnings("ignore")

RAD_ROOT = Path(__file__).resolve().parent
REPO_ROOT = RAD_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(RAD_ROOT / "code"))

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Lasso, LassoCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, ParameterGrid

import feature_selection as fs
from fungal_mil.cohorts import validate_split
from fungal_mil.metrics import BOOTSTRAP_N, BOOTSTRAP_SEED, cluster_bootstrap, evaluate, oof_cutoff
from standard_combat import StandardComBat

MODEL_SEED = 0
SUPPORT, OOF, QUERY = "Training/Support", "Support_5Fold_OOF", "Test/Query"

COMPACT_GRIDS = {
    "LR": {"C": [0.01, 0.1, 1.0]},
    "SVM": [{"C": [0.1, 0.5], "kernel": ["linear"]}, {"C": [0.5, 2.0], "kernel": ["rbf"], "gamma": ["scale"]}],
    "RandomForest": {"max_depth": [1, 2, 3]},
    "ExtraTrees": {"min_samples_leaf": [3, 5, 8]},
    "XGBoost": {"n_estimators": [10, 30, 60]},
    "LightGBM": {"n_estimators": [10, 30, 60]},
    "NaiveBayes": {"var_smoothing": [1e-9, 1e-4, 0.1]},
    "AdaBoost": {"n_estimators": [25, 50, 100]},
    "GradientBoosting": {"n_estimators": [25, 50, 100]},
}


def read_scanners(path: Path) -> pd.DataFrame:
    cols = dict(usecols=lambda c: c in {"case_id", "ID", "manufacturer"}, dtype=str)
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", **cols)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="cp1252", **cols)
    df = df.rename(columns={"ID": "case_id"}).set_index("case_id")
    df.index = df.index.str.removesuffix(".nii.gz")
    return df


def icc_absolute_agreement(first: pd.DataFrame, second: pd.DataFrame) -> pd.Series:
    x, y = first.to_numpy(dtype=float), second.to_numpy(dtype=float)
    n = len(x)
    for _ in range(2):
        scale = np.maximum(np.max(np.abs(x), axis=0), np.max(np.abs(y), axis=0))
        scale[scale == 0] = 1.0
        x, y = x / scale, y / scale
        if _ == 0:
            grand = (x.mean(axis=0) + y.mean(axis=0)) / 2.0
            x, y = x - grand, y - grand
    xbar, ybar = x.mean(axis=0), y.mean(axis=0)
    row = (x + y) / 2.0
    ms_rows = 2.0 * np.sum((row - row.mean(axis=0)) ** 2, axis=0) / (n - 1)
    ms_readers = n * (xbar - ybar) ** 2 / 2.0
    ms_error = np.sum((x - row - xbar) ** 2 + (y - row - ybar) ** 2, axis=0) / (n - 1)
    denom = ms_rows + ms_error + 2.0 * (ms_readers - ms_error) / n
    valid = (np.ptp(x, axis=0) > 0) & (np.ptp(y, axis=0) > 0) & (denom > 0)
    out = np.divide(ms_rows - ms_error, denom, out=np.full(x.shape[1], np.nan), where=valid)
    return pd.Series(out, index=first.columns, name="ICC")


def fit_preprocessing(ids, metadata: pd.DataFrame, readers: list[pd.DataFrame], cfg: fs.Config):
    records = metadata.loc[ids]
    raw = readers[0].loc[ids]
    icc = icc_absolute_agreement(raw, readers[1].loc[ids])
    reliable = icc.index[icc.ge(0.75)]
    x = raw.loc[:, reliable]
    mean, sd = x.mean(), x.std(ddof=1)
    z = (x - mean) / sd
    resid = z - z.groupby(records["manufacturer"]).transform("mean")
    usable = z.columns[(resid ** 2).sum().gt(0) & sd.gt(0)]
    z = z.loc[:, usable]
    combat = StandardComBat().fit(z, records["manufacturer"], ids)
    train_z = combat.transform(z, records["manufacturer"])
    y = records["label"]
    screened, tests = fs.univariate_filter(train_z.assign(label=y), list(usable), "label", pd.Series(True, index=ids), cfg.pvalue_threshold)
    if not screened:
        screened = tests.sort_values("pvalue").head(20)["feature_name"].tolist()
    pruned, _ = fs.spearman_filter(train_z, screened, tests.set_index("feature_name")["pvalue"], cfg.spearman_threshold, cfg.spearman_topn)
    mrmr, _ = fs.mrmr_mid_selection(train_z[pruned], y, min(cfg.mrmr_n_features, len(pruned)), MODEL_SEED)
    lasso_splits = list(GroupKFold(n_splits=cfg.lasso_cv).split(train_z, y, groups=records["patient_group"]))
    lasso = LassoCV(alphas=np.logspace(-4, 1, 120), cv=lasso_splits, max_iter=200000, random_state=MODEL_SEED).fit(train_z[mrmr], y.astype(float))
    coefs = pd.Series(lasso.coef_, index=mrmr, name="coefficient").sort_values()
    selected = coefs.index[coefs.abs().gt(1e-6)].tolist()
    alpha = float(lasso.alpha_)
    fallback = False
    if not selected:
        fallback = True
        for idx in np.argsort(lasso.mse_path_.mean(axis=1)):
            a_cand = float(lasso.alphas_[idx])
            cand = Lasso(alpha=a_cand, max_iter=200000, random_state=MODEL_SEED).fit(train_z[mrmr], y.astype(float))
            c = pd.Series(cand.coef_, index=mrmr, name="coefficient").sort_values()
            s = c.index[c.abs().gt(1e-6)].tolist()
            if s:
                coefs, selected, alpha = c, s, a_cand
                break
        if not selected:
            selected = list(mrmr)
    audit = dict(icc_retained=len(reliable), combat_columns=len(usable), univariate=len(screened),
                 spearman=len(pruned), mrmr=len(mrmr), lasso_alpha=alpha, lasso_nonzero_fallback=fallback, selected=selected)
    bundle = dict(mean=mean[usable], sd=sd[usable], features=list(usable), combat=combat,
                  selected=selected, coefficients=coefs, lasso=lasso)
    return train_z[selected], bundle, audit


def transform(ids, metadata: pd.DataFrame, reader: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    z = (reader.loc[ids, bundle["features"]] - bundle["mean"]) / bundle["sd"]
    return bundle["combat"].transform(z, metadata.loc[ids, "manufacturer"])[bundle["selected"]]


def probability(est, x: pd.DataFrame) -> np.ndarray:
    return est.predict_proba(x)[:, list(est.classes_).index(1)]


def candidate_overrides(grid, base):
    params = base.get_params()
    seen = set()
    for ch in [{}, *ParameterGrid(grid)]:
        ch = {k: v for k, v in ch.items() if v != params[k]}
        key = json.dumps(ch, sort_keys=True)
        if key not in seen:
            seen.add(key)
            yield ch


def export_lasso_source(out_dir: Path, bundle: dict, support: pd.DataFrame, reader: pd.DataFrame, metadata: pd.DataFrame) -> None:
    fit = bundle["lasso"]
    src_dir = out_dir / "lasso_source_data"
    src_dir.mkdir(parents=True, exist_ok=True)
    z = (reader.loc[support.index, bundle["features"]] - bundle["mean"]) / bundle["sd"]
    x = bundle["combat"].transform(z, metadata.loc[support.index, "manufacturer"])[list(fit.feature_names_in_)]
    y = support["label"].astype(float)
    path_rows = []
    for a in fit.alphas_:
        m = Lasso(alpha=float(a), max_iter=200000, random_state=MODEL_SEED).fit(x, y)
        for feat, coef in zip(x.columns, m.coef_):
            path_rows.append({"lambda": float(a), "log10_lambda": float(np.log10(a)), "feature_name": feat, "coefficient": float(coef)})
    pd.DataFrame(path_rows).to_csv(src_dir / "lasso_coefficient_paths.csv", index=False)
    mse = fit.mse_path_
    cv_df = pd.DataFrame({
        "lambda": fit.alphas_,
        "log10_lambda": np.log10(fit.alphas_),
        "mean_mse": mse.mean(axis=1),
        "sd_mse": mse.std(axis=1, ddof=1),
        "se_mse": mse.std(axis=1, ddof=1) / np.sqrt(mse.shape[1]),
        "selected_lambda": np.isclose(fit.alphas_, fit.alpha_, rtol=0, atol=1e-12),
    })
    cv_df.to_csv(src_dir / "lasso_cv_summary.csv", index=False)
    w_df = pd.DataFrame({
        "feature_name": list(fit.feature_names_in_),
        "coefficient": fit.coef_,
        "absolute_coefficient": np.abs(fit.coef_),
        "selected": np.abs(fit.coef_) > 1e-6,
    })
    w_df.to_csv(src_dir / "selected_feature_coefficients.csv", index=False)
    chosen = cv_df.loc[cv_df["selected_lambda"]].iloc[0]
    (src_dir / "metadata.json").write_text(json.dumps({
        "n_training_records": int(len(support)),
        "n_selected": int(w_df["selected"].sum()),
        "lambda_selected": float(fit.alpha_),
        "cv_mean_mse_selected": float(chosen["mean_mse"]),
        "cv_se_mse_selected": float(chosen["se_mse"]),
        "cv": {"folds": int(mse.shape[1])},
        "test_records_used": False,
    }, indent=2) + "\n", encoding="utf-8")


def run(split_csv: Path, folds_csv: Path, inputs_dir: Path, out_dir: Path) -> None:
    split = pd.read_csv(split_csv, dtype={"case_id": str}).set_index("case_id").sort_index()
    folds = pd.read_csv(folds_csv, dtype={"case_id": str}).set_index("case_id")
    validate_split(split, folds)
    meta = split.join(read_scanners(inputs_dir / "scanner_metadata.csv"), validate="one_to_one")
    support = meta.loc[meta["set"].eq("support")]
    query = meta.loc[meta["set"].eq("query")]
    readers = [pd.read_csv(inputs_dir / f"reader{i}_all_features.csv", dtype={"ID": str}).set_index("ID") for i in (1, 2)]
    for df in readers:
        df.index = df.index.str.removesuffix(".nii.gz")
    settings = json.loads((RAD_ROOT / "inputs/fixed_configuration.json").read_text(encoding="utf-8"))
    cfg = fs.Config(feature_csv=inputs_dir / "reader1_all_features.csv", label_file=split_csv,
                    combat_file=inputs_dir / "scanner_metadata.csv", output_root=out_dir,
                    random_state=MODEL_SEED, **settings["feature_selection"])

    cv, audits = [], []
    for fold in range(1, 6):
        fit_ids = folds.index[folds["fold"].ne(fold)]
        val_ids = folds.index[folds["fold"].eq(fold)]
        x_tr, bundle, audit = fit_preprocessing(fit_ids, support, readers, cfg)
        x_va = transform(val_ids, support, readers[0], bundle)
        cv.append((x_tr, x_va, support.loc[fit_ids, "label"], support.loc[val_ids, "label"]))
        audits.append({"fold": fold, "fit_records": len(fit_ids), "val_records": len(val_ids), **audit})

    bases = fs.build_fixed_models(MODEL_SEED)
    eval_rows, selected = [], {}
    for model in sorted(COMPACT_GRIDS):
        base = bases[model]
        best_key = None
        for ci, pars in enumerate(candidate_overrides(COMPACT_GRIDS[model], base), 1):
            oof = pd.Series(index=support.index, dtype=float)
            faucs = []
            for x_tr, x_va, y_tr, y_va in cv:
                p = probability(clone(base).set_params(**pars).fit(x_tr, y_tr), x_va)
                oof.loc[x_va.index] = p
                faucs.append(float(roc_auc_score(y_va, p)))
            mean_auc = float(np.mean(faucs))
            oof_auc = float(roc_auc_score(support["label"], oof))
            row = {"Model": model, "Candidate": ci, "Parameter_overrides": json.dumps(pars, sort_keys=True),
                   "Support_CV_mean_AUC": mean_auc, "Support_CV_SD_AUC": float(np.std(faucs, ddof=1)),
                   "Support_pooled_OOF_AUC": oof_auc, **{f"Fold_{i}_AUC": a for i, a in enumerate(faucs, 1)}}
            eval_rows.append(row)
            key = (round(mean_auc, 12), round(oof_auc, 12), -ci)
            if best_key is None or key > best_key:
                best_key = key
                selected[model] = (pars, row, oof)

    ranked = sorted(selected, key=lambda m: (-round(selected[m][1]["Support_CV_mean_AUC"], 12),
                                             -round(selected[m][1]["Support_pooled_OOF_AUC"], 12), m))
    winner = ranked[0]
    cutoffs = {m: oof_cutoff(support["label"], selected[m][2]) for m in ranked}

    x_full, full_bundle, full_audit = fit_preprocessing(support.index, support, readers, cfg)
    x_qry = transform(query.index, meta, readers[0], full_bundle)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sup_draws, qry_draws = cluster_bootstrap(support, rng), cluster_bootstrap(query, rng)

    pred_rows, perf_rows, summary_rows, best_params = [], [], [], {}
    for model in ranked:
        pars, cv_row, oof = selected[model]
        threshold, j = cutoffs[model]
        est = clone(bases[model]).set_params(**pars).fit(x_full, support["label"])
        best_params[model] = {k: (str(v) if isinstance(v, float) and not np.isfinite(v) else v) for k, v in est.get_params().items()}
        if model == winner:
            sel = list(full_bundle["selected"])
            inference_pre = {
                "mean": full_bundle["mean"].loc[sel].copy(),
                "sd": full_bundle["sd"].loc[sel].copy(),
                "features": sel,
                "combat": full_bundle["combat"].subset_features(sel),
                "selected": sel,
                "coefficients": full_bundle["coefficients"].loc[sel].copy(),
            }
            winner_bundle = {"model": model, "classifier": est, "preprocessing": inference_pre, "threshold": threshold}
        pts = {}
        for grp, frame, scores, draws in (
            (SUPPORT, support, probability(est, x_full), sup_draws),
            (OOF, support, oof.to_numpy(), sup_draws),
            (QUERY, query, probability(est, x_qry), qry_draws),
        ):
            fold_vals = folds.loc[frame.index, "fold"].to_numpy() if grp == OOF else 0
            preds = frame[["label", "patient_group"]].reset_index().assign(
                Family="Radiomics", Model=f"Radiomics_{model}", Group=grp, Fold=fold_vals,
                score=scores, threshold=threshold, prediction=(scores >= threshold).astype(int),
            )
            pred_rows.append(preds)
            pt = evaluate(preds, threshold, draws)
            pts[grp] = pt
            perf_rows.append({"Model": model, "Group": grp, "Winner": model == winner, **pt})
        summary_rows.append({
            **cv_row, "Winner": model == winner, "Support_OOF_Youden_J": j, "Threshold": threshold,
            "Support_apparent_AUC": pts[SUPPORT]["AUC"],
            **{f"Query_{k}": v for k, v in pts[QUERY].items() if k not in ("Threshold", "N_records", "N_patients")},
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    eval_df = pd.DataFrame(eval_rows)
    all_preds = pd.concat(pred_rows, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    eval_df.to_csv(out_dir / "radiomics_cv_candidates.csv", index=False)
    pd.DataFrame(perf_rows).to_csv(out_dir / "radiomics_performance_youden.csv", index=False)
    summary.to_csv(out_dir / "radiomics_classifier_summary.csv", index=False)
    all_preds.to_csv(out_dir / "radiomics_all_predictions.csv", index=False)
    all_preds.loc[all_preds["Model"].eq(f"Radiomics_{winner}")].to_csv(out_dir / "radiomics_winner_predictions.csv", index=False)
    full_bundle["coefficients"].rename_axis("feature").to_csv(out_dir / "radiomics_support_lasso_coefficients.csv")
    joblib.dump(winner_bundle, out_dir / "radiomics_winner.joblib", compress=3)
    export_lasso_source(out_dir, full_bundle, support, readers[0], meta)
    (out_dir / "radiomics_run_config.json").write_text(json.dumps({
        "candidates": len(eval_df),
        "candidate_counts": eval_df.groupby("Model").size().to_dict(),
        "model_seed": MODEL_SEED,
        "bootstrap_n": BOOTSTRAP_N,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "winner": winner,
        "best_parameters": best_params,
        "preprocessing_by_fold": audits,
        "preprocessing_full_support": full_audit,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summary[["Model", "Support_CV_mean_AUC", "Support_CV_SD_AUC", "Threshold", "Query_AUC", "Query_MCC", "Query_ACC"]].round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split-csv", type=Path, default=REPO_ROOT.parent / "clean_data/splits/patient_split.csv")
    p.add_argument("--folds-csv", type=Path, default=REPO_ROOT.parent / "clean_data/splits/support_5fold_cv.csv")
    p.add_argument("--inputs-dir", type=Path, default=REPO_ROOT.parent / "clean_data/radiomics")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT.parent / "results/reproduction/radiomics")
    a = p.parse_args()
    run(a.split_csv, a.folds_csv, a.inputs_dir, a.output_dir)
