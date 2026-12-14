from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import pandas as pd

from fungal_mil.metrics import BOOTSTRAP_SEED, cluster_bootstrap

MAIN = ("Clinical Firth", "Semantic Firth", "Radiomics Random Forest", "DL MIL16 ResNet34")
ANCHOR = "DL MIL16 ResNet34"
COMPARATORS = ("Clinical Firth", "Semantic Firth", "Radiomics Random Forest")
GROUP_MAP = {
    "Training/Support": "Support apparent",
    "Training/Support_Apparent": "Support apparent",
    "Support_5Fold_OOF": "Support five-fold OOF",
    "Support_Validation_Only": "Support repeated-holdout validation only",
    "Test/Query": "Query",
}
COHORT_MAP = {"Support apparent": "Training cohort", "Query": "Test cohort"}


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"case_id": str}, float_precision="round_trip")


def summarize(split_csv: Path, outputs_dir: Path, out_dir: Path) -> None:
    split = _read(split_csv).sort_values("case_id").reset_index(drop=True)
    sources = (
        ("Clinical", "Clinical Firth", "Main", outputs_dir / "clinical/Clinical_Firth_performance_youden.csv",
         outputs_dir / "clinical/Clinical_Firth_predictions.csv", None, "Clinical_Firth"),
        ("Semantic", "Semantic Firth", "Main", outputs_dir / "semantic/Firth_performance_youden.csv",
         outputs_dir / "semantic/Firth_predictions.csv", None, "Semantic_Firth"),
        ("Radiomics", "Radiomics Random Forest", "Main", outputs_dir / "radiomics/radiomics_performance_youden.csv",
         outputs_dir / "radiomics/radiomics_winner_predictions.csv", "RandomForest", "Radiomics_RandomForest"),
        ("Deep learning", "DL MIL16 ResNet34", "Main", outputs_dir / "deep_learning/dl_fixed_lr_performance.csv",
         outputs_dir / "deep_learning/dl_fixed_lr_predictions.csv", "MIL16", "MIL16"),
        ("Deep learning", "DL 2D ResNet34", "Representation comparison", outputs_dir / "deep_learning/dl_fixed_lr_performance.csv",
         outputs_dir / "deep_learning/dl_fixed_lr_predictions.csv", "2D", "2D"),
        ("Deep learning", "DL 3D ResNet34", "Representation comparison", outputs_dir / "deep_learning/dl_fixed_lr_performance.csv",
         outputs_dir / "deep_learning/dl_fixed_lr_predictions.csv", "3D", "3D"),
    )
    m_rows, p_rows = [], []
    for fam, name, role, mp, pp, mid, pid in sources:
        m = _read(mp)
        p = _read(pp)
        if mid is not None:
            m = m.loc[m["Model"].eq(mid)].copy()
        p = p.loc[p["Model"].eq(pid)].copy()
        m_rows.append(m.drop(columns=["Model", "Winner"], errors="ignore").assign(Family=fam, Model=name, Role=role, Evaluation=m["Group"].map(GROUP_MAP)))
        p_rows.append(p[["case_id", "patient_group", "label", "Group", "score", "threshold", "prediction"]].assign(
            Family=fam, Model=name, Role=role, Evaluation=p["Group"].map(GROUP_MAP)))

    all_m = pd.concat(m_rows, ignore_index=True)
    all_p = pd.concat(p_rows, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_m.to_csv(out_dir / "all_evaluated_models_full_performance.csv", index=False)
    all_p.to_csv(out_dir / "all_evaluated_models_predictions.csv", index=False)
    all_m.loc[all_m["Evaluation"].eq("Query")].to_csv(out_dir / "all_evaluated_models_query.csv", index=False)
    all_m.loc[all_m["Evaluation"].eq("Query") & all_m["Role"].eq("Main")].to_csv(out_dir / "primary_models_query.csv", index=False)

    pm = all_m.loc[all_m["Model"].isin(MAIN) & all_m["Evaluation"].isin(COHORT_MAP)].copy()
    pm["Group"] = pm["Evaluation"].map(COHORT_MAP)
    for k in ("AUC", "MCC", "ACC", "Sensitivity", "Specificity", "PPV", "NPV", "F1"):
        pm[f"{k}_CI_low"], pm[f"{k}_CI_high"] = pm[f"{k}_L95"], pm[f"{k}_U95"]
        pm[f"{k}_95CI"] = [f"{x:.3f} ({lo:.3f}-{hi:.3f})" for x, lo, hi in zip(pm[k], pm[f"{k}_L95"], pm[f"{k}_U95"])]
    pp = all_p.loc[all_p["Model"].isin(MAIN) & all_p["Evaluation"].isin(COHORT_MAP)].copy()
    pp = pp.rename(columns={"score": "Score", "prediction": "Predicted"})
    pp["Group"] = pp["Evaluation"].map(COHORT_MAP)

    bri, cal, dca, nri, idi = [], [], [], [], []
    ts = np.linspace(0.05, 0.80, 76)
    for grp, cohort in (("Training cohort", "support"), ("Test cohort", "query")):
        d = split.loc[split["set"].eq(cohort)].reset_index(drop=True)
        y = d["label"].to_numpy()
        draws = cluster_bootstrap(d, np.random.default_rng(BOOTSTRAP_SEED))
        scores = {}
        for model in MAIN:
            x = pp.loc[pp["Model"].eq(model) & pp["Group"].eq(grp)].set_index("case_id").loc[d["case_id"], "Score"].to_numpy()
            scores[model] = x
            vals = (x - y) ** 2
            lo, hi = np.quantile([vals[i].mean() for i in draws], [0.025, 0.975])
            bri.append(dict(Group=grp, Model=model, Brier=vals.mean(), Brier_CI_low=lo, Brier_CI_high=hi))
            grid = np.linspace(x.min(), x.max(), 100)
            h = np.clip(1.06 * x.std(ddof=1) * len(y) ** (-0.2), 0.10, 0.25)
            w = np.exp(-0.5 * ((grid[:, None] - x) / h) ** 2)
            sims = np.stack([(w[:, i] @ y[i]) / w[:, i].sum(axis=1) for i in draws])
            clo, chi = np.quantile(sims, [0.025, 0.975], axis=0)
            cal.append(pd.DataFrame(dict(Group=grp, Model=model, Predicted=grid, Bootstrap_mean=sims.mean(axis=0),
                                         Observed=(w @ y) / w.sum(axis=1), CI_low=clo, CI_high=chi, Bandwidth=h)))
            sel = x[:, None] >= ts
            nb = (sel & (y[:, None] == 1)).mean(axis=0) - (sel & (y[:, None] == 0)).mean(axis=0) * ts / (1.0 - ts)
            dca.append(pd.DataFrame(dict(Group=grp, Strategy=model, Threshold=ts, Net_benefit=nb)))
        for strat, nb in (("Treat all", y.mean() - (1.0 - y.mean()) * ts / (1.0 - ts)), ("Treat none", 0.0)):
            dca.append(pd.DataFrame(dict(Group=grp, Strategy=strat, Threshold=ts, Net_benefit=nb)))
        for a in COMPARATORS:
            b = ANCHOR
            diff = scores[b] - scores[a]
            def _est(ix):
                ev = y[ix] == 1
                dv = diff[ix]
                sg = np.where(np.abs(dv) < 1e-12, 0.0, np.sign(dv))
                return (sg[ev].mean() - sg[~ev].mean(), dv[ev].mean() - dv[~ev].mean())
            pt = _est(np.arange(len(y)))
            boot = np.array([_est(i) for i in draws])
            for target, j in ((nri, 0), (idi, 1)):
                sim = boot[:, j]
                lo, hi = np.quantile(sim, [0.025, 0.975])
                pv = min(1.0, 2.0 * min((np.sum(sim <= 0) + 1) / (len(sim) + 1), (np.sum(sim >= 0) + 1) / (len(sim) + 1)))
                target.append(dict(Group=grp, Reference=a, New=b, N=len(y), Estimate=pt[j], CI_low=lo, CI_high=hi, P=pv))

    for fname, df in {
        "Main_model_predictions.csv": pp,
        "Main_model_performance_full.csv": pm,
        "Calibration_and_Brier.csv": pd.DataFrame(bri),
        "Calibration_curves.csv": pd.concat(cal, ignore_index=True),
        "Decision_curve_data.csv": pd.concat(dca, ignore_index=True),
        "NRI_comparisons.csv": pd.DataFrame(nri),
        "IDI_comparisons.csv": pd.DataFrame(idi),
    }.items():
        df.to_csv(out_dir / fname, index=False)
    print(all_m.loc[all_m["Evaluation"].eq("Query"), ["Model", "AUC", "AUC_L95", "AUC_U95", "MCC", "ACC"]].round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split-csv", type=Path, default=REPO_ROOT.parent / "clean_data/splits/patient_split.csv")
    p.add_argument("--outputs-dir", type=Path, default=REPO_ROOT.parent / "results/reproduction")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT.parent / "results/reproduction/evaluation")
    a = p.parse_args()
    summarize(a.split_csv, a.outputs_dir, a.output_dir)
