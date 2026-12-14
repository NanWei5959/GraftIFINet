from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "supplementary/radiomics"))
sys.path.insert(0, str(REPO_ROOT / "supplementary/radiomics/code"))

import joblib
import numpy as np
import pandas as pd
import shap

from run_radiomics import read_scanners, transform


def run(split_csv: Path, inputs_dir: Path, winner_joblib: Path, out_dir: Path) -> None:
    split = pd.read_csv(split_csv, dtype={"case_id": str}).set_index("case_id").sort_index()
    meta = split.join(read_scanners(inputs_dir / "scanner_metadata.csv"), validate="one_to_one")
    train = meta.loc[meta["set"].eq("support")]
    test = meta.loc[meta["set"].eq("query")]
    reader1 = pd.read_csv(inputs_dir / "reader1_all_features.csv", dtype={"ID": str}).set_index("ID")
    reader1.index = reader1.index.str.removesuffix(".nii.gz")

    art = joblib.load(winner_joblib)
    model, pre = art["classifier"], art["preprocessing"]
    x_tr = transform(train.index, meta, reader1, pre)
    x_te = transform(test.index, meta, reader1, pre)
    idx = list(model.classes_).index(1)
    score = model.predict_proba(x_te)[:, idx]

    explainer = shap.TreeExplainer(model, data=x_tr, feature_perturbation="interventional", model_output="probability")
    exp = explainer(x_te)
    delta = np.asarray(exp.values)[:, :, idx]
    base = np.asarray(exp.base_values)[:, idx]
    np.testing.assert_allclose(base + delta.sum(axis=1), score, rtol=0, atol=1e-7)

    out_dir.mkdir(parents=True, exist_ok=True)
    wide = pd.DataFrame(delta, index=test.index, columns=x_te.columns)
    wide.assign(P_IFI=score, SHAP_baseline=base).to_csv(out_dir / "radiomics_test_shap_values.csv")
    x_te.to_csv(out_dir / "radiomics_test_model_inputs.csv")
    imp = wide.abs().mean().rename("mean_absolute_shap").sort_values(ascending=False)
    imp.to_csv(out_dir / "radiomics_test_shap_importance.csv", index_label="feature")
    (out_dir / "shap_config.json").write_text(json.dumps({
        "method": "Interventional TreeSHAP",
        "background_records": len(train),
        "explained_records": len(test),
        "max_additivity_error": float(np.max(np.abs(base + delta.sum(axis=1) - score))),
    }, indent=2) + "\n", encoding="utf-8")
    print(imp.round(4).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split-csv", type=Path, default=REPO_ROOT.parent / "clean_data/splits/patient_split.csv")
    p.add_argument("--inputs-dir", type=Path, default=REPO_ROOT.parent / "clean_data/radiomics")
    p.add_argument("--winner-joblib", type=Path, default=REPO_ROOT.parent / "results/reproduction/radiomics/radiomics_winner.joblib")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT.parent / "results/reproduction/interpretability")
    a = p.parse_args()
    run(a.split_csv, a.inputs_dir, a.winner_joblib, a.output_dir)
