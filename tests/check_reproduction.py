from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outputs-dir", type=Path, default=ROOT.parent / "results/reproduction")
    a = p.parse_args()

    ref = pd.read_csv(ROOT / "supplementary/data/reference_performance.csv").set_index("Model")
    obs = pd.read_csv(a.outputs_dir / "evaluation/all_evaluated_models_query.csv").set_index("Model")
    rad = pd.read_csv(a.outputs_dir / "radiomics/radiomics_classifier_summary.csv")
    expected_rad = {
        "LR", "SVM", "RandomForest", "ExtraTrees", "XGBoost",
        "LightGBM", "NaiveBayes", "AdaBoost", "GradientBoosting",
    }
    assert set(rad["Model"]) == expected_rad, f"Unexpected radiomics models: {set(rad['Model'])}"
    assert rad.loc[rad["Winner"], "Model"].tolist() == ["RandomForest"], "Expected RandomForest winner."

    for model, expected in ref.iterrows():
        got = obs.loc[model]
        for col in ("AUC", "MCC", "ACC", "Sensitivity", "Specificity"):
            np.testing.assert_allclose(got[col], expected[col], rtol=0, atol=1e-4, err_msg=f"{model} {col}")
        for col in ("TN", "FP", "FN", "TP"):
            assert int(got[col]) == int(expected[col]), f"{model} {col}: {got[col]} != {expected[col]}"
    print("All reference metrics reproduced.")


if __name__ == "__main__":
    main()
