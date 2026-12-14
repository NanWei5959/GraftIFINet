from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        choices=["clinical", "semantic", "radiomics", "mil", "summary", "evaluation", "shap", "all"],
        default="all",
    )
    p.add_argument("--rscript", default="Rscript")
    p.add_argument("--device", choices=["cuda", "cpu"], default=None)
    p.add_argument("--data-dir", type=Path, default=ROOT.parent / "clean_data")
    p.add_argument("--output-dir", type=Path, default=ROOT.parent / "results/reproduction")
    a = p.parse_args()
    out = a.output_dir.resolve()
    data = a.data_dir.resolve()
    if out == ROOT or ROOT in out.parents:
        p.error("Choose an output directory outside the source repository.")
    py = [sys.executable, "-B"]

    if a.stage in ("clinical", "all"):
        _run([
            a.rscript,
            str(ROOT / "supplementary/clinical/fit_clinical_firth.R"),
            str(data / "splits/patient_split.csv"),
            str(data / "clinical/clinical_features_source.csv"),
            str(out / "clinical"),
        ])

    if a.stage in ("semantic", "all"):
        _run([
            a.rscript,
            str(ROOT / "supplementary/semantic/fit_firth.R"),
            str(data / "splits/patient_split.csv"),
            str(data / "semantic/semantic_features_source.csv"),
            str(out / "semantic"),
        ])

    if a.stage in ("radiomics", "all"):
        _run([
            *py,
            str(ROOT / "supplementary/radiomics/run_radiomics.py"),
            "--split-csv", str(data / "splits/patient_split.csv"),
            "--folds-csv", str(data / "splits/support_5fold_cv.csv"),
            "--inputs-dir", str(data / "radiomics"),
            "--output-dir", str(out / "radiomics"),
        ])

    if a.stage in ("mil", "all"):
        cmd = [
            *py,
            str(ROOT / "scripts/02_modeling/run_mil.py"),
            "--data-dir", str(data),
            "--config", str(ROOT / "configs/mil.json"),
            "--output-dir", str(out / "deep_learning"),
        ]
        if a.device:
            cmd += ["--device", a.device]
        _run(cmd)

    if a.stage in ("summary", "evaluation", "all"):
        _run([
            *py,
            str(ROOT / "scripts/03_evaluation/summarize_models.py"),
            "--split-csv", str(data / "splits/patient_split.csv"),
            "--outputs-dir", str(out),
            "--output-dir", str(out / "evaluation"),
        ])

    if a.stage in ("evaluation", "all"):
        _run([
            a.rscript,
            str(ROOT / "scripts/03_evaluation/evaluate_models.R"),
            str(out / "evaluation"),
        ])

    if a.stage == "shap":
        _run([
            *py,
            str(ROOT / "scripts/03_evaluation/interpretability/radiomics_shap.py"),
            "--split-csv", str(data / "splits/patient_split.csv"),
            "--inputs-dir", str(data / "radiomics"),
            "--winner-joblib", str(out / "radiomics/radiomics_winner.joblib"),
            "--output-dir", str(out / "interpretability"),
        ])


if __name__ == "__main__":
    main()
