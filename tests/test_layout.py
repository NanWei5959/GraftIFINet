from pathlib import Path
import unittest
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


sys.path.insert(0, str(ROOT / "src"))
from fungal_mil.cohorts import validate_split


class TestLayout(unittest.TestCase):
    def test_required_files_exist(self):
        expected = [
            "README.md",
            "pyproject.toml",
            "requirements.txt",
            "run_pipeline.py",
            "configs/mil.json",
            "data/README.md",
            "supplementary/data/reference_performance.csv",
            "supplementary/radiomics/inputs/fixed_configuration.json",
            "src/fungal_mil/metrics.py",
            "src/fungal_mil/mil.py",
            "scripts/02_modeling/extract_features.py",
            "scripts/02_modeling/extract_3d_features.py",
            "scripts/02_modeling/run_mil.py",
            "scripts/02_modeling/predict.py",
            "scripts/03_evaluation/summarize_models.py",
            "scripts/03_evaluation/evaluate_models.R",
            "supplementary/clinical/fit_clinical_firth.R",
            "supplementary/semantic/fit_firth.R",
            "supplementary/radiomics/run_radiomics.py",
            "weights/manifest.csv",
            "weights/trained/MIL16_ResNet34.joblib",
            "weights/trained/2D_ResNet34.joblib",
            "weights/trained/3D_ResNet34.joblib",
            "weights/trained/radiomics_random_forest.joblib",
            "weights/trained/semantic_firth.json",
            "weights/trained/clinical_firth.json",
        ]
        for rel in expected:
            self.assertTrue((ROOT / rel).exists(), f"Missing {rel}")

    def test_public_inputs(self):
        permitted = {
            "supplementary/data/reference_performance.csv",
            "supplementary/radiomics/inputs/feature_dictionary.csv",
            "weights/manifest.csv",
        }
        for directory in ("supplementary", "data", "weights"):
            for path in (ROOT / directory).rglob("*.csv"):
                self.assertIn(path.relative_to(ROOT).as_posix(), permitted)

    def test_split_boundaries(self):
        records = pd.DataFrame({
            "set": ["support"] * 10 + ["query"] * 2,
            "patient_group": list(range(12)), "label": [0, 1] * 6,
        })
        folds = records.iloc[:10].drop(columns="set").assign(fold=[1, 2, 3, 4, 5] * 2)
        validate_split(records, folds)
        with self.assertRaises(ValueError):
            validate_split(records, folds.iloc[:-1])
        records.loc[10, "patient_group"] = 0
        with self.assertRaises(ValueError):
            validate_split(records, folds)
        records.loc[10, "patient_group"] = 10
        records.loc[2, "patient_group"] = folds.loc[2, "patient_group"] = 0
        with self.assertRaises(ValueError):
            validate_split(records, folds)


if __name__ == "__main__":
    unittest.main()
