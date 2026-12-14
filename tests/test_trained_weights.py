from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "supplementary/radiomics/code"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TestTrainedWeights(unittest.TestCase):
    def test_manifest_checksums(self):
        manifest = pd.read_csv(ROOT / "weights/manifest.csv")
        included = manifest.loc[manifest["included"].astype(str).str.lower().eq("true")]
        self.assertEqual(len(included), 6)
        for row in included.itertuples(index=False):
            path = ROOT / "weights" / row.filename
            self.assertTrue(path.is_file(), f"Missing weight file: {path}")
            self.assertEqual(_sha256(path), str(row.sha256), f"Checksum mismatch: {row.filename}")

    def test_checkpoints_sanitized_of_patient_data(self):
        rad = joblib.load(ROOT / "weights/trained/radiomics_random_forest.joblib")
        pre = rad["preprocessing"]
        self.assertNotIn("lasso", pre)
        self.assertEqual(len(pre["features"]), 5)
        combat = pre["combat"]
        self.assertFalse(hasattr(combat, "fit_record_ids_"))
        self.assertEqual(combat.estimates_["stand.mean"].shape, (5, 1))
        self.assertEqual(combat.estimates_["mod.mean"].shape, (5, 1))

        sem = json.loads((ROOT / "weights/trained/semantic_firth.json").read_text(encoding="utf-8"))
        self.assertEqual(set(sem["coefficients"].keys()), {"(Intercept)", "cholestasis", "focal_liver_lesion"})

        clin = json.loads((ROOT / "weights/trained/clinical_firth.json").read_text(encoding="utf-8"))
        self.assertEqual(set(clin["coefficients"].keys()), {"(Intercept)", "meld"})

        for name in ("MIL16_ResNet34.joblib", "2D_ResNet34.joblib", "3D_ResNet34.joblib"):
            bundle = joblib.load(ROOT / "weights/trained" / name)
            self.assertEqual(len(bundle["checkpoints"]), 20)
            for ck in bundle["checkpoints"]:
                self.assertEqual(set(ck.keys()), {"round", "seed", "epoch", "weights", "scaler", "attention_pca"})

    def test_repository_has_no_cjk_or_local_paths(self):
        cjk = re.compile(r"[\u4e00-\u9fff]")
        local_path = re.compile(r"([A-Za-z]:\\|Users\\|Users/)")
        text_exts = {".py", ".R", ".md", ".json", ".csv", ".yaml", ".yml", ".txt", ".toml"}
        for path in ROOT.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix not in text_exts:
                continue
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(cjk.search(text), f"Chinese text found in {path.relative_to(ROOT)}")
            if path.name != "test_trained_weights.py":
                self.assertIsNone(local_path.search(text), f"Local path found in {path.relative_to(ROOT)}")

    def test_external_inference_synthetic_all_models(self):
        rng = np.random.default_rng(7)
        script = str(ROOT / "scripts/02_modeling/predict.py")
        py = [sys.executable, "-B", script]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            bags_npz = tmp / "synthetic_bags.npz"
            np.savez_compressed(
                bags_npz,
                case_id=np.asarray(["EXT01", "EXT02", "EXT03"]),
                embeddings=rng.normal(size=(3, 16, 512)).astype(np.float32),
                slice_z=np.tile(np.arange(16), (3, 1)),
                largest_slot=np.asarray([7, 8, 6]),
            )
            for key in ("mil16", "2d"):
                out_csv = tmp / f"pred_{key}.csv"
                subprocess.run([*py, "--model", key, "--features-npz", str(bags_npz), "--device", "cpu", "--output-csv", str(out_csv)], check=True)
                df = pd.read_csv(out_csv)
                self.assertEqual(len(df), 3)
                self.assertTrue(((df["score"] >= 0) & (df["score"] <= 1)).all())
                if key == "mil16":
                    attn_cols = [f"attention_slice_{i:02d}" for i in range(1, 17)]
                    np.testing.assert_allclose(df[attn_cols].sum(axis=1), np.ones(3), atol=1e-5)

            feat3d_csv = tmp / "synthetic_3d.csv"
            pd.DataFrame(rng.normal(size=(3, 512)), columns=[f"f{i}" for i in range(512)]).assign(
                case_id=["EXT01", "EXT02", "EXT03"]
            )[["case_id", *[f"f{i}" for i in range(512)]]].to_csv(feat3d_csv, index=False)
            out_3d = tmp / "pred_3d.csv"
            subprocess.run([*py, "--model", "3d", "--features-csv", str(feat3d_csv), "--device", "cpu", "--output-csv", str(out_3d)], check=True)
            df3d = pd.read_csv(out_3d)
            self.assertEqual(len(df3d), 3)
            self.assertTrue(((df3d["score"] >= 0) & (df3d["score"] <= 1)).all())

            rad_bundle = joblib.load(ROOT / "weights/trained/radiomics_random_forest.joblib")
            rad_feats = rad_bundle["preprocessing"]["features"]
            rad_csv = tmp / "synthetic_rad.csv"
            scan_csv = tmp / "synthetic_scan.csv"
            pd.DataFrame(rng.normal(loc=1.0, scale=0.2, size=(2, len(rad_feats))), columns=rad_feats).assign(
                case_id=["EXT01", "EXT02"]
            )[["case_id", *rad_feats]].to_csv(rad_csv, index=False)
            pd.DataFrame({"case_id": ["EXT01", "EXT02"], "manufacturer": ["Philips", "Siemens Healthineers"]}).to_csv(scan_csv, index=False)
            out_rad = tmp / "pred_rad.csv"
            subprocess.run([*py, "--model", "radiomics", "--features-csv", str(rad_csv), "--scanner-csv", str(scan_csv), "--output-csv", str(out_rad)], check=True)
            dfrad = pd.read_csv(out_rad)
            self.assertEqual(len(dfrad), 2)
            self.assertTrue(((dfrad["score"] >= 0) & (dfrad["score"] <= 1)).all())

            sem_csv = tmp / "synthetic_sem.csv"
            pd.DataFrame({"case_id": ["0001", "0002"], "cholestasis": [0, 1], "focal_liver_lesion": [0, 1]}).to_csv(sem_csv, index=False)
            out_sem = tmp / "pred_sem.csv"
            subprocess.run([*py, "--model", "semantic", "--features-csv", str(sem_csv), "--output-csv", str(out_sem)], check=True)
            dfsem = pd.read_csv(out_sem, dtype={"case_id": str})
            self.assertEqual(dfsem["case_id"].tolist(), ["0001", "0002"])
            self.assertEqual(dfsem["prediction"].tolist(), [0, 1])

            clin_csv = tmp / "synthetic_clin.csv"
            pd.DataFrame({"ID": ["0001.nii.gz", "0002.nii.gz"], "meld": [38.0, 14.0]}).to_csv(clin_csv, index=False)
            out_clin = tmp / "pred_clin.csv"
            subprocess.run([*py, "--model", "clinical", "--features-csv", str(clin_csv), "--output-csv", str(out_clin)], check=True)
            dfclin = pd.read_csv(out_clin, dtype={"case_id": str})
            self.assertEqual(dfclin["case_id"].tolist(), ["0001", "0002"])
            self.assertEqual(dfclin["prediction"].tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()
