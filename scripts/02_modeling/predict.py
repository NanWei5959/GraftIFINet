from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "supplementary/radiomics/code"))

import joblib
import numpy as np
import pandas as pd
import torch

from fungal_mil.mil import MILConfig, predict_ensemble

WEIGHTS_DIR = REPO_ROOT / "weights/trained"


def _extract_bags_from_nifti(image_dir: Path, mask_dir: Path, encoder_weights: Path, device: torch.device):
    from torchvision import models
    from fungal_mil.imaging import crop_slice, read_pair, select_16_slices

    model = models.resnet34(weights=None)
    if encoder_weights.exists():
        state = torch.load(encoder_weights, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state) if isinstance(state, dict) else state
        model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    else:
        model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    enc = torch.nn.Sequential(*list(model.children())[:-1]).to(device).eval()
    for param in enc.parameters():
        param.requires_grad_(False)

    image_paths = sorted(image_dir.glob("*.nii.gz"))
    if not image_paths:
        raise ValueError(f"No .nii.gz images found in {image_dir}")
    case_ids, bags, slots = [], [], []
    with torch.inference_mode():
        for img_path in image_paths:
            cid = img_path.name[:-7]
            mask_path = mask_dir / img_path.name
            if not mask_path.is_file():
                raise FileNotFoundError(mask_path)
            img, msk = read_pair(img_path, mask_path)
            z, slot = select_16_slices(msk.sum(axis=(1, 2)))
            batch = torch.cat([crop_slice(img[k], msk[k])[0] for k in z]).to(device)
            feat = torch.cat([enc(part) for part in batch.split(8)]).flatten(1).cpu().numpy()
            case_ids.append(cid)
            bags.append(feat)
            slots.append(slot)
    return case_ids, np.stack(bags), np.asarray(slots)


def predict_dl(model_key: str, args: argparse.Namespace) -> pd.DataFrame:
    ckpt_map = {
        "mil16": WEIGHTS_DIR / "MIL16_ResNet34.joblib",
        "2d": WEIGHTS_DIR / "2D_ResNet34.joblib",
        "3d": WEIGHTS_DIR / "3D_ResNet34.joblib",
    }
    checkpoint = args.checkpoint or ckpt_map[model_key]
    bundle = joblib.load(checkpoint)
    cfg = MILConfig(**bundle["config"])
    threshold = float(bundle["threshold"])
    device = torch.device(args.device)

    if model_key in ("mil16", "2d"):
        if args.features_npz is not None:
            with np.load(args.features_npz, allow_pickle=False) as z:
                case_ids = [str(v) for v in z["case_id"]]
                bags = z["embeddings"]
                slots = z["largest_slot"]
        elif args.image_dir is not None and args.mask_dir is not None:
            case_ids, bags, slots = _extract_bags_from_nifti(args.image_dir, args.mask_dir, args.encoder_weights, device)
        else:
            raise ValueError("Provide either --features-npz or both --image-dir and --mask-dir.")
        x = bags if model_key == "mil16" else bags[np.arange(len(case_ids)), slots]
    else:
        if args.features_csv is None:
            raise ValueError("Provide --features-csv with 512 MedicalNet GAP features for the 3D model.")
        df3d = pd.read_csv(args.features_csv, dtype={"case_id": str}).set_index("case_id")
        case_ids = df3d.index.tolist()
        x = df3d.to_numpy(dtype=np.float32)

    scores, attn = predict_ensemble(x, bundle["checkpoints"], cfg, device)
    out = pd.DataFrame({
        "case_id": case_ids,
        "score": scores,
        "threshold": threshold,
        "prediction": (scores >= threshold).astype(int),
    })
    if attn is not None:
        for i in range(attn.shape[1]):
            out[f"attention_slice_{i + 1:02d}"] = attn[:, i]
    return out


def predict_radiomics(args: argparse.Namespace) -> pd.DataFrame:
    if args.features_csv is None or args.scanner_csv is None:
        raise ValueError("Provide --features-csv and --scanner-csv for radiomics inference.")
    checkpoint = args.checkpoint or (WEIGHTS_DIR / "radiomics_random_forest.joblib")
    bundle = joblib.load(checkpoint)
    pre = bundle["preprocessing"]
    clf = bundle["classifier"]
    threshold = float(bundle["threshold"])

    feats = pd.read_csv(args.features_csv, dtype=str)
    id_col = "case_id" if "case_id" in feats.columns else "ID"
    feats[id_col] = feats[id_col].astype(str).str.removesuffix(".nii.gz")
    feats = feats.set_index(id_col)

    scanners = pd.read_csv(args.scanner_csv, dtype=str)
    sc_col = "case_id" if "case_id" in scanners.columns else "ID"
    scanners[sc_col] = scanners[sc_col].astype(str).str.removesuffix(".nii.gz")
    scanners = scanners.set_index(sc_col)

    ids = feats.index.tolist()
    missing_feats = [f for f in pre["features"] if f not in feats.columns]
    if missing_feats:
        raise ValueError(f"Missing required radiomic features: {missing_feats}")
    raw = feats.loc[ids, pre["features"]].apply(pd.to_numeric, errors="raise")
    z = (raw - pre["mean"]) / pre["sd"]
    harmonized = pre["combat"].transform(z, scanners.loc[ids, "manufacturer"])[pre["selected"]]
    pos_idx = list(clf.classes_).index(1)
    scores = clf.predict_proba(harmonized)[:, pos_idx]
    return pd.DataFrame({
        "case_id": ids,
        "score": scores,
        "threshold": threshold,
        "prediction": (scores >= threshold).astype(int),
    })


def _read_feature_table(path: Path) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(path, dtype={"case_id": str, "ID": str})
    id_col = "case_id" if "case_id" in df.columns else ("ID" if "ID" in df.columns else None)
    if id_col is not None:
        case_ids = df[id_col].astype(str).str.strip().str.removesuffix(".nii.gz").tolist()
    else:
        case_ids = [str(i) for i in range(len(df))]
    return df, case_ids


def _resolve_column(df: pd.DataFrame, candidates: tuple[str, ...], label: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for col in candidates:
        if col.lower() in lower_map:
            return lower_map[col.lower()]
    raise ValueError(f"Missing required {label} column in features CSV.")


def predict_semantic(args: argparse.Namespace) -> pd.DataFrame:
    if args.features_csv is None:
        raise ValueError("Provide --features-csv with Cholestasis and Focal liver lesion columns.")
    checkpoint = args.checkpoint or (WEIGHTS_DIR / "semantic_firth.json")
    spec = json.loads(checkpoint.read_text(encoding="utf-8"))
    coefs = spec["coefficients"]
    threshold = float(spec["threshold"])

    df, case_ids = _read_feature_table(args.features_csv)
    chol_col = _resolve_column(df, ("Cholestasis", "cholestasis"), "Cholestasis")
    fll_col = _resolve_column(df, ("Focal liver lesion", "focal_liver_lesion"), "Focal liver lesion")
    b0 = float(coefs["(Intercept)"]["beta"])
    b_chol = float(coefs["cholestasis"]["beta"])
    b_fll = float(coefs["focal_liver_lesion"]["beta"])
    x_chol = pd.to_numeric(df[chol_col], errors="raise").to_numpy(dtype=float)
    x_fll = pd.to_numeric(df[fll_col], errors="raise").to_numpy(dtype=float)
    scores = 1.0 / (1.0 + np.exp(-(b0 + b_chol * x_chol + b_fll * x_fll)))
    return pd.DataFrame({
        "case_id": case_ids,
        "score": scores,
        "threshold": threshold,
        "prediction": (scores >= threshold).astype(int),
    })


def predict_clinical(args: argparse.Namespace) -> pd.DataFrame:
    if args.features_csv is None:
        raise ValueError("Provide --features-csv with a MELD (or meld) column.")
    checkpoint = args.checkpoint or (WEIGHTS_DIR / "clinical_firth.json")
    spec = json.loads(checkpoint.read_text(encoding="utf-8"))
    coefs = spec["coefficients"]
    threshold = float(spec["threshold"])

    df, case_ids = _read_feature_table(args.features_csv)
    meld_col = _resolve_column(df, ("MELD", "meld"), "MELD")
    b0 = float(coefs["(Intercept)"]["beta"])
    b_meld = float(coefs["meld"]["beta"])
    x_meld = pd.to_numeric(df[meld_col], errors="raise").to_numpy(dtype=float)
    scores = 1.0 / (1.0 + np.exp(-(b0 + b_meld * x_meld)))
    return pd.DataFrame({
        "case_id": case_ids,
        "score": scores,
        "threshold": threshold,
        "prediction": (scores >= threshold).astype(int),
    })


def main() -> None:
    p = argparse.ArgumentParser(description="Run inference with released trained model weights.")
    p.add_argument("--model", choices=("mil16", "2d", "3d", "radiomics", "semantic", "clinical"), required=True)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--features-npz", type=Path, default=None)
    p.add_argument("--features-csv", type=Path, default=None)
    p.add_argument("--scanner-csv", type=Path, default=None)
    p.add_argument("--image-dir", type=Path, default=None)
    p.add_argument("--mask-dir", type=Path, default=None)
    p.add_argument(
        "--encoder-weights",
        type=Path,
        default=REPO_ROOT.parent / "clean_data/pretrained_weights/torchvision_resnet34_imagenet1k_v1.pth",
    )
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-csv", type=Path, required=True)
    a = p.parse_args()

    if a.model in ("mil16", "2d", "3d"):
        result = predict_dl(a.model, a)
    elif a.model == "radiomics":
        result = predict_radiomics(a)
    elif a.model == "semantic":
        result = predict_semantic(a)
    else:
        result = predict_clinical(a)

    a.output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(a.output_csv, index=False)
    print(f"Wrote {len(result)} predictions to {a.output_csv}")


if __name__ == "__main__":
    main()
