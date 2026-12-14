from __future__ import annotations

import argparse
from pathlib import Path

from monai.networks.nets import resnet34
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_medicalnet_resnet34(weights_path: Path, device: torch.device) -> torch.nn.Module:
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"MedicalNet 3D ResNet34 weights not found: {weights_path}. "
            "Obtain medicalnet_resnet34_23datasets.pth from the upstream repository."
        )
    model = resnet34(
        spatial_dims=3,
        n_input_channels=1,
        num_classes=2,
        shortcut_type="A",
        feed_forward=False,
        bias_downsample=False,
        conv1_t_stride=2,
    )
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state) if isinstance(state, dict) else state
    model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, strict=True)
    model = model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def main() -> None:
    p = argparse.ArgumentParser(
        description="Extract 512-dimensional global average pooled features using frozen 3D MedicalNet ResNet34."
    )
    p.add_argument("--split-csv", type=Path, default=None, help="Optional split CSV to select case_id order.")
    p.add_argument("--image-dir", type=Path, required=True, help="Directory of 128x128x128 3D cropped ROI .nii.gz volumes.")
    p.add_argument(
        "--weights",
        type=Path,
        default=REPO_ROOT.parent / "clean_data/pretrained_weights/medicalnet_resnet34_23datasets.pth",
    )
    p.add_argument(
        "--output-csv",
        type=Path,
        default=REPO_ROOT.parent / "results/reproduction/features/3d_resnet34_imagelevel_pretrained_gap_features.csv",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    torch.set_num_threads(4)
    device = torch.device(a.device)
    encoder = load_medicalnet_resnet34(a.weights, device)

    if a.split_csv is not None:
        case_ids = pd.read_csv(a.split_csv, dtype={"case_id": str})["case_id"].tolist()
    else:
        paths = sorted(a.image_dir.glob("*.nii.gz"))
        if not paths:
            raise ValueError(f"No .nii.gz volumes found in {a.image_dir}")
        case_ids = [path.name[:-7] for path in paths]

    rows = []
    with torch.inference_mode():
        for cid in case_ids:
            path = a.image_dir / f"{cid}.nii.gz"
            if not path.is_file():
                raise FileNotFoundError(path)
            arr = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float32)
            if arr.ndim != 3:
                raise ValueError(f"Expected 3D volume for {cid}, got shape {arr.shape}")
            feat = encoder(torch.from_numpy(arr)[None, None].to(device)).flatten().cpu().numpy()
            rows.append([cid, *feat.tolist()])

    cols = ["case_id", *[f"3d_resnet34_gap_{i:04d}" for i in range(512)]]
    a.output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=cols).to_csv(a.output_csv, index=False, lineterminator="\n")
    print(f"Saved {a.output_csv} ({len(rows)} records)")


if __name__ == "__main__":
    main()
