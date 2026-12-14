from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import sys
import torch
from torchvision import models

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from fungal_mil.imaging import crop_slice, read_pair, select_16_slices


def load_resnet34(weights_path: Path, device: torch.device) -> torch.nn.Module:
    model = models.resnet34(weights=None)
    if weights_path.exists():
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state) if isinstance(state, dict) else state
        model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    else:
        model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    enc = torch.nn.Sequential(*list(model.children())[:-1]).to(device).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split-csv", type=Path, default=REPO_ROOT.parent / "clean_data/splits/patient_split.csv")
    p.add_argument("--image-dir", type=Path, required=True)
    p.add_argument("--mask-dir", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=REPO_ROOT.parent / "clean_data/pretrained_weights/torchvision_resnet34_imagenet1k_v1.pth")
    p.add_argument("--output-npz", type=Path, default=REPO_ROOT.parent / "results/reproduction/features/mil16_resnet34_slices.npz")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    torch.set_num_threads(4)
    device = torch.device(a.device)
    enc = load_resnet34(a.weights, device)
    case_ids = pd.read_csv(a.split_csv, dtype={"case_id": str})["case_id"].tolist()
    bags, zs, slots = [], [], []
    with torch.inference_mode():
        for cid in case_ids:
            img, msk = read_pair(a.image_dir / f"{cid}.nii.gz", a.mask_dir / f"{cid}.nii.gz")
            z, slot = select_16_slices(msk.sum(axis=(1, 2)))
            batch = torch.cat([crop_slice(img[k], msk[k])[0] for k in z]).to(device)
            # Match the original GPU batch size for both halves of each bag.
            feat = torch.cat([enc(part) for part in batch.split(8)]).flatten(1).cpu().numpy()
            bags.append(feat)
            zs.append(z)
            slots.append(slot)
    a.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output_npz, case_id=np.asarray(case_ids), embeddings=np.stack(bags),
                        slice_z=np.stack(zs), largest_slot=np.asarray(slots))
    print(f"Saved {a.output_npz} ({len(case_ids)} records)")


if __name__ == "__main__":
    main()
