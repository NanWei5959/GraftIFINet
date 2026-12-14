from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torchvision import models

from fungal_mil.mil import GatedMILClassifier, MILConfig

from fungal_mil.imaging import crop_slice, read_pair


class ResNet34Map(torch.nn.Module):
    def __init__(self, weights_path: Path):
        super().__init__()
        m = models.resnet34(weights=None)
        if weights_path.exists():
            st = torch.load(weights_path, map_location="cpu", weights_only=True)
            st = st.get("state_dict", st) if isinstance(st, dict) else st
            m.load_state_dict({k.replace("module.", ""): v for k, v in st.items()})
        else:
            m = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.stem = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


def run(split_csv: Path, mil16_npz: Path, checkpoint: Path, image_dir: Path, mask_dir: Path, weights: Path, out_dir: Path, device: torch.device) -> None:
    test = pd.read_csv(split_csv, dtype={"case_id": str})
    test = test.loc[test["set"].eq("query")].sort_values("case_id").reset_index(drop=True)
    lock = joblib.load(checkpoint)
    cfg = MILConfig(**lock["config"])
    with np.load(mil16_npz, allow_pickle=False) as z:
        take = pd.Index(z["case_id"]).get_indexer(test["case_id"])
        if (take < 0).any():
            raise ValueError("Some test records are missing from the slice archive.")
        zs, archived = z["slice_z"][take], z["embeddings"][take]

    encoder = ResNet34Map(weights).to(device).requires_grad_(False).eval()
    to_t = lambda v: torch.as_tensor(v, device=device, dtype=torch.float32)
    heads = []
    for ck in lock["checkpoints"]:
        h = GatedMILClassifier(512, True, cfg).to(device).eval().requires_grad_(False)
        h.load_state_dict({k: torch.as_tensor(v) for k, v in ck["weights"].items()})
        sc, pca = ck["scaler"], ck["attention_pca"]
        heads.append((h, to_t(sc.mean_), to_t(sc.scale_), to_t(pca.mean_), to_t(pca.components_.T), to_t(np.sqrt(pca.explained_variance_))))

    maps_dir = out_dir / "mil16_test_maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    attn_rows = []
    for i, (cid, sl_z) in enumerate(zip(test["case_id"], zs)):
        img, msk = read_pair(image_dir / f"{cid}.nii.gz", mask_dir / f"{cid}.nii.gz")
        pairs = [crop_slice(img[k], msk[k]) for k in sl_z]
        inputs = torch.cat([t for t, _ in pairs]).to(device)
        roi = np.asarray([r for _, r in pairs])
        with torch.no_grad():
            fmap = torch.cat([encoder(part) for part in inputs.split(8)])
        act = fmap.detach().requires_grad_(True)
        gap = act.mean(dim=(-2, -1))[None]
        expected = to_t(archived[i])[None]
        if not torch.allclose(gap.detach(), expected, atol=0.02, rtol=0.001):
            raise ValueError("Reconstructed embeddings do not match the stored bag.")
        anchored = expected + (gap - gap.detach())
        probs, alphas = [], []
        for h, mu, sd, c, comp, wh in heads:
            x = (anchored - mu) / sd
            logits, alpha = h(x, ((x - c) @ comp) / wh)
            probs.append(logits.softmax(dim=-1)[0, 1])
            alphas.append(alpha.detach().cpu().numpy()[0])
        pred = torch.stack(probs).mean()
        grad, = torch.autograd.grad(pred, act)
        cam = (grad.mean(dim=(-2, -1), keepdim=True) * act.detach()).sum(dim=1, keepdim=True).relu()
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[:, 0].cpu().numpy() * roi
        if cam.max() > 0:
            cam /= float(cam.max())
        gray = np.clip((inputs[:, 0] * 0.229 + 0.485).detach().cpu().numpy(), 0.0, 1.0) * roi
        alpha_arr = np.asarray(alphas)
        mean_a, sd_a = alpha_arr.mean(axis=0, dtype=np.float64), alpha_arr.std(axis=0, ddof=1)
        np.savez_compressed(maps_dir / f"{cid}.npz", slice_z=sl_z, ct=gray, roi=roi, gradcam=cam, attention=mean_a, attention_sd=sd_a)
        attn_rows.append(pd.DataFrame({"case_id": cid, "slice": range(1, 17), "slice_z": sl_z, "attention": mean_a, "attention_sd": sd_a}))
    pd.concat(attn_rows, ignore_index=True).to_csv(out_dir / "mil16_test_slice_attention.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split-csv", type=Path, default=REPO_ROOT.parent / "clean_data/splits/patient_split.csv")
    p.add_argument("--mil16-npz", type=Path, default=REPO_ROOT.parent / "clean_data/features/mil16_resnet34_slices.npz")
    p.add_argument("--checkpoint", type=Path, default=REPO_ROOT.parent / "results/reproduction/deep_learning/checkpoints/MIL16_ResNet34_LR003.joblib")
    p.add_argument("--image-dir", type=Path, required=True)
    p.add_argument("--mask-dir", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=REPO_ROOT.parent / "clean_data/pretrained_weights/torchvision_resnet34_imagenet1k_v1.pth")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT.parent / "results/reproduction/interpretability")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    run(a.split_csv, a.mil16_npz, a.checkpoint, a.image_dir, a.mask_dir, a.weights, a.output_dir, torch.device(a.device))
