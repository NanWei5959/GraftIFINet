from __future__ import annotations

import argparse
import itertools
import logging
from pathlib import Path
import numpy as np
import radiomics
from radiomics import imageoperations as io
import SimpleITK as sitk
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SETTINGS = REPO_ROOT / "supplementary/radiomics/extraction/settings/pyradiomics_manuscript.yaml"


def compute_case_maps(case_id: str, features: list[str], image_dir: Path, mask_dir: Path, out_dir: Path, radius: int = 2) -> None:
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    settings = yaml.safe_load(SETTINGS.read_text(encoding="utf-8"))["setting"]
    image = sitk.ReadImage(str(image_dir / f"{case_id}.nii.gz"))
    mask = sitk.ReadImage(str(mask_dir / f"{case_id}.nii.gz"), sitk.sitkUInt8)
    image = sitk.Clamp(sitk.Cast(image, sitk.sitkFloat32), sitk.sitkFloat32, -100.0, 200.0)
    mask_arr = sitk.GetArrayViewFromImage(mask)
    z = int(mask_arr.sum(axis=(1, 2)).argmax())
    ct_slice = np.array(sitk.GetArrayViewFromImage(image)[z])
    liver = np.array(mask_arr[z], dtype=bool)
    bbox, _ = io.checkMask(image, mask, **settings)
    classes = radiomics.getFeatureClasses()
    maps = {}
    filters = itertools.chain(io.getLoGImage(image, mask, sigma=[3.0], **settings), io.getWaveletImage(image, mask, **settings))
    for filtered, prefix, fset in filters:
        req = [f for f in features if f.startswith(prefix + "_")]
        if not req:
            continue
        v_img, v_msk = io.cropToTumorMask(filtered, mask, bbox, padDistance=radius)
        off = image.TransformPhysicalPointToIndex(v_img.GetOrigin())
        loc_z = z - off[2]
        for name in req:
            fam, short = name[len(prefix) + 1:].split("_", 1)
            vox = classes[fam](v_img, v_msk, voxelBased=True, kernelRadius=radius, maskedKernel=True, initValue=np.nan, voxelBatch=256, **fset)
            centres = vox.labelledVoxelCoordinates
            vox.labelledVoxelCoordinates = centres[:, centres[0] == loc_z]
            vox.enableFeatureByName(short)
            sl = sitk.GetArrayViewFromImage(vox.execute()[short])[loc_z]
            spatial = np.full(liver.shape, np.nan, dtype=np.float32)
            spatial[off[1]:off[1] + sl.shape[0], off[0]:off[0] + sl.shape[1]] = sl
            maps[name] = spatial
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{case_id}.npz", ct_hu=ct_slice, roi=liver, slice_z=z,
                        feature_names=np.asarray(features), maps=np.stack([maps[k] for k in features]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case-id", required=True)
    p.add_argument("--features", nargs="+", required=True)
    p.add_argument("--image-dir", type=Path, required=True)
    p.add_argument("--mask-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT.parent / "results/reproduction/interpretability/radiomics_ct_maps")
    p.add_argument("--kernel-radius", type=int, default=2)
    a = p.parse_args()
    compute_case_maps(a.case_id, a.features, a.image_dir, a.mask_dir, a.output_dir, a.kernel_radius)
