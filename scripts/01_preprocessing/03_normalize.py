"""Clip CT to a fixed HU window and map to [0, 1]; preserve spatial metadata."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def normalize_ct(array, width=300.0, level=50.0):
    if width <= 0:
        raise ValueError("Window width must be positive.")
    lower = level - width / 2
    return (np.clip(array.astype(np.float32), lower, level + width / 2) - lower) / width


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-image-dir", type=Path, required=True)
    p.add_argument("--input-mask-dir", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--window-width", type=float, default=300)
    p.add_argument("--window-level", type=float, default=50)
    a = p.parse_args()
    for name in ("images", "masks"):
        (a.output_root / name).mkdir(parents=True, exist_ok=True)
    files = sorted(a.input_image_dir.glob("*.nii.gz"))
    if not files:
        raise ValueError("No NIfTI images found.")
    for path in files:
        mask = a.input_mask_dir / path.name
        if not mask.is_file():
            raise FileNotFoundError(mask)
        image = sitk.ReadImage(str(path))
        result = sitk.GetImageFromArray(
            normalize_ct(sitk.GetArrayFromImage(image), a.window_width, a.window_level)
        )
        result.CopyInformation(image)
        sitk.WriteImage(result, str(a.output_root / "images" / path.name))
        sitk.WriteImage(sitk.ReadImage(str(mask)), str(a.output_root / "masks" / path.name))


if __name__ == "__main__":
    main()
