"""Resample matched NIfTI images and masks with the MONAI Spacingd pipeline."""

import argparse
from pathlib import Path

from monai.transforms import Compose, EnsureChannelFirstd, LoadImaged, SaveImaged, Spacingd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-image-dir", type=Path, required=True)
    p.add_argument("--input-mask-dir", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--spacing", type=float, nargs=3, default=[1, 1, 1])
    a = p.parse_args()
    images = sorted(a.input_image_dir.glob("*.nii.gz"))
    if not images or min(a.spacing) <= 0:
        raise ValueError("Provide NIfTI images and positive spacing.")
    transform = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Spacingd(
                keys=["image", "label"], pixdim=tuple(a.spacing), mode=("bilinear", "nearest")
            ),
            SaveImaged(
                keys=["image"],
                output_dir=str(a.output_root / "images"),
                output_postfix="",
                resample=False,
                separate_folder=False,
            ),
            SaveImaged(
                keys=["label"],
                output_dir=str(a.output_root / "masks"),
                output_postfix="",
                resample=False,
                separate_folder=False,
            ),
        ]
    )
    for image in images:
        mask = a.input_mask_dir / image.name
        if not mask.is_file():
            raise FileNotFoundError(mask)
        transform({"image": str(image), "label": str(mask)})


if __name__ == "__main__":
    main()
