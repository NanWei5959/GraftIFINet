from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import SimpleITK as sitk


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert per-patient DICOM folders or existing NIfTI files to .nii.gz."
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        required=True,
        help="Folder containing patient DICOM folders or NIfTI files.",
    )
    parser.add_argument(
        "--mask-root",
        type=Path,
        default=None,
        help="Optional folder containing masks to copy/convert.",
    )
    parser.add_argument("--output-image-dir", type=Path, required=True)
    parser.add_argument("--output-mask-dir", type=Path, default=None)
    return parser.parse_args()


def is_nifti(path: Path) -> bool:
    return path.name.endswith(".nii") or path.name.endswith(".nii.gz")


def case_id_from_nifti(path: Path) -> str:
    if path.name.endswith(".nii.gz"):
        return path.name[:-7]
    return path.stem


def convert_dicom_folder(folder: Path, output_path: Path) -> None:
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(folder))
    if not series_ids:
        raise ValueError(f"No DICOM series found in {folder}")
    if len(series_ids) != 1:
        raise ValueError(
            f"Multiple DICOM series found in {folder}; select the portal venous series first."
        )
    file_names = reader.GetGDCMSeriesFileNames(str(folder), series_ids[0])
    reader.SetFileNames(file_names)
    image = reader.Execute()
    sitk.WriteImage(image, str(output_path))


def copy_or_convert_nifti(src: Path, dst: Path) -> None:
    if src.name.endswith(".nii.gz"):
        shutil.copy2(src, dst)
    else:
        image = sitk.ReadImage(str(src))
        sitk.WriteImage(image, str(dst))


def process_images(image_root: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = sorted(image_root.iterdir())
    for entry in entries:
        if entry.is_file() and is_nifti(entry):
            case_id = case_id_from_nifti(entry)
            out = output_dir / f"{case_id}.nii.gz"
            copy_or_convert_nifti(entry, out)
            print(f"Saved image: {out.name}")
        elif entry.is_dir():
            out = output_dir / f"{entry.name}.nii.gz"
            convert_dicom_folder(entry, out)
            print(f"Saved image: {out.name}")


def process_masks(mask_root: Path | None, output_dir: Path | None) -> None:
    if mask_root is None or output_dir is None:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    for entry in sorted(mask_root.iterdir()):
        if entry.is_file() and is_nifti(entry):
            case_id = case_id_from_nifti(entry)
            out = output_dir / f"{case_id}.nii.gz"
            copy_or_convert_nifti(entry, out)
            print(f"Saved mask: {out.name}")


def main() -> None:
    args = parse_args()
    if (args.mask_root is None) != (args.output_mask_dir is None):
        raise ValueError("Provide both --mask-root and --output-mask-dir together.")
    process_images(args.image_root, args.output_image_dir)
    process_masks(args.mask_root, args.output_mask_dir)


if __name__ == "__main__":
    main()
