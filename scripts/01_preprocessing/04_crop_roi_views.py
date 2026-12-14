from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import SimpleITK as sitk


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate 128x128x128 whole-liver 3D ROI volumes (for the 3D MedicalNet branch) "
            "and 224x224 maximal-slice 2D PNG previews. Note that 2D and 16-slice MIL "
            "feature extraction reads normalized 3D NIfTI volumes directly via fungal_mil.imaging."
        )
    )
    parser.add_argument("--input-image-dir", type=Path, required=True)
    parser.add_argument("--input-mask-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--size-2d", type=int, nargs=2, default=[224, 224], help="Output H W for 2D previews."
    )
    parser.add_argument(
        "--size-3d", type=int, nargs=3, default=[128, 128, 128], help="Output Z Y X for 3D."
    )
    parser.add_argument("--padding", type=int, default=0)
    parser.add_argument("--case-ids", nargs="+", help="Optional record IDs for a subset run.")
    return parser.parse_args()


def case_id_from_nifti(path: Path) -> str:
    if path.name.endswith(".nii.gz"):
        return path.name[:-7]
    return path.stem


def nifti_files(folder: Path) -> list[Path]:
    return sorted(
        [p for p in folder.iterdir() if p.name.endswith(".nii") or p.name.endswith(".nii.gz")]
    )


def bbox3d(mask: np.ndarray, padding: int) -> tuple[int, int, int, int, int, int] | None:
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        return None
    zmin, zmax = coords[0].min(), coords[0].max()
    ymin, ymax = coords[1].min(), coords[1].max()
    xmin, xmax = coords[2].min(), coords[2].max()
    zmin = max(int(zmin) - padding, 0)
    ymin = max(int(ymin) - padding, 0)
    xmin = max(int(xmin) - padding, 0)
    zmax = min(int(zmax) + padding, mask.shape[0] - 1)
    ymax = min(int(ymax) + padding, mask.shape[1] - 1)
    xmax = min(int(xmax) + padding, mask.shape[2] - 1)
    return zmin, zmax, ymin, ymax, xmin, xmax


def bbox2d(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        return None
    return int(coords[0].min()), int(coords[0].max()), int(coords[1].min()), int(coords[1].max())


def largest_roi_slice(mask: np.ndarray) -> tuple[int, int]:
    areas = np.asarray([(mask[i] > 0).sum() for i in range(mask.shape[0])])
    return int(np.argmax(areas)), int(areas.max())


def resize_3d_itk(
    array: np.ndarray,
    reference: sitk.Image,
    size_zyx: tuple[int, int, int],
    is_mask: bool,
    start_zyx=(0, 0, 0),
) -> sitk.Image:
    image = sitk.GetImageFromArray(array.astype(np.float32 if not is_mask else np.uint8))
    image.SetSpacing(reference.GetSpacing())
    image.SetDirection(reference.GetDirection())
    image.SetOrigin(reference.TransformIndexToPhysicalPoint(tuple(int(v) for v in start_zyx[::-1])))
    target_xyz = [int(size_zyx[2]), int(size_zyx[1]), int(size_zyx[0])]
    old_size = image.GetSize()
    old_spacing = image.GetSpacing()
    new_spacing = [old_spacing[i] * old_size[i] / target_xyz[i] for i in range(3)]
    filt = sitk.ResampleImageFilter()
    filt.SetSize(target_xyz)
    filt.SetOutputSpacing(new_spacing)
    filt.SetOutputOrigin(image.GetOrigin())
    filt.SetOutputDirection(image.GetDirection())
    filt.SetInterpolator(sitk.sitkNearestNeighbor if is_mask else sitk.sitkLinear)
    return filt.Execute(image)


def main() -> None:
    args = parse_args()
    out_3d_img = args.output_root / "crop_3d" / "images"
    out_3d_mask = args.output_root / "crop_3d" / "masks"
    out_2d = args.output_root / "crop_2d" / "images"
    for folder in [out_3d_img, out_3d_mask, out_2d]:
        folder.mkdir(parents=True, exist_ok=True)

    size_2d_hw = tuple(int(v) for v in args.size_2d)
    size_3d_zyx = tuple(int(v) for v in args.size_3d)
    mask_by_id = {case_id_from_nifti(path): path for path in nifti_files(args.input_mask_dir)}

    for image_path in nifti_files(args.input_image_dir):
        case_id = case_id_from_nifti(image_path)
        if args.case_ids and case_id not in args.case_ids:
            continue
        if case_id not in mask_by_id:
            print(f"Skip {case_id}: mask not found")
            continue
        image_itk = sitk.ReadImage(str(image_path))
        mask_itk = sitk.ReadImage(str(mask_by_id[case_id]))
        image = sitk.GetArrayFromImage(image_itk).astype(np.float32)
        mask = sitk.GetArrayFromImage(mask_itk)
        if (
            image.shape != mask.shape
            or not np.allclose(image_itk.GetSpacing(), mask_itk.GetSpacing())
            or not np.allclose(image_itk.GetOrigin(), mask_itk.GetOrigin())
            or not np.allclose(image_itk.GetDirection(), mask_itk.GetDirection())
        ):
            raise ValueError(f"Image/mask geometry mismatch: {case_id}")

        box = bbox3d(mask, args.padding)
        if box is None:
            print(f"Skip {case_id}: empty mask")
            continue
        zmin, zmax, ymin, ymax, xmin, xmax = box
        crop_img = image[zmin : zmax + 1, ymin : ymax + 1, xmin : xmax + 1]
        crop_mask = mask[zmin : zmax + 1, ymin : ymax + 1, xmin : xmax + 1]
        crop_img = crop_img * (crop_mask > 0)
        img_3d_itk = resize_3d_itk(
            crop_img, image_itk, size_3d_zyx, is_mask=False, start_zyx=(zmin, ymin, xmin)
        )
        mask_3d_itk = resize_3d_itk(
            crop_mask, mask_itk, size_3d_zyx, is_mask=True, start_zyx=(zmin, ymin, xmin)
        )
        img_3d = sitk.GetArrayFromImage(img_3d_itk)
        mask_3d = sitk.GetArrayFromImage(mask_3d_itk)
        img_3d = img_3d * (mask_3d > 0)
        final_img = sitk.GetImageFromArray(img_3d.astype(np.float32))
        final_img.CopyInformation(img_3d_itk)
        sitk.WriteImage(final_img, str(out_3d_img / f"{case_id}.nii.gz"))
        sitk.WriteImage(mask_3d_itk, str(out_3d_mask / f"{case_id}.nii.gz"))

        z, max_area = largest_roi_slice(mask)
        if max_area == 0:
            print(f"Skip 2D {case_id}: empty mask")
            continue
        box2 = bbox2d(mask[z])
        if box2 is None:
            print(f"Skip 2D {case_id}: empty middle slice")
            continue
        y0, y1, x0, x1 = box2
        mid_img = image[z, y0 : y1 + 1, x0 : x1 + 1]
        mid_mask = mask[z, y0 : y1 + 1, x0 : x1 + 1]
        mid_img = np.clip(mid_img * (mid_mask > 0), 0.0, 1.0)
        gray = (mid_img * 255).astype(np.uint8)
        roi = (mid_mask > 0).astype(np.uint8)
        resized_mid = np.asarray(
            Image.fromarray(gray).resize((size_2d_hw[1], size_2d_hw[0]), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        resized_mid_mask = np.asarray(
            Image.fromarray(roi).resize((size_2d_hw[1], size_2d_hw[0]), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
        resized_mid = resized_mid * (resized_mid_mask > 0)
        Image.fromarray(resized_mid).save(out_2d / f"{case_id}.png")

        print(f"Saved cropped ROI inputs: {case_id}")


if __name__ == "__main__":
    main()
