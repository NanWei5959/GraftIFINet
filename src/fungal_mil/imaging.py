"""Shared preprocessing for ResNet34 slice embeddings and activation maps."""

from pathlib import Path

import numpy as np
from PIL import Image
import SimpleITK as sitk
import torch

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def read_pair(image_path: Path, mask_path: Path) -> tuple[np.ndarray, np.ndarray]:
    image, mask = (sitk.ReadImage(str(path)) for path in (image_path, mask_path))
    if image.GetDimension() != 3 or not image.IsSameImageGeometryAs(mask):
        raise ValueError(f"Expected matching 3D image and mask: {image_path.name}")
    return sitk.GetArrayFromImage(image).astype(np.float32), sitk.GetArrayFromImage(mask) > 0


def crop_slice(img: np.ndarray, mask: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    y, x = np.where(mask > 0)
    if not y.size:
        raise ValueError("Selected slice has an empty liver mask.")
    box = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]
    roi = (mask[box] > 0).astype(np.uint8)
    gray = (np.clip(img[box] * roi, 0, 1) * 255).astype(np.uint8)
    out = Image.fromarray(gray).resize((224, 224), Image.Resampling.BILINEAR)
    resized = Image.fromarray(roi).resize((224, 224), Image.Resampling.NEAREST)
    inside = np.asarray(resized) > 0
    values = np.asarray(out, dtype=np.float32) / 255.0 * inside
    tensor = torch.from_numpy(values)[None, None].repeat(1, 3, 1, 1)
    return (tensor - MEAN) / STD, inside


def select_16_slices(areas: np.ndarray) -> tuple[np.ndarray, int]:
    """Preserve eight study anchors and fill the largest gaps in axial space."""
    if np.count_nonzero(areas > 0) < 16:
        raise ValueError("Fewer than 16 nonempty axial slices.")
    largest = int(areas.argmax())
    pool = np.flatnonzero(areas >= 0.10 * areas[largest])
    if len(pool) < 8:
        pool = np.flatnonzero(areas > 0)
    middle = []
    remaining = pool[1:-1]
    for target in np.linspace(pool[0], pool[-1], 8)[1:-1]:
        i = np.abs(remaining - target).argmin()
        middle.append(remaining[i])
        remaining = np.delete(remaining, i)
    if largest not in (pool[0], *middle, pool[-1]):
        middle[np.abs(np.asarray(middle) - largest).argmin()] = largest
    chosen = [pool[0], *middle, pool[-1]]
    if len(pool) < 16:
        pool = np.flatnonzero(areas > 0)
    while len(chosen) < 16:
        remaining = pool[~np.isin(pool, chosen)]
        distance = np.abs(remaining[:, None] - np.asarray(chosen)).min(axis=1)
        chosen.append(remaining[distance.argmax()])
    z = np.sort(chosen)
    return z, int(np.searchsorted(z, largest))
