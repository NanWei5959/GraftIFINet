"""Evaluate inter-reader 3D Dice on paired native-grid binary liver masks."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
):
    os.environ.setdefault(key, "1")

import numpy as np
import pandas as pd
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parent


def natural_key(name):
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_geometry(a, b):
    if a.GetDimension() != 3 or b.GetDimension() != 3:
        raise ValueError("Expected 3D masks")
    if a.GetSize() != b.GetSize():
        raise ValueError("Mask dimensions differ")
    for key in ("GetSpacing", "GetOrigin", "GetDirection"):
        if not np.allclose(getattr(a, key)(), getattr(b, key)(), rtol=0, atol=1e-6):
            raise ValueError("Mask geometry differs: " + key)


def evaluate_images(a, b):
    check_geometry(a, b)
    counts = []
    for image in (a, b):
        array = sitk.GetArrayViewFromImage(image)
        if np.any((array != 0) & (array != 1)):
            raise ValueError("Expected unmodified binary masks containing only 0 and 1")
        count = int(np.count_nonzero(array))
        if count == 0:
            raise ValueError("Empty liver ROI; Dice is not assigned artificial agreement")
        counts.append(count)
    a_binary, b_binary = sitk.Cast(a, sitk.sitkUInt8), sitk.Cast(b, sitk.sitkUInt8)
    overlap = sitk.LabelOverlapMeasuresImageFilter()
    overlap.Execute(a_binary, b_binary)
    dice = float(overlap.GetDiceCoefficient(1))
    jaccard = float(overlap.GetJaccardCoefficient(1))
    intersection = int(
        np.count_nonzero(
            sitk.GetArrayViewFromImage(a_binary) & sitk.GetArrayViewFromImage(b_binary)
        )
    )
    count_dice = 2.0 * intersection / sum(counts)
    if not np.isfinite(dice) or not 0 <= dice <= 1 or abs(dice - count_dice) > 1e-12:
        raise RuntimeError("SimpleITK Dice disagrees with the voxel-count formula")
    voxel_mm3 = float(np.prod(a.GetSpacing()))
    return {
        "Dice": dice,
        "Jaccard": jaccard,
        "reader1_voxels": counts[0],
        "reader2_voxels": counts[1],
        "intersection_voxels": intersection,
        "reader1_volume_cm3": counts[0] * voxel_mm3 / 1000,
        "reader2_volume_cm3": counts[1] * voxel_mm3 / 1000,
        "size_xyz": " x ".join(map(str, a.GetSize())),
        "spacing_xyz_mm": " x ".join(map(str, a.GetSpacing())),
        "geometry_matched": True,
        "resampled_for_comparison": False,
    }


def evaluate_task(task):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    a, b = sitk.ReadImage(task["reader1_mask"]), sitk.ReadImage(task["reader2_mask"])
    result = evaluate_images(a, b)
    result.update(
        ID=task["ID"],
        reader1_mask=Path(task["reader1_mask"]).name,
        reader2_mask=Path(task["reader2_mask"]).name,
        reader1_sha256=sha256(task["reader1_mask"]),
        reader2_sha256=sha256(task["reader2_mask"]),
    )
    return result


def summarize(values, iterations, seed):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Expected at least two finite per-record Dice values")
    rng = np.random.RandomState(seed)
    sampled = values[rng.randint(0, len(values), size=(iterations, len(values)))]
    ci = np.percentile(sampled.mean(axis=1), [2.5, 97.5])
    return {
        "n_records": len(values),
        "mean_Dice": float(values.mean()),
        "SD_Dice": float(values.std(ddof=1)),
        "mean_Dice_CI95_lower": float(ci[0]),
        "mean_Dice_CI95_upper": float(ci[1]),
        "median_Dice": float(np.median(values)),
        "Q1_Dice": float(np.percentile(values, 25)),
        "Q3_Dice": float(np.percentile(values, 75)),
        "min_Dice": float(values.min()),
        "max_Dice": float(values.max()),
        "bootstrap_iterations": iterations,
        "bootstrap_seed": seed,
        "CI_method": "record-level paired nonparametric percentile bootstrap of mean Dice",
        "aggregation": "unweighted arithmetic mean of per-record 3D Dice",
        "patient_cluster_adjusted": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader1", type=Path, default=ROOT.parents[2] / "clean_data/segmentations/masks_1")
    parser.add_argument("--reader2", type=Path, default=ROOT.parents[2] / "clean_data/segmentations/masks_2")
    parser.add_argument("--output-dir", type=Path, default=ROOT.parents[2] / "results/reproduction/dice")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bootstrap-iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.workers < 1 or args.bootstrap_iterations < 1:
        parser.error("Workers and bootstrap iterations must be positive")
    files = [
        {p.name: p for p in folder.glob("*.nii.gz")} for folder in (args.reader1, args.reader2)
    ]
    if not files[0] or set(files[0]) != set(files[1]):
        raise ValueError("Both mask directories must have identical, nonempty record ID sets")
    names = sorted(files[0], key=natural_key)
    tasks = [
        {"ID": name, "reader1_mask": str(files[0][name]), "reader2_mask": str(files[1][name])}
        for name in names
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, errors = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate_task, task): task for task in tasks}
        for index, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                errors.append({"ID": task["ID"], "error": repr(exc)})
                print("FAILED %s: %r" % (task["ID"], exc), flush=True)
            if index % 5 == 0 or index == len(tasks):
                print("Dice: %d/%d paired records" % (index, len(tasks)), flush=True)
    (args.output_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    if errors or len(results) != len(tasks):
        raise RuntimeError(
            "Dice evaluation incomplete; inspect errors.json. No incomplete summary reported."
        )
    frame = pd.DataFrame(results).set_index("ID").loc[names].reset_index()
    columns = [
        "ID",
        "Dice",
        "Jaccard",
        "reader1_voxels",
        "reader2_voxels",
        "intersection_voxels",
        "reader1_volume_cm3",
        "reader2_volume_cm3",
        "size_xyz",
        "spacing_xyz_mm",
        "geometry_matched",
        "resampled_for_comparison",
        "reader1_mask",
        "reader2_mask",
        "reader1_sha256",
        "reader2_sha256",
    ]
    frame = frame[columns]
    frame.to_csv(
        args.output_dir / "Dice_per_record.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )
    summary = summarize(frame.Dice.values, args.bootstrap_iterations, args.seed)
    summary.update(
        created_at=datetime.now().isoformat(),
        method="3D foreground Dice, label=1",
        formula="2 * intersection_voxels / (reader1_voxels + reader2_voxels)",
        n_geometry_matched=int(frame.geometry_matched.sum()),
        n_failed=0,
        lowest_Dice_record=str(frame.loc[frame.Dice.idxmin(), "ID"]),
        highest_Dice_record=str(frame.loc[frame.Dice.idxmax(), "ID"]),
        secondary_size_weighted_pooled_Dice=float(
            2
            * frame.intersection_voxels.sum()
            / (frame.reader1_voxels.sum() + frame.reader2_voxels.sum())
        ),
        python_version=sys.version,
        versions={
            "SimpleITK": sitk.Version_VersionString(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        script_sha256=sha256(__file__),
        masks_modified=False,
    )
    (args.output_dir / "Dice_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    display = pd.DataFrame(
        [
            {
                key: summary[key]
                for key in (
                    "n_records",
                    "mean_Dice",
                    "SD_Dice",
                    "mean_Dice_CI95_lower",
                    "mean_Dice_CI95_upper",
                    "median_Dice",
                    "Q1_Dice",
                    "Q3_Dice",
                    "min_Dice",
                    "max_Dice",
                )
            }
        ]
    )
    display.to_csv(
        args.output_dir / "Dice_summary.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
