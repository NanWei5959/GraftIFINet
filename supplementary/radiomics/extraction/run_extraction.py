"""Extract paired-reader standard IBSI radiomics with PyRadiomics on clipped HU CT volumes.

Default: both readers, all cases, four CPU processes. Input volumes are expected to be
1 x 1 x 1 mm^3 isotropic portal venous phase CT volumes in native Hounsfield units (HU).
Prior to feature extraction, intensities are clipped to [-100, 200] HU (soft-tissue window:
width 300 HU, level 50 HU) in native Hounsfield units. Successful per-case JSON caches are resumable.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
import traceback

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml
import radiomics
from radiomics import featureextractor

ROOT = Path(__file__).resolve().parent
STANDARD_FAMILIES = ("firstorder", "shape", "glcm", "glrlm", "glszm", "gldm", "ngtdm")


def natural_key(name):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(name))]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_stat(path):
    value = Path(path).stat()
    return {"path": str(Path(path).resolve()), "size": value.st_size, "mtime_ns": value.st_mtime_ns}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    os.replace(str(tmp), str(path))


def write_csv(frame, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(str(tmp), str(path))


def validate_geometry(image, mask):
    if image.GetDimension() != 3 or mask.GetDimension() != 3:
        raise ValueError("Only 3D images and masks are supported")
    if image.GetSize() != mask.GetSize():
        raise ValueError("Image and mask sizes differ")
    for method in ("GetSpacing", "GetOrigin", "GetDirection"):
        if not np.allclose(getattr(image, method)(), getattr(mask, method)(), rtol=0, atol=1e-4):
            raise ValueError("Image and mask geometry differs: " + method)


def extract_one(task):
    start = time.monotonic()
    output = Path(task["cache"])
    if output.exists():
        cached = json.loads(output.read_text(encoding="utf-8"))
        if cached.get("fingerprint") != task["fingerprint"]:
            raise ValueError(
                "Cached inputs/settings changed; select a fresh --output-dir: " + str(output)
            )
        return {"cache": str(output), "reader": task["reader"], "ID": task["ID"], "resumed": True}

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    image = sitk.ReadImage(task["image"])
    mask = sitk.ReadImage(task["mask"])
    validate_geometry(image, mask)
    raw_mask = sitk.GetArrayViewFromImage(mask)
    unique = np.unique(raw_mask)
    if not set(unique.tolist()).issubset({0, 1}):
        raise ValueError("Expected an unmodified binary 0/1 mask, found: " + repr(unique.tolist()))
    n_voxels = int(np.count_nonzero(raw_mask == 1))
    if n_voxels < 8:
        raise ValueError("Empty or too small ROI")
    raw_image = sitk.GetArrayViewFromImage(image)
    if not np.isfinite(raw_image).all():
        raise ValueError("Nonfinite input image intensities")
    raw_min, raw_max = float(raw_image.min()), float(raw_image.max())

    hu_min, hu_max = float(task["hu_min"]), float(task["hu_max"])
    clipped = sitk.Clamp(sitk.Cast(image, sitk.sitkFloat32), sitk.sitkFloat32, hu_min, hu_max)
    mask = sitk.Cast(mask, sitk.sitkUInt8)

    extractor = featureextractor.RadiomicsFeatureExtractor(task["settings"])
    extractor.settings["label"] = 1
    values = extractor.execute(clipped, mask)

    features = {}
    diagnostics = {}
    for key, value in values.items():
        if key.startswith("diagnostics_"):
            diagnostics[key] = str(value)
            continue
        array = np.asarray(value)
        if array.size != 1:
            raise ValueError("Unexpected nonscalar feature " + key)
        features[key] = float(array.reshape(-1)[0])

    invalid = [key for key, value in features.items() if not np.isfinite(value)]
    if invalid:
        raise ValueError("Nonfinite features (no imputation applied): " + repr(invalid))

    clipped_arr = sitk.GetArrayViewFromImage(clipped)
    roi_values = clipped_arr[raw_mask == 1]
    qc = {
        "ID": task["ID"],
        "reader": task["reader"],
        "image_path": task["image"],
        "mask_path": task["mask"],
        "raw_size_xyz": list(image.GetSize()),
        "raw_spacing_xyz": list(image.GetSpacing()),
        "raw_image_min_hu": raw_min,
        "raw_image_max_hu": raw_max,
        "hu_clip_range": [hu_min, hu_max],
        "raw_mask_voxels": n_voxels,
        "clipped_roi_min_hu": float(roi_values.min()),
        "clipped_roi_max_hu": float(roi_values.max()),
        "n_features": len(features),
        "elapsed_seconds": round(time.monotonic() - start, 3),
    }
    result = {
        "fingerprint": task["fingerprint"],
        "features": features,
        "qc": qc,
        "diagnostics": diagnostics,
    }
    write_json(output, result)
    return {
        "cache": str(output),
        "reader": task["reader"],
        "ID": task["ID"],
        "n_features": len(features),
        "seconds": qc["elapsed_seconds"],
        "resumed": False,
    }


def aggregate(tasks, output_dir):
    summaries = {}
    frames = {}
    canonical_columns = None
    feature_families = {}
    for reader in (1, 2):
        rows, quality = [], []
        for task in tasks:
            if task["reader"] != reader or not Path(task["cache"]).exists():
                continue
            item = json.loads(Path(task["cache"]).read_text(encoding="utf-8"))
            if item["fingerprint"] != task["fingerprint"]:
                raise ValueError("Refusing stale cached features")
            names = list(item["features"].keys())
            if canonical_columns is None:
                canonical_columns = names
            elif set(names) != set(canonical_columns):
                raise ValueError("Feature columns differ across readers/cases")
            rows.append(dict(ID=task["ID"], **item["features"]))
            quality.append(item["qc"])
        if not rows:
            continue
        dest = output_dir / ("reader%d" % reader)
        dest.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(rows)[["ID"] + canonical_columns]
        if frame.ID.duplicated().any():
            raise ValueError("Duplicate case ID")
        write_csv(frame, dest / "rad_features.csv")
        write_csv(pd.DataFrame(quality), dest / "extraction_qc.csv")
        frames[reader] = frame
        summaries[str(reader)] = {
            "n_records": len(frame),
            "n_features": len(canonical_columns),
            "nonfinite_values": int((~np.isfinite(frame.iloc[:, 1:].values)).sum()),
        }
    if canonical_columns:
        family_list = [
            next(f for f in STANDARD_FAMILIES if "_" + f + "_" in key)
            for key in canonical_columns
        ]
        feature_families = dict(Counter(family_list))
        write_csv(
            pd.DataFrame({"feature": canonical_columns, "family": family_list}),
            output_dir / "feature_dictionary.csv",
        )
    summary = {
        "reader_summaries": summaries,
        "feature_family_counts": feature_families,
        "n_expected_tasks": len(tasks),
        "n_completed_tasks": sum(v["n_records"] for v in summaries.values()),
        "identical_feature_columns": True if len(frames) == 2 else None,
    }
    if len(frames) == 2:
        a = frames[1].set_index("ID")
        b = frames[2].set_index("ID")
        shared = [case for case in a.index if case in b.index]
        summary["n_paired_records"] = len(shared)
        summary["identical_case_order"] = a.index.equals(b.index)
        if shared:
            summary["n_exactly_identical_feature_rows"] = int(
                np.all(a.loc[shared].values == b.loc[shared].values, axis=1).sum()
            )
    write_json(output_dir / "extraction_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, help="Optional directory containing images, masks_1, masks_2.")
    parser.add_argument("--output-dir", type=Path, default=ROOT.parents[3] / "results/reproduction/extracted")
    parser.add_argument(
        "--settings",
        type=Path,
        default=ROOT / "settings" / "pyradiomics_manuscript.yaml",
    )
    parser.add_argument("--hu-min", type=float, default=-100.0)
    parser.add_argument("--hu-max", type=float, default=200.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--case-ids", nargs="+")
    args = parser.parse_args()
    if args.hu_min >= args.hu_max:
        raise ValueError("--hu-min must be strictly less than --hu-max")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = ROOT.parents[3] / "clean_data"
    images = args.input_root / "images" if args.input_root else data / "resampled/images"
    masks = args.input_root if args.input_root else data / "segmentations"
    names = [
        {f.name for f in folder.glob("*.nii.gz")}
        for folder in (images, masks / "masks_1", masks / "masks_2")
    ]
    if args.input_root:
        selected = names[0]
        if not selected or not names[0] == names[1] == names[2]:
            raise ValueError("Each image must have a same-name ROI from both readers")
    else:
        # The resampling directory can include scans excluded before modeling.
        cohort = pd.read_csv(data / "splits/patient_split.csv", dtype=str, usecols=["case_id"])
        selected = {cid + ".nii.gz" for cid in cohort.case_id}
        if not selected or len(selected) != len(cohort) or not all(selected <= group for group in names):
            raise ValueError("Each unique study record requires a CT and two matching masks.")
    if args.case_ids:
        subset = {v if v.endswith(".nii.gz") else v + ".nii.gz" for v in args.case_ids}
        if not subset.issubset(selected):
            raise ValueError("Unknown case ID")
        selected = subset
    ids = sorted(selected, key=natural_key)
    code_hashes = {p.name: sha256(p) for p in [Path(__file__), args.settings]}
    tasks = []
    for case in ids:
        for reader in (1, 2):
            image = images / case
            mask = masks / ("masks_%d" % reader) / case
            fingerprint = {
                "image": file_stat(image),
                "mask": file_stat(mask),
                "hu_clip": [args.hu_min, args.hu_max],
                "code_hashes": code_hashes,
            }
            tasks.append(
                {
                    "ID": case,
                    "reader": reader,
                    "image": str(image),
                    "mask": str(mask),
                    "settings": str(args.settings),
                    "hu_min": args.hu_min,
                    "hu_max": args.hu_max,
                    "fingerprint": fingerprint,
                    "cache": str(
                        args.output_dir
                        / "case_cache"
                        / ("reader%d" % reader)
                        / (case[:-7] + ".json")
                    ),
                }
            )
    import pywt
    import scipy

    manifest = {
        "created_at": datetime.now().isoformat(),
        "python_version": sys.version,
        "pyradiomics_version": radiomics.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": scipy.__version__,
        "pywavelets_version": pywt.__version__,
        "sitk_version": sitk.Version_VersionString(),
        "hu_clip_range": [args.hu_min, args.hu_max],
        "code_hashes": code_hashes,
        "pyradiomics_settings": yaml.safe_load(args.settings.read_text(encoding="utf-8")),
        "note": (
            "Standard IBSI PyRadiomics features extracted directly on 1 x 1 x 1 mm^3 CT volumes "
            "clipped to [-100, 200] HU in native Hounsfield units. No labels, splits, feature "
            "selection, modeling, or ICC estimation used."
        ),
        "workers": args.workers,
        "tasks": tasks,
    }
    write_json(args.output_dir / "run_manifest.json", manifest)
    print(
        "Extracting %d matched records x 2 readers with %d workers (HU clip [%.1f, %.1f])"
        % (len(ids), args.workers, args.hu_min, args.hu_max),
        flush=True,
    )
    errors = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        mapping = {pool.submit(extract_one, task): task for task in tasks}
        for future in as_completed(mapping):
            task = mapping[future]
            done += 1
            try:
                result = future.result()
                print("[%d/%d] %s" % (done, len(tasks), json.dumps(result)), flush=True)
            except Exception as exc:
                error = {
                    "ID": task["ID"],
                    "reader": task["reader"],
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
                errors.append(error)
                print(
                    "[%d/%d] FAILED %s reader%d: %r"
                    % (done, len(tasks), task["ID"], task["reader"], exc),
                    flush=True,
                )
                write_json(args.output_dir / "errors.json", errors)
            if done % 10 == 0:
                aggregate(tasks, args.output_dir)
    summary = aggregate(tasks, args.output_dir)
    print(json.dumps(summary, indent=2), flush=True)
    if errors or summary["n_completed_tasks"] != len(tasks):
        raise SystemExit("Extraction incomplete; inspect errors.json and per-case caches")
    write_json(args.output_dir / "errors.json", [])
    print("COMPLETE: " + str(args.output_dir), flush=True)


if __name__ == "__main__":
    main()
