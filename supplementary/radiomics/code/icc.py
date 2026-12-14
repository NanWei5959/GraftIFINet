"""Calculate paired-reader ICC(2,1), analytic 95% CIs, and reliability flags."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import warnings

os.environ.setdefault("OUTDATED_IGNORE", "1")

import numpy as np
import pandas as pd
import pingouin as pg
import scipy

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pairs(reader1, reader2, ids_csv=None):
    tables = []
    for path in (reader1, reader2):
        frame = pd.read_csv(path, dtype={"ID": str})
        if "ID" not in frame or frame.ID.isna().any() or frame.ID.duplicated().any():
            raise ValueError("Missing or duplicate record IDs: " + str(path))
        frame = frame.set_index("ID")
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError("Missing or nonfinite features: " + str(path))
        tables.append(frame)
    a, b = tables
    if set(a.index) != set(b.index) or set(a.columns) != set(b.columns):
        raise ValueError("Readers must have identical record IDs and feature names")
    b = b.reindex(index=a.index, columns=a.columns)
    if ids_csv is not None:
        selected = pd.read_csv(ids_csv, dtype={"ID": str})
        if "ID" not in selected or selected.ID.isna().any() or selected.ID.duplicated().any():
            raise ValueError("ID subset must contain unique nonmissing IDs in an ID column")
        unknown = set(selected.ID) - set(a.index)
        if unknown:
            raise ValueError("Unknown subset IDs: " + repr(sorted(unknown)))
        a, b = a.loc[selected.ID.tolist()], b.loc[selected.ID.tolist()]
    if len(a) < 3:
        raise ValueError("At least three paired records are required")
    return a, b


def compute_feature_icc(x, y, threshold=0.75):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 3:
        raise ValueError("Expected two equal-length vectors with at least three records")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite feature values")
    ux, uy = len(np.unique(x)), len(np.unique(y))
    base = {
        "n_records": len(x),
        "reader1_n_unique": ux,
        "reader2_n_unique": uy,
        "ICC": np.nan,
        "CI95_lower": np.nan,
        "CI95_upper": np.nan,
        "status": "undefined_constant",
        "retained": False,
        "reason": "constant_in_at_least_one_reader",
        "numerical_warnings": "",
    }
    if min(ux, uy) <= 1:
        return base
    if np.array_equal(x, y):
        base.update(ICC=1.0, CI95_lower=1.0, CI95_upper=1.0, status="valid_perfect_agreement")
    else:
        # A shared affine transformation improves numerical stability without
        # changing ICC. The two readers are never standardized separately.
        paired = np.concatenate((x, y))
        paired = paired / np.max(np.abs(paired))
        paired = paired - np.mean(paired)
        paired = paired / np.max(np.abs(paired))
        data = pd.DataFrame(
            {
                "record": np.tile(np.arange(len(x)), 2),
                "reader": np.repeat(["reader1", "reader2"], len(x)),
                "value": paired,
            }
        )
        original_options = pg.options.copy()
        try:
            pg.options["round"] = None
            pg.options["round.column.CI95%"] = None
            pg.options["round.column.CI95"] = None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                statistics = pg.intraclass_corr(
                    data=data,
                    targets="record",
                    raters="reader",
                    ratings="value",
                    nan_policy="raise",
                )
        finally:
            pg.options.clear()
            pg.options.update(original_options)
        result = statistics[statistics.Type.isin(["ICC2", "ICC(A,1)"])]
        if len(result) != 1:
            raise RuntimeError("Cannot identify the absolute-agreement single-rater ICC")
        row = result.iloc[0]
        ci_column = "CI95%" if "CI95%" in result else "CI95"
        estimate, lower, upper = float(row.ICC), *map(float, row[ci_column])
        if not np.isfinite(estimate):
            raise RuntimeError("Nonfinite ICC estimate for a nonconstant feature")
        if estimate > 1.0 + 1e-10:
            raise RuntimeError("ICC exceeds 1 beyond numerical tolerance")
        base.update(
            ICC=estimate,
            CI95_lower=lower,
            CI95_upper=upper,
            status="valid",
            numerical_warnings=" | ".join(sorted({str(w.message) for w in caught})),
        )
        if not np.isfinite([lower, upper]).all() or lower > upper:
            base.update(status="undefined_ci", reason="confidence_interval_not_estimable")
            return base
    base["retained"] = bool(base["ICC"] >= threshold)
    base["reason"] = "ICC_at_or_above_threshold" if base["retained"] else "ICC_below_threshold"
    return base


def group_summary(table, keys):
    rows = []
    for name, frame in table.groupby(keys, sort=True):
        valid = frame.ICC.dropna()
        rows.append(
            {
                keys: name,
                "n_total": len(frame),
                "n_valid_ICC": len(valid),
                "n_undefined": int(frame.ICC.isna().sum()),
                "n_retained": int(frame.retained.sum()),
                "n_excluded": int((~frame.retained).sum()),
                "retained_percent_of_total": 100 * float(frame.retained.mean()),
                "ICC_median": float(valid.median()) if len(valid) else np.nan,
                "ICC_Q1": float(valid.quantile(0.25)) if len(valid) else np.nan,
                "ICC_Q3": float(valid.quantile(0.75)) if len(valid) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def save_csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.17g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader1", type=Path, default=ROOT.parents[2] / "clean_data/radiomics/reader1_all_features.csv")
    parser.add_argument("--reader2", type=Path, default=ROOT.parents[2] / "clean_data/radiomics/reader2_all_features.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT.parents[2] / "results/reproduction/icc")
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument(
        "--ids-csv", type=Path, required=True, help="Training records only, in a CSV with an ID column"
    )
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    a, b = load_pairs(args.reader1, args.reader2, args.ids_csv)
    dictionary_path = ROOT / "inputs" / "feature_dictionary.csv"
    if not dictionary_path.is_file():
        dictionary_path = ROOT / "feature_dictionary.csv"
    dictionary = pd.read_csv(dictionary_path).set_index("feature")
    if dictionary.index.has_duplicates or not set(a.columns).issubset(dictionary.index):
        raise ValueError("Feature dictionary is incomplete or duplicated")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, feature in enumerate(a.columns, 1):
        row = compute_feature_icc(a[feature].values, b[feature].values, args.threshold)
        family = dictionary.loc[feature, "family"]
        row.update(
            feature=feature,
            family=family,
            source="standard",
        )
        rows.append(row)
        if index % 200 == 0 or index == len(a.columns):
            print("ICC: %d/%d features" % (index, len(a.columns)), flush=True)
    result = pd.DataFrame(rows)
    columns = [
        "feature",
        "family",
        "source",
        "n_records",
        "ICC",
        "CI95_lower",
        "CI95_upper",
        "retained",
        "status",
        "reason",
        "reader1_n_unique",
        "reader2_n_unique",
        "numerical_warnings",
    ]
    result = result[columns]
    result["ICC_95CI_display"] = result.apply(
        lambda row: (
            "Not estimable (constant)"
            if pd.isna(row.ICC)
            else (
                "%.3f (95%% CI not estimable)" % row.ICC
                if row.status == "undefined_ci"
                else "%.3f (%.3f to %.3f)" % (row.ICC, row.CI95_lower, row.CI95_upper)
            )
        ),
        axis=1,
    )
    kept = result[result.retained].feature.tolist()
    save_csv(result, args.output_dir / "ICC_all_features.csv")
    save_csv(result[result.retained], args.output_dir / "ICC_retained_features.csv")
    save_csv(result[~result.retained], args.output_dir / "ICC_excluded_features.csv")
    save_csv(group_summary(result, "family"), args.output_dir / "ICC_summary_by_family.csv")
    save_csv(group_summary(result, "source"), args.output_dir / "ICC_summary_by_source.csv")
    save_csv(pd.DataFrame({"ID": a.index}), args.output_dir / "records_used.csv")
    save_csv(pd.DataFrame({"feature": kept}), args.output_dir / "retained_feature_names.csv")
    for reader, frame in ((1, a), (2, b)):
        save_csv(
            frame[kept].reset_index(), args.output_dir / ("reader%d_ICC_ge_threshold.csv" % reader)
        )
    valid = result.ICC.dropna()
    summary = {
        "created_at": datetime.now().isoformat(),
        "method": "ICC(2,1) / ICC(A,1)",
        "model": "two-way random effects, absolute agreement, single measurement",
        "CI_method": "analytic ANOVA/F-distribution 95% confidence intervals (Pingouin)",
        "n_paired_records": len(a),
        "n_readers": 2,
        "n_total_features": len(result),
        "n_valid_ICC": len(valid),
        "n_undefined_constant_features": int(result.ICC.isna().sum()),
        "n_undefined_ci_features": int(result.status.eq("undefined_ci").sum()),
        "n_retained": len(kept),
        "n_excluded": len(result) - len(kept),
        "retained_percent_of_all_features": 100 * len(kept) / len(result),
        "ICC_median": float(valid.median()),
        "ICC_Q1": float(valid.quantile(0.25)),
        "ICC_Q3": float(valid.quantile(0.75)),
        "ICC_min": float(valid.min()),
        "ICC_max": float(valid.max()),
        "threshold": args.threshold,
        "selection_rule": "Retain finite ICC >= threshold; not CI lower bound >= threshold",
        "n_features_with_CI_lower_at_or_above_threshold": int(
            (result.CI95_lower >= args.threshold).sum()
        ),
        "n_features_with_numerical_warnings": int(result.numerical_warnings.ne("").sum()),
        "negative_ICCs_clipped": False,
        "confidence_intervals_rounded_before_filtering": False,
        "python_version": sys.version,
        "versions": {
            "pingouin": pg.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "input_files": {Path(p).name: sha256(p) for p in (args.reader1, args.reader2, dictionary_path)},
        "script_sha256": sha256(__file__),
        "record_subset_csv": Path(args.ids_csv).name if args.ids_csv else None,
        "labels_or_predictions_used": False,
    }
    (args.output_dir / "ICC_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
