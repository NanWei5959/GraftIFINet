"""Validate patient boundaries before fitting any classifiers."""

import pandas as pd


def validate_split(records: pd.DataFrame, folds: pd.DataFrame | None = None) -> None:
    """Expect case_id as the index in both tables, including any repeated visits."""
    keys = ["patient_group", "label"]
    if not records.index.is_unique or records.index.hasnans or records[keys + ["set"]].isna().any().any():
        raise ValueError("Missing or duplicate cohort identifiers, outcomes or assignments.")
    if set(records["set"]) != {"support", "query"} or not records["label"].isin([0, 1]).all():
        raise ValueError("Expected support/query cohorts and binary labels.")
    if records.groupby("patient_group")["set"].nunique().gt(1).any():
        raise ValueError("A patient is in both cohorts.")
    if folds is None:
        return
    train = records.loc[records["set"].eq("support")]
    if not folds.index.is_unique or set(folds.index) != set(train.index):
        raise ValueError("Each training record must appear exactly once in the fold file.")
    if not folds[keys].equals(train.loc[folds.index, keys]):
        raise ValueError("Patient groups or labels differ between the split and fold files.")
    if set(folds["fold"]) != set(range(1, 6)) or folds.groupby("patient_group")["fold"].nunique().gt(1).any():
        raise ValueError("Expected five patient-disjoint training folds.")
    if folds.groupby("fold")["label"].nunique().ne(2).any():
        raise ValueError("Each validation fold must contain both classes.")
