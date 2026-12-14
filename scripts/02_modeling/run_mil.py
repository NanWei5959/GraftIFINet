from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
import torch

from fungal_mil.cohorts import validate_split
from fungal_mil.metrics import BOOTSTRAP_N, BOOTSTRAP_SEED, cluster_bootstrap, evaluate, oof_cutoff
from fungal_mil.mil import MILConfig, fit_ensemble, predict_ensemble, repeated_holdouts

APPARENT = "Training/Support_Apparent"
VALIDATION = "Support_Validation_Only"
QUERY = "Test/Query"


def load_features(data_dir: Path, cfg_dict: dict, order: list[str]) -> dict[str, np.ndarray]:
    with np.load(data_dir / cfg_dict["mil16_npz"], allow_pickle=False) as z:
        idx = pd.Index(z["case_id"]).get_indexer(order)
        if (idx < 0).any():
            raise ValueError("Missing case_id in MIL16 feature file.")
        mil16 = z["embeddings"][idx]
        slot = z["largest_slot"][idx]
        feat_2d = mil16[np.arange(len(order)), slot]
    df3d = pd.read_csv(data_dir / cfg_dict["features_3d_csv"], dtype={"case_id": str}).set_index("case_id")
    feat_3d = df3d.loc[order].to_numpy(dtype=np.float32)
    return {"2D": feat_2d, "MIL16": mil16, "3D": feat_3d}


def run(config_path: Path, data_dir: Path, out_dir: Path, device: torch.device) -> None:
    cfg_dict = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = MILConfig(
        rounds=cfg_dict["rounds"],
        validation_quota=tuple(cfg_dict["validation_quota"]),
        split_seed=cfg_dict["split_seed"],
        initial_seed=cfg_dict["initial_seed"],
        learning_rate=cfg_dict["learning_rate"],
        weight_decay=cfg_dict["weight_decay"],
        max_epochs=cfg_dict["max_epochs"],
        patience=cfg_dict["patience"],
        attention_components=cfg_dict["attention_components"],
        attention_hidden=cfg_dict["attention_hidden"],
        feature_dropout=cfg_dict["feature_dropout"],
    )
    split = pd.read_csv(data_dir / cfg_dict["split_csv"], dtype={"case_id": str}).sort_values("case_id")
    validate_split(split.set_index("case_id"))
    support = split.loc[split["set"].eq("support")].reset_index(drop=True)
    query = split.loc[split["set"].eq("query")].reset_index(drop=True)
    splits, audit = repeated_holdouts(support, cfg)
    features = load_features(data_dir, cfg_dict, [*support["case_id"], *query["case_id"]])
    n_sup = len(support)

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(out_dir / "dl_inner_partitions.csv", index=False)

    dev, run_dfs, val_dfs = {}, [], []
    for name in cfg_dict["models"]:
        stats, val_scores, counts, ckpts, runs, heldout = fit_ensemble(features[name][:n_sup], support, splits, cfg, device)
        cutoff, j = oof_cutoff(support["label"], val_scores)
        ckpt_path = ckpt_dir / f"{name}_ResNet34_LR003.joblib"
        joblib.dump({"config": asdict(cfg), "threshold": cutoff, "checkpoints": ckpts}, ckpt_path, compress=3)
        dev[name] = (stats, val_scores, counts, cutoff, j, ckpt_path)
        run_dfs.append(runs.assign(Model=name))
        val_dfs.append(heldout.assign(Model=name))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sup_draws, qry_draws = cluster_bootstrap(support, rng), cluster_bootstrap(query, rng)
    summary_rows, perf_rows, pred_rows = [], [], []
    for name, (stats, val_scores, counts, cutoff, j, ckpt_path) in dev.items():
        ckpts = joblib.load(ckpt_path)["checkpoints"]
        app_scores, _ = predict_ensemble(features[name][:n_sup], ckpts, cfg, device)
        qry_scores, _ = predict_ensemble(features[name][n_sup:], ckpts, cfg, device)
        row = {"Model": name, "Threshold": cutoff, "Support_Youden_J": j, **stats}
        for grp, frame, scores, draws in (
            (APPARENT, support, app_scores, sup_draws),
            (VALIDATION, support, val_scores, sup_draws),
            (QUERY, query, qry_scores, qry_draws),
        ):
            pred = frame[["case_id", "patient_group", "label"]].assign(
                Model=name, Group=grp, score=scores, threshold=cutoff,
                prediction=(scores >= cutoff).astype(int),
                prediction_rounds=counts if grp == VALIDATION else cfg.rounds,
            )
            pred_rows.append(pred)
            m = evaluate(pred, cutoff, draws)
            perf_rows.append({"Model": name, "Group": grp, **m})
            if grp == APPARENT:
                row.update({f"Support_apparent_{k}": m[k] for k in ("AUC", "AUC_L95", "AUC_U95")})
            elif grp == QUERY:
                row.update({f"Query_{k}": v for k, v in m.items() if k != "Threshold"})
        summary_rows.append(row)

    pd.concat(run_dfs, ignore_index=True).to_csv(out_dir / "dl_validation_runs.csv", index=False)
    pd.concat(val_dfs, ignore_index=True).to_csv(out_dir / "dl_validation_predictions_by_round.csv", index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(out_dir / "dl_fixed_lr_predictions.csv", index=False)
    pd.DataFrame(perf_rows).to_csv(out_dir / "dl_fixed_lr_performance.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "dl_fixed_lr_summary.csv", index=False)
    (out_dir / "dl_fixed_lr_locked.json").write_text(json.dumps({
        "configuration": asdict(cfg), "device": str(device), "models": cfg_dict["models"],
        "cutoffs": {m: v[3] for m, v in dev.items()}, "bootstrap_n": BOOTSTRAP_N, "bootstrap_seed": BOOTSTRAP_SEED,
    }, indent=2) + "\n", encoding="utf-8")
    print(summary[["Model", "Support_apparent_AUC", "Validation_mean_AUC", "Threshold", "Query_AUC", "Query_MCC", "Query_ACC"]].round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs/mil.json")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT.parent / "clean_data")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT.parent / "results/reproduction/deep_learning")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(a.config, a.data_dir, a.output_dir, torch.device(a.device))
