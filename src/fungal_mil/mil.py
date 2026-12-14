from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn


@dataclass(frozen=True)
class MILConfig:
    rounds: int = 20
    validation_quota: tuple[int, int] = (6, 4)
    split_seed: int = 41
    initial_seed: int = 41
    learning_rate: float = 0.003
    weight_decay: float = 0.001
    max_epochs: int = 300
    patience: int = 30
    attention_components: int = 16
    attention_hidden: int = 8
    feature_dropout: float = 0.0


class GatedMILClassifier(nn.Module):
    def __init__(self, dim: int, mil: bool, cfg: MILConfig):
        super().__init__()
        self.dropout = nn.Dropout(cfg.feature_dropout)
        self.linear = nn.Linear(dim, 2)
        if mil:
            self.v = nn.Linear(cfg.attention_components, cfg.attention_hidden)
            self.u = nn.Linear(cfg.attention_components, cfg.attention_hidden)
            self.a = nn.Linear(cfg.attention_hidden, 1, bias=False)

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None):
        weights = None
        if z is not None:
            gates = torch.tanh(self.v(z)) * torch.sigmoid(self.u(z))
            weights = self.a(gates).squeeze(-1).softmax(dim=1)
            x = torch.sum(weights.unsqueeze(-1) * x, dim=1)
        return self.linear(self.dropout(x)), weights


def repeated_holdouts(records: pd.DataFrame, cfg: MILConfig):
    patients = records[["patient_group", "label"]].drop_duplicates().sort_values("patient_group").reset_index(drop=True)
    if not patients["patient_group"].is_unique:
        raise ValueError("Conflicting labels within patient_group.")
    rng = np.random.default_rng(cfg.split_seed)
    visits = np.zeros(len(patients), dtype=int)
    partitions, audit = [], []
    for i in range(cfg.rounds):
        selected = []
        for label, count in enumerate(cfg.validation_quota):
            pool = np.flatnonzero(patients["label"].eq(label))
            if not 0 < count < len(pool):
                raise ValueError(f"Invalid validation quota for class {label}.")
            selected.extend(pool[np.lexsort((rng.random(len(pool)), visits[pool]))[:count]])
        visits[selected] += 1
        val = records["patient_group"].isin(patients.iloc[selected]["patient_group"]).to_numpy()
        seed = cfg.initial_seed + i
        partitions.append((i + 1, seed, ~val, val))
        audit.append(
            records[["case_id", "patient_group", "label"]].assign(
                Round=i + 1, Seed=seed, Role=np.where(val, "validation", "fit")
            )
        )
    if (visits < 1).any() or any(np.ptp(visits[patients["label"].eq(k)]) > 1 for k in (0, 1)):
        raise ValueError("Unbalanced validation coverage.")
    return partitions, pd.concat(audit, ignore_index=True)


def _fit_preproc(raw: np.ndarray, seed: int, cfg: MILConfig, mil: bool):
    flat = raw.reshape(-1, raw.shape[-1])
    scaler = StandardScaler().fit(flat)
    pca = None
    if mil:
        pca = PCA(
            n_components=cfg.attention_components,
            whiten=True,
            svd_solver="randomized",
            random_state=seed,
        ).fit(scaler.transform(flat))
    return scaler, pca


def _to_tensors(raw: np.ndarray, scaler: StandardScaler, pca: PCA | None, device: torch.device):
    flat = scaler.transform(raw.reshape(-1, raw.shape[-1]))
    x = torch.as_tensor(flat.reshape(raw.shape), dtype=torch.float32, device=device)
    z = None if pca is None else torch.as_tensor(
        pca.transform(flat).reshape(*raw.shape[:2], pca.n_components_), dtype=torch.float32, device=device
    )
    return x, z


def train_one(x: np.ndarray, labels: np.ndarray, split, cfg: MILConfig, device: torch.device):
    round_id, seed, fit_mask, val_mask = split
    mil = x.ndim == 3
    scaler, pca = _fit_preproc(x[fit_mask], seed, cfg, mil)
    train_in = _to_tensors(x[fit_mask], scaler, pca, device)
    valid_in = _to_tensors(x[val_mask], scaler, pca, device)
    y_tr = torch.as_tensor(labels[fit_mask], dtype=torch.long, device=device)
    y_val = torch.as_tensor(labels[val_mask], dtype=torch.long, device=device)
    torch.manual_seed(seed)
    model = GatedMILClassifier(x.shape[-1], mil, cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    best_epoch, best_loss, state = 0, float("inf"), None
    history = []
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        tr_loss = criterion(model(*train_in)[0], y_tr)
        tr_loss.backward()
        opt.step()
        model.eval()
        with torch.inference_mode():
            val_loss = float(criterion(model(*valid_in)[0], y_val))
        history.append((epoch, float(tr_loss.detach()), val_loss))
        if val_loss < best_loss:
            best_epoch, best_loss = epoch, val_loss
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= cfg.patience:
            break
    if state is None:
        raise RuntimeError(f"Non-finite validation loss in round {round_id}.")
    model.load_state_dict(state)
    model.eval()
    with torch.inference_mode():
        val_prob = model(*valid_in)[0].softmax(dim=1)[:, 1].cpu().numpy()
    weights = {k: v.numpy() for k, v in state.items()}
    return weights, scaler, pca, best_epoch, best_loss, val_prob, history


def predict_one(x: np.ndarray, checkpoint: dict, cfg: MILConfig, device: torch.device):
    model = GatedMILClassifier(x.shape[-1], x.ndim == 3, cfg).to(device)
    model.load_state_dict({k: torch.as_tensor(v) for k, v in checkpoint["weights"].items()})
    model.eval()
    with torch.inference_mode():
        logits, attn = model(*_to_tensors(x, checkpoint["scaler"], checkpoint["attention_pca"], device))
        prob = logits.softmax(dim=1)[:, 1].cpu().numpy()
        return prob, None if attn is None else attn.cpu().numpy()


def fit_ensemble(x: np.ndarray, support: pd.DataFrame, splits, cfg: MILConfig, device: torch.device):
    y = support["label"].to_numpy()
    matrix = np.full((len(support), cfg.rounds), np.nan)
    checkpoints, runs, heldout = [], [], []
    for split in splits:
        r, seed, fit_mask, val_mask = split
        state, scaler, pca, epoch, loss, prob, history = train_one(x, y, split, cfg, device)
        matrix[val_mask, r - 1] = prob
        checkpoints.append({"round": r, "seed": seed, "epoch": epoch, "weights": state, "scaler": scaler, "attention_pca": pca})
        runs.append({
            "Round": r,
            "Seed": seed,
            "Best_epoch": epoch,
            "Stopped_epoch": history[-1][0],
            "Validation_loss": loss,
            "Validation_AUC": float(roc_auc_score(y[val_mask], prob)),
            "Fit_records": int(fit_mask.sum()),
            "Validation_records": int(val_mask.sum()),
        })
        heldout.append(support.loc[val_mask, ["case_id", "patient_group", "label"]].assign(Round=r, score=prob.astype(float)))
    counts = np.isfinite(matrix).sum(axis=1)
    if (counts == 0).any():
        raise ValueError("Missing validation prediction for a support record.")
    val_scores = np.nanmean(matrix, axis=1)
    run_df = pd.DataFrame(runs)
    stats = {
        "Validation_mean_AUC": float(run_df["Validation_AUC"].mean()),
        "Validation_SD_AUC": float(run_df["Validation_AUC"].std(ddof=1)),
        "Validation_mean_loss": float(run_df["Validation_loss"].mean()),
        "Support_pooled_validation_AUC": float(roc_auc_score(y, val_scores)),
    }
    return stats, val_scores, counts, checkpoints, run_df, pd.concat(heldout, ignore_index=True)


def predict_ensemble(x: np.ndarray, checkpoints: list[dict], cfg: MILConfig, device: torch.device):
    outputs = [predict_one(x, ck, cfg, device) for ck in checkpoints]
    probs = np.mean([p for p, _ in outputs], axis=0, dtype=np.float64)
    attn = None if outputs[0][1] is None else np.mean([w for _, w in outputs], axis=0, dtype=np.float64)
    return probs, attn
