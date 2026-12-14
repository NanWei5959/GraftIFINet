"""Standard parametric empirical-Bayes ComBat fitted on training records only."""

from copy import deepcopy
from contextlib import redirect_stdout
import io
from importlib.metadata import version
import warnings

import numpy as np
import pandas as pd


class StandardComBat:
    """Apply frozen training-fitted ComBat parameters at inference."""

    def _validate(self, X, batch, fitted=False):
        if not isinstance(X, pd.DataFrame) or X.columns.duplicated().any():
            raise ValueError("Expected a DataFrame with unique feature columns")
        if fitted and X.columns.tolist() != self.feature_names_:
            raise ValueError("Feature columns and their order must match training")
        labels = pd.Series(np.asarray(batch)).reset_index(drop=True)
        if len(labels) != len(X) or labels.isna().any():
            raise ValueError("Each record needs a nonmissing scanner brand")
        values = X.to_numpy(dtype=np.float64, copy=True)
        if not len(X) or not np.isfinite(values).all():
            raise ValueError("ComBat requires nonempty finite feature values")
        return values, labels.astype(str).to_numpy()

    def fit(self, X, batch, record_ids=None):
        from neuroCombat import neuroCombat

        values, labels = self._validate(X, batch)
        if X.shape[1] < 2:
            raise ValueError("Empirical-Bayes ComBat requires multiple features")
        if record_ids is not None:
            ids = [str(v) for v in record_ids]
            if len(ids) != len(X) or len(set(ids)) != len(ids):
                raise ValueError("Expected unique training record IDs")
        counts = pd.Series(labels).value_counts().sort_index()
        if len(counts) < 2 or (counts < 2).any():
            raise ValueError("At least two training records per batch are required")
        residual_ss = np.zeros(X.shape[1], dtype=np.float64)
        for label in counts.index:
            subset = values[labels == label]
            residual_ss += ((subset - subset.mean(axis=0)) ** 2).sum(axis=0)
        if (residual_ss <= 0).any():
            names = X.columns[residual_ss <= 0].tolist()
            raise ValueError("Zero within-batch training variance: " + repr(names))

        self.feature_names_ = X.columns.tolist()
        self.training_n_records_ = len(X)
        self.training_batch_counts_ = {str(k): int(v) for k, v in counts.items()}
        self.neurocombat_version_ = version("neuroCombat")
        with redirect_stdout(io.StringIO()):
            result = neuroCombat(
                dat=values.T.copy(),
                covars=pd.DataFrame({"manufacturer": labels}),
                batch_col="manufacturer",
                categorical_cols=[],
                continuous_cols=[],
                eb=True,
                parametric=True,
                mean_only=False,
                ref_batch=None,
            )
        self.estimates_ = deepcopy(result["estimates"])
        for key in ("var.pooled", "stand.mean", "mod.mean", "gamma.star", "delta.star"):
            if not np.isfinite(np.asarray(self.estimates_[key], dtype=float)).all():
                raise RuntimeError("Nonfinite ComBat estimate: " + key)
        if (self.estimates_["var.pooled"] <= 0).any() or (self.estimates_["delta.star"] <= 0).any():
            raise RuntimeError("ComBat estimated a nonpositive variance")
        if not np.allclose(self.estimates_["mod.mean"], 0, rtol=0, atol=0):
            raise RuntimeError("Unexpected biological covariates in batch-only model")
        self.estimates_["stand.mean"] = np.asarray(self.estimates_["stand.mean"], dtype=np.float64)[:, :1].copy()
        self.estimates_["mod.mean"] = np.asarray(self.estimates_["mod.mean"], dtype=np.float64)[:, :1].copy()
        applied = self.transform(X, labels).to_numpy()
        reference = np.asarray(result["data"], dtype=float).T
        if not np.isfinite(reference).all():
            raise RuntimeError("Nonfinite harmonized training values")
        np.testing.assert_allclose(applied, reference, rtol=1e-10, atol=1e-10)
        self.training_reference_max_abs_error_ = float(np.max(np.abs(applied - reference)))
        return self

    def subset_features(self, selected):
        if not hasattr(self, "estimates_"):
            raise RuntimeError("ComBat has not been fitted")
        names = list(selected)
        idx = [self.feature_names_.index(name) for name in names]
        cloned = deepcopy(self)
        cloned.feature_names_ = names
        est = cloned.estimates_
        est["gamma_hat"] = np.asarray(est["gamma_hat"], dtype=np.float64)[:, idx].copy()
        est["delta_hat"] = [np.asarray(row, dtype=np.float64)[idx].tolist() for row in est["delta_hat"]]
        est["var.pooled"] = np.asarray(est["var.pooled"], dtype=np.float64)[idx, :].copy()
        est["stand.mean"] = np.asarray(est["stand.mean"], dtype=np.float64)[idx, :1].copy()
        est["mod.mean"] = np.asarray(est["mod.mean"], dtype=np.float64)[idx, :1].copy()
        est["gamma.star"] = np.asarray(est["gamma.star"], dtype=np.float64)[:, idx].copy()
        est["delta.star"] = np.asarray(est["delta.star"], dtype=np.float64)[:, idx].copy()
        return cloned

    def transform(self, X, batch):
        if not hasattr(self, "estimates_"):
            raise RuntimeError("ComBat has not been fitted")
        values, labels = self._validate(X, batch, fitted=True)
        unknown = sorted(set(labels) - set(self.training_batch_counts_))
        if unknown:
            raise ValueError("Unseen scanner brands cannot use frozen estimates: " + repr(unknown))
        try:
            from neuroCombat import neuroCombatFromTraining

            with redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"neuroCombat.*")
                result = neuroCombatFromTraining(
                    dat=values.T.copy(),
                    batch=labels,
                    estimates=self.estimates_,
                )
            transformed = np.asarray(result["data"], dtype=np.float64).T
        except ImportError:
            est = self.estimates_
            old_levels = np.asarray(est["batches"], dtype=str)
            wh = [int(np.where(old_levels == label)[0][0]) for label in labels]
            var_pooled = np.asarray(est["var.pooled"], dtype=np.float64)
            stand_mean = (
                np.asarray(est["stand.mean"], dtype=np.float64)[:, 0]
                + np.asarray(est["mod.mean"], dtype=np.float64).mean(axis=1)
            )[:, None]
            gamma = np.asarray(est["gamma.star"], dtype=np.float64)[wh, :].T
            delta = np.asarray(est["delta.star"], dtype=np.float64)[wh, :].T
            standardized = (values.T - stand_mean) / np.sqrt(var_pooled)
            harmonized = ((standardized - gamma) / np.sqrt(delta)) * np.sqrt(var_pooled) + stand_mean
            transformed = harmonized.T
        if transformed.shape != values.shape or not np.isfinite(transformed).all():
            raise RuntimeError("Invalid frozen ComBat transformation")
        return pd.DataFrame(transformed, index=X.index, columns=X.columns)

    def summary(self):
        return pd.DataFrame(
            [
                {
                    "batch": name,
                    "n_train": n,
                    "empirical_bayes": True,
                    "parametric": True,
                    "mean_only": False,
                }
                for name, n in self.training_batch_counts_.items()
            ]
        )
