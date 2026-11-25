"""
Fingerprint predictor model for M3 Tier 2b.

Multi-output Ridge regression on selected Morgan fingerprint bits.
Supports per-bit thresholding for binary predictions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge
import joblib


@dataclass
class FPModelConfig:
    """Configuration for fingerprint predictor."""
    alpha: float = 1.0
    train_bits: int = 512
    min_bit_freq: float = 0.01
    max_bit_freq: float = 0.99
    min_precision: float = 0.5
    solver: str = "sparse_cg"
    max_iter: int = 1000
    tol: float = 1e-4


@dataclass
class FPModelArtifact:
    """Saved model artifact with metadata."""
    model: Ridge
    bit_indices: np.ndarray
    thresholds: np.ndarray
    config: FPModelConfig
    feature_dim: int
    n_train_samples: int
    key_set_hash: str
    config_hash: str
    library_versions: dict


class FPPredictor:
    """
    Multi-output Ridge predictor for Morgan fingerprint bits.

    Trains on selected bits (most frequent non-degenerate), predicts probabilities
    for all 2048 bits (selected bits get predictions, others zero).
    """

    def __init__(self, config: Optional[FPModelConfig] = None):
        self.config = config or FPModelConfig()
        self.model: Optional[Ridge] = None
        self.bit_indices: Optional[np.ndarray] = None
        self.thresholds: Optional[np.ndarray] = None
        self.feature_dim: Optional[int] = None
        self._is_fitted = False

    def select_bits(self, Y: np.ndarray) -> np.ndarray:
        """
        Select most frequent bits with frequency in [min_bit_freq, max_bit_freq].

        Args:
            Y: Binary matrix (n_samples, n_bits) of Morgan fingerprints

        Returns:
            Indices of selected bits (length train_bits)
        """
        n_samples, n_bits = Y.shape
        freqs = Y.mean(axis=0)
        mask = (freqs >= self.config.min_bit_freq) & (freqs <= self.config.max_bit_freq)
        candidates = np.where(mask)[0]

        if len(candidates) == 0:
            raise ValueError("No bits in frequency range")

        # Sort by frequency (descending) and take top train_bits
        cand_freqs = freqs[candidates]
        order = np.argsort(cand_freqs)[::-1]
        selected = candidates[order[:self.config.train_bits]]

        if len(selected) < self.config.train_bits:
            # Pad with remaining candidates if not enough
            pass

        self.bit_indices = selected
        return selected

    def fit(self, X: sparse.csr_array, Y: np.ndarray,
            sample_weight: Optional[np.ndarray] = None) -> "FPPredictor":
        """
        Fit multi-output Ridge on selected bits.

        Args:
            X: Sparse feature matrix (n_samples, feature_dim)
            Y: Binary fingerprint matrix (n_samples, 2048)
            sample_weight: Optional per-sample weights
        """
        X = sparse.csr_array(X, dtype=np.float32)
        n_samples, feature_dim = X.shape
        self.feature_dim = feature_dim

        # Select bits to predict
        self.select_bits(Y)
        Y_sel = Y[:, self.bit_indices].astype(np.float32)

        # Fit Ridge for each selected bit (using multi-output Ridge)
        self.model = Ridge(
            alpha=self.config.alpha,
            solver=self.config.solver,
            max_iter=self.config.max_iter,
            tol=self.config.tol,
            random_state=42
        )

        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=np.float32)
            if len(sample_weight) != n_samples:
                raise ValueError("sample_weight length mismatch")

        # Multi-output Ridge in sklearn handles 2D Y
        self.model.fit(X, Y_sel, sample_weight=sample_weight)
        self._is_fitted = True

        # Compute per-bit thresholds on training predictions
        train_preds = self.model.predict(X)
        self.thresholds = self._compute_thresholds(Y_sel, train_preds)

        return self

    def _compute_thresholds(self, Y_true: np.ndarray, Y_pred: np.ndarray) -> np.ndarray:
        """Compute per-bit thresholds maximizing F1 s.t. precision >= min_precision."""
        n_bits = Y_true.shape[1]
        thresholds = np.full(n_bits, 0.5, dtype=np.float32)

        for i in range(n_bits):
            y_true = Y_true[:, i]
            y_pred = Y_pred[:, i]

            # Search threshold from high to low precision
            best_thresh = 0.5
            best_f1 = 0.0

            for thresh in np.linspace(0.99, 0.01, 99):
                y_hat = (y_pred >= thresh).astype(np.int32)
                tp = np.sum((y_hat == 1) & (y_true == 1))
                fp = np.sum((y_hat == 1) & (y_true == 0))
                fn = np.sum((y_hat == 0) & (y_true == 1))

                if tp + fp == 0:
                    continue
                prec = tp / (tp + fp)
                if prec < self.config.min_precision:
                    continue
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                if prec + rec > 0:
                    f1 = 2 * prec * rec / (prec + rec)
                    if f1 > best_f1:
                        best_f1 = f1
                        best_thresh = thresh

            thresholds[i] = best_thresh

        return thresholds

    def predict(self, X: sparse.csr_array) -> np.ndarray:
        """
        Predict probabilities for all 2048 bits.

        Returns:
            float32 array (n_samples, 2048) with predictions for selected bits,
            zeros for unselected bits. Values in [0, 1].
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted")

        X = sparse.csr_array(X, dtype=np.float32)
        if X.shape[1] != self.feature_dim:
            raise ValueError(f"Feature dim mismatch: {X.shape[1]} vs {self.feature_dim}")

        n_samples = X.shape[0]
        preds_sel = self.model.predict(X)

        # Clip to [0, 1]
        preds_sel = np.clip(preds_sel, 0.0, 1.0)

        # Expand to full 2048 bits
        full_preds = np.zeros((n_samples, 2048), dtype=np.float32)
        full_preds[:, self.bit_indices] = preds_sel

        return full_preds

    def predict_bits(self, X: sparse.csr_array) -> np.ndarray:
        """
        Predict binary fingerprint bits using learned thresholds.

        Returns:
            uint8 array (n_samples, 2048) with 0/1 predictions.
        """
        probs = self.predict(X)
        n_samples = probs.shape[0]
        bits = np.zeros((n_samples, 2048), dtype=np.uint8)

        for i, idx in enumerate(self.bit_indices):
            thresh = self.thresholds[i]
            bits[:, idx] = (probs[:, idx] >= thresh).astype(np.uint8)

        return bits

    def save(self, path: str, metadata: Optional[dict] = None) -> None:
        """Save model artifact with metadata."""
        if not self._is_fitted:
            raise RuntimeError("Cannot save unfitted model")

        Path(path).parent.mkdir(parents=True, exist_ok=True)

        artifact = FPModelArtifact(
            model=self.model,
            bit_indices=self.bit_indices,
            thresholds=self.thresholds,
            config=self.config,
            feature_dim=self.feature_dim,
            n_train_samples=metadata.get("n_train_samples", 0) if metadata else 0,
            key_set_hash=metadata.get("key_set_hash", "") if metadata else "",
            config_hash=metadata.get("config_hash", "") if metadata else "",
            library_versions=metadata.get("library_versions", {}) if metadata else {},
        )
        joblib.dump(artifact, path)

    @classmethod
    def load(cls, path: str) -> "FPPredictor":
        """Load model artifact."""
        artifact: FPModelArtifact = joblib.load(path)
        predictor = cls(config=artifact.config)
        predictor.model = artifact.model
        predictor.bit_indices = artifact.bit_indices
        predictor.thresholds = artifact.thresholds
        predictor.feature_dim = artifact.feature_dim
        predictor._is_fitted = True
        return predictor

    def get_metadata(self) -> dict:
        """Get model metadata for manifest."""
        if not self._is_fitted:
            return {}

        return {
            "n_selected_bits": len(self.bit_indices) if self.bit_indices is not None else 0,
            "bit_indices": self.bit_indices.tolist() if self.bit_indices is not None else [],
            "thresholds": self.thresholds.tolist() if self.thresholds is not None else [],
            "feature_dim": self.feature_dim,
            "config": asdict(self.config),
        }


def config_hash(config: object) -> str:
    """Compute deterministic SHA256 hash of config."""
    import hashlib
    import json
    from dataclasses import asdict

    if hasattr(config, '__dataclass_fields__'):
        data = asdict(config)
    else:
        data = config

    json_str = json.dumps(data, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(json_str.encode()).hexdigest()