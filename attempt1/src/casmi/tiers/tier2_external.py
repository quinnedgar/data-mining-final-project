"""
Tier 2: external-library analog transfer + learned fingerprint channel.

Tier 2a: Tier 1 retrieves the closest train structures. Their Morgan fingerprints
are combined (score-weighted) into a query fingerprint, which is matched against
the mass-gated external candidates (COCONUT / PubChem) with fuzzy Tanimoto.

Tier 2b (M3): Learned fingerprint predictor generates query fingerprint from
query spectra, matched against external candidates with fuzzy Tanimoto.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..config import Tier2Config
from ..contracts import CandidateSet, MoleculeQuery, TierResult
from ..features.fingerprints import (
    fuzzy_tanimoto,
    softmax_weights,
    unpack_bits,
    weighted_query_bits,
)
from ..models.fp_predictor import FPPredictor
from ..features.learned import encode_molecule, SpectrumFeatureConfig, MoleculeFeatureConfig


@dataclass
class Tier2Artifacts:
    """Packed catalog fingerprints plus per-candidate metadata."""

    packed: np.ndarray
    mask: np.ndarray
    np_likeness: np.ndarray

    @classmethod
    def load(cls, fingerprint_dir: str, catalog: pd.DataFrame) -> "Tier2Artifacts":
        d = Path(fingerprint_dir)
        fp_path = d / "catalog_fp.npy"
        mask_path = d / "catalog_fp_mask.npy"
        missing = [str(p) for p in (fp_path, mask_path) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing fingerprint artifacts: " + ", ".join(missing) + ". "
                "Run attempt1/scripts/03_build_fingerprints.py first."
            )

        packed = np.load(fp_path)
        mask = np.load(mask_path).astype(bool)
        cids = catalog["candidate_id"].to_numpy(dtype=np.int64)
        size = len(catalog)
        if packed.shape[0] != size or len(mask) != size:
            raise ValueError(
                f"fingerprints have {packed.shape[0]} rows but catalog has {size}; "
                "rebuild them with 03_build_fingerprints.py"
            )
        if not np.array_equal(cids, np.arange(size, dtype=np.int64)):
            raise ValueError(
                "catalog candidate_id is not contiguous 0..N-1; fingerprint rows "
                "cannot be indexed by candidate_id"
            )

        np_likeness = np.zeros(size, dtype=np.float32)
        values = pd.to_numeric(catalog["np_likeness"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        values = np.nan_to_num(values, nan=0.0)
        np_likeness[cids] = values.astype(np.float32)
        return cls(packed=packed, mask=mask, np_likeness=np_likeness)


def tier1_is_decisive(
    tier1: Optional[TierResult], gate: float
) -> bool:
    """True when a near-exact Tier 1 match makes analog transfer unnecessary."""
    if tier1 is None or len(tier1) == 0:
        return False
    return bool(float(np.max(tier1.raw_scores)) >= gate)


@dataclass
class Tier2Scorer:
    """Score external candidates from Tier 1 analog evidence and/or learned FP."""

    config: Tier2Config
    fp_model: Optional[FPPredictor] = None
    fp_config: Optional[object] = None  # FPConfig for feature extraction

    def _query_bits_analog(
        self,
        tier1: Optional[TierResult],
        artifacts: Tier2Artifacts,
    ) -> Optional[np.ndarray]:
        """Analog query fingerprint from top-K Tier 1 hits."""
        if tier1 is None or len(tier1) == 0:
            return None
        cids = np.asarray(tier1.candidate_ids, dtype=np.int64)
        scores = np.asarray(tier1.raw_scores, dtype=np.float64)
        valid = artifacts.mask[cids]
        cids, scores = cids[valid], scores[valid]
        if len(cids) == 0:
            return None

        # Highest Tier 1 score first; candidate_id breaks ties deterministically.
        order = np.lexsort((cids, -scores))
        cids = cids[order][: self.config.analog_top_k]
        scores = scores[order][: self.config.analog_top_k]
        weights = softmax_weights(scores, self.config.tau)
        return weighted_query_bits(artifacts.packed[cids], weights)

    def _query_bits_learned(
        self,
        query: MoleculeQuery,
    ) -> Optional[np.ndarray]:
        """Learned query fingerprint from query spectra via FP predictor."""
        if self.fp_model is None or self.fp_config is None:
            return None

        try:
            # Feature configs for encoding
            spec_config = SpectrumFeatureConfig(hash_dim=self.fp_config.hash_dim)
            mol_config = MoleculeFeatureConfig(
                max_spectra=self.fp_config.max_spectra_per_structure
            )
            query_vec = encode_molecule(query, spec_config, mol_config, self.fp_config)
            learned_fp = self.fp_model.predict(query_vec)  # (1, 2048)
            return learned_fp[0]  # Return as 1D array
        except Exception:
            # If feature extraction or prediction fails, disable learned channel
            return None

    def score(
        self,
        query: MoleculeQuery,
        candidates: CandidateSet,
        tier1: Optional[TierResult],
        artifacts: Tier2Artifacts,
    ) -> TierResult:
        """Score external-only candidates; invalid FPs are skipped.

        Structures that are also in the train library are left to Tier 1: they
        already have spectral evidence, so re-scoring them with analogs would
        double-count the same signal and can outrank an exact spectrum match.
        """
        cids = np.asarray(candidates.candidate_ids, dtype=np.int64)
        if len(cids) == 0:
            return TierResult(
                tier="tier2",
                candidate_ids=np.array([], dtype=np.int64),
                raw_scores=np.array([], dtype=np.float64),
            )

        # External-only filter: candidates also in train are handled by Tier 1
        valid = artifacts.mask[cids] & ~np.asarray(
            candidates.in_train, dtype=bool
        )
        cids = cids[valid]
        if len(cids) == 0:
            return TierResult(
                tier="tier2",
                candidate_ids=np.array([], dtype=np.int64),
                raw_scores=np.array([], dtype=np.float64),
            )

        cfg = self.config
        np_likeness = artifacts.np_likeness[cids].astype(np.float64)
        mass_compat = np.asarray(candidates.mass_compat, dtype=np.float64)[valid]

        # Analog channel (Tier 2a)
        query_bits_analog = self._query_bits_analog(tier1, artifacts)
        if query_bits_analog is None:
            analog = np.zeros(len(cids), dtype=np.float64)
            analog_weight = 0.0
        else:
            analog = fuzzy_tanimoto(
                query_bits_analog, unpack_bits(artifacts.packed[cids])
            )
            analog_weight = 1.0 - cfg.beta

        # Learned channel (Tier 2b)
        query_bits_learned = self._query_bits_learned(query)
        if query_bits_learned is None:
            learned = np.zeros(len(cids), dtype=np.float64)
            learned_weight = 0.0
        else:
            learned = fuzzy_tanimoto(
                query_bits_learned, unpack_bits(artifacts.packed[cids])
            )
            learned_weight = cfg.learned_beta if cfg.learned_beta > 0 else 0.0

        # Channel-aware renormalization
        # denom = learned_weight + analog_weight + gamma + delta
        denom = learned_weight + analog_weight + cfg.gamma + cfg.delta
        if denom <= 0.0:
            raw = np.zeros(len(cids), dtype=np.float64)
        else:
            raw = (
                learned_weight * learned
                + analog_weight * analog
                + cfg.gamma * np_likeness
                + cfg.delta * mass_compat
            ) / denom

        return TierResult(tier="tier2", candidate_ids=cids, raw_scores=raw)