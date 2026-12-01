"""
TASK 10 fingerprint channel: score every candidate (train and external) by the
agreement between its Morgan fingerprint and the fingerprint predicted from the
query spectra by the MLP in ``features/fp_mlp.py``.

Unlike Tier 1 it needs no reference spectra, and unlike Tier 2a it does not
depend on mass-gated analogs, so it can separate same-formula isomers and rank
COCONUT-only structures.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contracts import CandidateSet, MoleculeQuery, TierResult
from ..features.fp_mlp import FPMLP, score_candidates


@dataclass
class FPChannelScorer:
    model: FPMLP
    method: str = "loglik"

    def score(
        self,
        query: MoleculeQuery,
        candidates: CandidateSet,
        packed: np.ndarray,
        mask: np.ndarray,
    ) -> TierResult:
        cids = np.asarray(candidates.candidate_ids, dtype=np.int64)
        if len(cids) == 0 or query.num_spectra == 0:
            return TierResult("fp", np.array([], dtype=np.int64), np.array([], dtype=np.float64))
        cids = cids[np.asarray(mask, dtype=bool)[cids]]
        if len(cids) == 0:
            return TierResult("fp", cids, np.array([], dtype=np.float64))
        probs = self.model.predict_spectra(query.spectra)
        bits = np.unpackbits(np.asarray(packed[cids], dtype=np.uint8), axis=1)
        raw = score_candidates(probs, bits[:, : len(probs)], self.method)
        return TierResult("fp", cids, np.asarray(raw, dtype=np.float64))
