"""
Candidate generator: mass-gated candidate retrieval with tier views.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

from ..config import Config
from ..contracts import CandidateSet, MassHypothesis
from ..corpus.mass_index import (
    MassIndex,
    build_candidate_set,
    compute_mass_compat,
)


def generate_candidates(
    hypotheses: Iterable[MassHypothesis],
    mass_index: MassIndex,
    catalog: pd.DataFrame,
    config: Config,
    train_keys_with_refs: Optional[set] = None,
    np_likeness_q75: Optional[float] = None,
) -> CandidateSet:
    """Mass-gate the catalog for ``hypotheses`` and return a bounded CandidateSet."""
    masses = [
        float(h.neutral_mass)
        for h in hypotheses
        if h.neutral_mass is not None and np.isfinite(h.neutral_mass)
    ]
    if not masses:
        return build_candidate_set(
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            catalog,
            config.mass,
            config.candidates.max_candidates_per_tier,
            train_keys_with_refs=train_keys_with_refs,
            np_likeness_q75=np_likeness_q75,
        )

    cids, ppm_devs, hyp_idx = mass_index.query_multi(
        masses,
        config.mass.gate_ppm,
        config.mass.wide_gate_ppm,
        source="all",
    )
    if len(cids) == 0:
        return build_candidate_set(
            cids,
            ppm_devs,
            np.array([], dtype=np.float64),
            catalog,
            config.mass,
            config.candidates.max_candidates_per_tier,
            train_keys_with_refs=train_keys_with_refs,
            np_likeness_q75=np_likeness_q75,
        )

    mass_compat = compute_mass_compat(ppm_devs, config.mass.mass_sigma_ppm)
    return build_candidate_set(
        cids,
        ppm_devs,
        mass_compat,
        catalog,
        config.mass,
        config.candidates.max_candidates_per_tier,
        hyp_idx=hyp_idx,
        np_likeness_q75=np_likeness_q75,
        train_keys_with_refs=train_keys_with_refs,
    )


class CandidateGenerator:
    """Stateful wrapper holding the catalog and index for repeated queries."""

    def __init__(
        self,
        config: Config,
        mass_index: MassIndex,
        catalog: pd.DataFrame,
        train_keys_with_refs: Optional[set] = None,
    ):
        self.config = config
        self.mass_index = mass_index
        self.catalog = (
            catalog
            if catalog.index.name == "candidate_id"
            else catalog.set_index("candidate_id", drop=False)
        )
        self.train_keys_with_refs = train_keys_with_refs
        coconut_like = self.catalog.loc[self.catalog["in_coconut"], "np_likeness"]
        self.np_likeness_q75 = (
            float(coconut_like.quantile(0.75)) if len(coconut_like) else 0.0
        )

    def generate(self, hypotheses: Iterable[MassHypothesis]) -> CandidateSet:
        return generate_candidates(
            hypotheses,
            self.mass_index,
            self.catalog,
            self.config,
            train_keys_with_refs=self.train_keys_with_refs,
            np_likeness_q75=self.np_likeness_q75,
        )
