"""M1 tests: rank-score fusion, dedupe, tie-break, and backfill."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from attempt1.src.casmi.config import FusionConfig
from attempt1.src.casmi.contracts import CandidateSet, TierResult
from attempt1.src.casmi.ranking.fusion import (
    fuse_and_rank,
    mass_rank_scores,
    tier_rank_scores,
)


def _cands(keys, compat=None, priors=None):
    n = len(keys)
    compat = np.ones(n) if compat is None else np.asarray(compat, dtype=float)
    priors = np.full(n, 0.5) if priors is None else np.asarray(priors, dtype=float)
    return CandidateSet(
        candidate_ids=np.arange(n, dtype=np.int64),
        inchikey14s=np.array(keys, dtype=object),
        smiles=np.array([f"SMILES_{k}" for k in keys], dtype=object),
        neutral_masses=np.full(n, 300.0),
        in_train=np.ones(n, dtype=bool),
        in_coconut=np.zeros(n, dtype=bool),
        in_pubchem=np.zeros(n, dtype=bool),
        ppm_devs=np.zeros(n),
        mass_compat=compat,
        priors=priors,
        train_mask=np.ones(n, dtype=bool),
        external_mask=np.zeros(n, dtype=bool),
    )


class TestFusion(unittest.TestCase):
    def test_rank_scores(self):
        result = TierResult(
            tier="tier1",
            candidate_ids=np.array([10, 11, 12]),
            raw_scores=np.array([0.9, 0.8, 0.1]),
        )
        ranks = tier_rank_scores(result)
        self.assertAlmostEqual(ranks[10], 1.0)
        self.assertAlmostEqual(ranks[11], 0.5)
        self.assertAlmostEqual(ranks[12], 0.0)

    def test_fusion_order_and_tie_break(self):
        cands = _cands(["D", "C", "B", "A"])
        result = TierResult(
            tier="tier1",
            candidate_ids=np.array([0, 1, 2]),
            raw_scores=np.array([0.9, 0.8, 0.7]),
        )
        cfg = FusionConfig(w_t1=1.0, w_t2=0.0, w_mass=0.0, w_prior=0.0, w_t3=0.0)
        ranked = fuse_and_rank([result], cands, cfg)
        # cid3 ("A") is unscored, so ties with cid2 ("B") at 0; key asc wins.
        self.assertEqual([r.inchikey14 for r in ranked], ["D", "C", "A", "B"])
        self.assertEqual([r.rank for r in ranked], [1, 2, 3, 4])

    def test_dedupe_keeps_best_score(self):
        cands = _cands(["A", "A", "B"])
        result = TierResult(
            tier="tier1",
            candidate_ids=np.array([0, 1, 2]),
            raw_scores=np.array([0.8, 0.9, 0.7]),
        )
        cfg = FusionConfig(w_t1=1.0, w_t2=0.0, w_mass=0.0, w_prior=0.0, w_t3=0.0)
        ranked = fuse_and_rank([result], cands, cfg)
        self.assertEqual([r.inchikey14 for r in ranked], ["A", "B"])
        self.assertAlmostEqual(ranked[0].score, 1.0)

    def test_backfill_uses_compat_then_prior(self):
        cands = _cands(
            ["A", "B", "C", "D", "E"],
            compat=[1.0, 0.9, 0.8, 0.7, 0.6],
            priors=[0.5, 0.5, 0.9, 0.5, 0.5],
        )
        result = TierResult(
            tier="tier1",
            candidate_ids=np.array([0, 1]),
            raw_scores=np.array([0.9, 0.8]),
        )
        cfg = FusionConfig(w_t1=1.0, w_t2=0.0, w_mass=0.001, w_prior=0.0, w_t3=0.0)
        ranked = fuse_and_rank([result], cands, cfg, top_k=5)
        keys = [r.inchikey14 for r in ranked]
        # A and B have tier evidence; C/D/E are mass-only backfill.
        self.assertEqual(keys, ["A", "B", "C", "D", "E"])
        self.assertIn("backfill", ranked[2].sources)
        self.assertNotIn("backfill", ranked[0].sources)

    def test_mass_rank_is_prior_free(self):
        cands = _cands(
            ["A", "B", "C"],
            compat=[0.9, 1.0, 0.8],
            priors=[1.0, 0.0, 0.5],
        )
        ranks = mass_rank_scores(cands)
        self.assertAlmostEqual(ranks[1], 1.0)
        self.assertAlmostEqual(ranks[0], 0.5)
        self.assertAlmostEqual(ranks[2], 0.0)

    def test_hybrid_mass_channel_beats_weak_tier2(self):
        cands = _cands(
            ["GOLD", "WRONG"],
            compat=[0.99, 0.50],
            priors=[0.0, 0.0],
        )
        weak = TierResult(
            tier="tier2",
            candidate_ids=np.array([1]),
            raw_scores=np.array([0.30]),
        )
        cfg = FusionConfig(
            mode="hybrid",
            w_mass=0.7,
            w_t1=0.0,
            w_t2=0.3,
            w_prior=0.0,
            tier2_floor=0.40,
            tier2_ceiling=0.60,
        )
        ranked = fuse_and_rank([weak], cands, cfg)
        self.assertEqual(ranked[0].inchikey14, "GOLD")

    def test_hybrid_strong_tier2_promotes(self):
        cands = _cands(
            ["GOLD", "ANALOG"],
            compat=[0.99, 0.80],
            priors=[0.0, 0.0],
        )
        strong = TierResult(
            tier="tier2",
            candidate_ids=np.array([1]),
            raw_scores=np.array([0.60]),
        )
        cfg = FusionConfig(
            mode="hybrid",
            w_mass=0.3,
            w_t1=0.0,
            w_t2=0.7,
            w_prior=0.0,
            tier2_floor=0.40,
            tier2_ceiling=0.60,
        )
        ranked = fuse_and_rank([strong], cands, cfg)
        self.assertEqual(ranked[0].inchikey14, "ANALOG")

    def test_hybrid_exact_tier1_dominates_mass(self):
        cands = _cands(
            ["MASS", "EXACT"],
            compat=[1.0, 0.20],
            priors=[0.0, 0.0],
        )
        exact = TierResult(
            tier="tier1",
            candidate_ids=np.array([1]),
            raw_scores=np.array([1.0]),
        )
        cfg = FusionConfig(
            mode="hybrid",
            w_mass=0.4,
            w_t1=0.6,
            w_t2=0.0,
            w_prior=0.0,
            tier1_floor=0.99,
            tier1_ceiling=1.0,
        )
        ranked = fuse_and_rank([exact], cands, cfg)
        self.assertEqual(ranked[0].inchikey14, "EXACT")

    def test_top_k_truncates(self):
        cands = _cands([f"K{i:02d}" for i in range(30)])
        result = TierResult(
            tier="tier1",
            candidate_ids=np.arange(30, dtype=np.int64),
            raw_scores=np.linspace(1.0, 0.0, 30),
        )
        ranked = fuse_and_rank([result], cands, FusionConfig(), top_k=25)
        self.assertEqual(len(ranked), 25)
        self.assertEqual(len({r.inchikey14 for r in ranked}), 25)


if __name__ == "__main__":
    unittest.main()
