"""M2 tests: external analog transfer and channel reweighting."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from attempt1.src.casmi.config import Config, Tier2Config
from attempt1.src.casmi.contracts import CandidateSet, TierResult
from attempt1.src.casmi.features.fingerprints import smiles_to_packed
from attempt1.src.casmi.tiers.tier2_external import (
    Tier2Artifacts,
    Tier2Scorer,
    tier1_is_decisive,
)

SIZE = 32
N_BYTES = 256


def _artifacts(smiles_by_cid: dict, np_likeness=None) -> Tier2Artifacts:
    packed = np.zeros((SIZE, N_BYTES), dtype=np.uint8)
    mask = np.zeros(SIZE, dtype=bool)
    for cid, smi in smiles_by_cid.items():
        fp = smiles_to_packed(smi)
        assert fp is not None
        packed[cid] = fp
        mask[cid] = True
    likeness = np.zeros(SIZE, dtype=np.float32)
    if np_likeness:
        for cid, value in np_likeness.items():
            likeness[cid] = value
    return Tier2Artifacts(packed=packed, mask=mask, np_likeness=likeness)


def _external(cids, mass_compat=None) -> CandidateSet:
    cids = np.asarray(cids, dtype=np.int64)
    n = len(cids)
    compat = (
        np.ones(n, dtype=np.float64)
        if mass_compat is None
        else np.asarray(mass_compat, dtype=np.float64)
    )
    return CandidateSet(
        candidate_ids=cids,
        inchikey14s=np.array([f"KEY{c}" for c in cids], dtype=object),
        smiles=np.array([""] * n, dtype=object),
        neutral_masses=np.full(n, 300.0),
        in_train=np.zeros(n, dtype=bool),
        in_coconut=np.ones(n, dtype=bool),
        in_pubchem=np.zeros(n, dtype=bool),
        ppm_devs=np.zeros(n),
        mass_compat=compat,
        priors=np.zeros(n),
        train_mask=np.zeros(n, dtype=bool),
        external_mask=np.ones(n, dtype=bool),
    )


def _order(result: TierResult) -> list[int]:
    order = np.lexsort((result.candidate_ids, -result.raw_scores))
    return result.candidate_ids[order].tolist()


class TestTier2Analog(unittest.TestCase):
    def setUp(self):
        self.artifacts = _artifacts(
            {0: "CCO", 10: "CCO", 11: "CCCO", 12: "c1ccccc1"}
        )
        self.external = _external([10, 11, 12])

    def test_analog_prefers_similar_structure(self):
        tier1 = TierResult(
            tier="tier1",
            candidate_ids=np.array([0], dtype=np.int64),
            raw_scores=np.array([1.0]),
        )
        scorer = Tier2Scorer(Tier2Config())
        result = scorer.score(None, self.external, tier1, self.artifacts)
        cfg = Tier2Config()
        self.assertEqual(result.candidate_ids.tolist(), [10, 11, 12])
        expected_top = (1.0 - cfg.beta + cfg.delta) / (
            1.0 - cfg.beta + cfg.gamma + cfg.delta
        )
        self.assertAlmostEqual(float(result.raw_scores[0]), expected_top, places=6)
        self.assertLess(float(result.raw_scores[1]), float(result.raw_scores[0]))
        self.assertLess(float(result.raw_scores[2]), float(result.raw_scores[1]))

    def test_no_tier1_falls_back_to_prior_and_mass(self):
        scorer = Tier2Scorer(Tier2Config(beta=0.5, gamma=0.05, delta=0.15))
        result = scorer.score(None, self.external, None, self.artifacts)
        self.assertEqual(len(result), 3)
        self.assertTrue(np.all(np.isfinite(result.raw_scores)))

    def test_np_likeness_orders_without_analogs(self):
        artifacts = _artifacts(
            {10: "CCO", 11: "CCCO", 12: "c1ccccc1"},
            np_likeness={10: 0.1, 11: 0.9, 12: 0.5},
        )
        scorer = Tier2Scorer(Tier2Config())
        result = scorer.score(None, self.external, None, artifacts)
        self.assertEqual(_order(result), [11, 12, 10])

    def test_mass_compat_orders_without_analogs(self):
        external = _external([10, 11, 12], mass_compat=[0.1, 0.5, 0.9])
        artifacts = _artifacts({10: "CCO", 11: "CCCO", 12: "c1ccccc1"})
        scorer = Tier2Scorer(Tier2Config())
        result = scorer.score(None, external, None, artifacts)
        self.assertEqual(_order(result), [12, 11, 10])

    def test_candidates_without_fingerprints_are_skipped(self):
        external = _external([10, 11, 12])
        artifacts = _artifacts({0: "CCO", 10: "CCO", 12: "c1ccccc1"})
        tier1 = TierResult(
            tier="tier1",
            candidate_ids=np.array([0], dtype=np.int64),
            raw_scores=np.array([1.0]),
        )
        result = Tier2Scorer(Tier2Config()).score(
            None, external, tier1, artifacts
        )
        self.assertEqual(result.candidate_ids.tolist(), [10, 12])

    def test_train_overlap_candidates_defer_to_tier1(self):
        external = _external([10, 11, 12])
        external.in_train[:] = [True, False, False]
        tier1 = TierResult(
            tier="tier1",
            candidate_ids=np.array([0], dtype=np.int64),
            raw_scores=np.array([1.0]),
        )
        result = Tier2Scorer(Tier2Config()).score(
            None, external, tier1, self.artifacts
        )
        self.assertEqual(result.candidate_ids.tolist(), [11, 12])

    def test_empty_inputs(self):
        scorer = Tier2Scorer(Tier2Config())
        result = scorer.score(None, _external([]), None, self.artifacts)
        self.assertEqual(len(result), 0)

    def test_deterministic(self):
        tier1 = TierResult(
            tier="tier1",
            candidate_ids=np.array([0], dtype=np.int64),
            raw_scores=np.array([1.0]),
        )
        scorer = Tier2Scorer(Tier2Config(analog_top_k=1))
        first = scorer.score(None, self.external, tier1, self.artifacts)
        second = scorer.score(None, self.external, tier1, self.artifacts)
        np.testing.assert_array_equal(first.candidate_ids, second.candidate_ids)
        np.testing.assert_array_equal(first.raw_scores, second.raw_scores)

    def test_top_k_and_softmax_query(self):
        artifacts = _artifacts(
            {0: "CCO", 1: "CCO", 10: "CCO", 11: "CCCO", 12: "c1ccccc1"}
        )
        tier1 = TierResult(
            tier="tier1",
            candidate_ids=np.array([0, 1], dtype=np.int64),
            raw_scores=np.array([1.0, 0.0]),
        )
        scorer = Tier2Scorer(Tier2Config(analog_top_k=1, tau=0.1))
        result = scorer.score(None, self.external, tier1, artifacts)
        self.assertEqual(_order(result), [10, 11, 12])


class TestActivationGate(unittest.TestCase):
    def _tier1(self, scores):
        return TierResult(
            tier="tier1",
            candidate_ids=np.arange(len(scores), dtype=np.int64),
            raw_scores=np.asarray(scores, dtype=np.float64),
        )

    def test_exact_match_suppresses_analogs(self):
        self.assertTrue(tier1_is_decisive(self._tier1([1.0, 0.4]), 0.99))

    def test_weak_match_keeps_analogs(self):
        self.assertFalse(tier1_is_decisive(self._tier1([0.8, 0.4]), 0.99))

    def test_missing_tier1_keeps_analogs(self):
        self.assertFalse(tier1_is_decisive(None, 0.99))
        self.assertFalse(tier1_is_decisive(self._tier1([]), 0.99))


class TestConfig(unittest.TestCase):
    def test_backward_compatible_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text(json.dumps({"tiers": {"tier2_analog": True}}))
            config = Config.from_json(str(path))
        self.assertEqual(config.tier2.analog_top_k, 20)
        self.assertAlmostEqual(config.tier2.tau, 0.1)
        self.assertTrue(config.tiers.tier2_analog)


if __name__ == "__main__":
    unittest.main()
