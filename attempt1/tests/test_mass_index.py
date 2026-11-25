"""M0 tests: mass-index searchsorted gating and mass compatibility."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from attempt1.src.casmi.corpus.mass_index import (
    MassIndex,
    compute_mass_compat,
)


def _index():
    masses = np.array([99.0, 100.0, 100.0005, 100.1, 101.0], dtype=np.float64)
    order = np.array([10, 11, 12, 13, 14], dtype=np.int64)
    masks = {
        "train": np.array([False, True, True, False, True]),
        "coconut": np.array([True, False, False, True, False]),
        "pubchem": np.array([False, False, False, False, False]),
    }
    return MassIndex(masses=masses, mass_order=order, masks=masks)


class TestMassIndex(unittest.TestCase):
    def test_query_returns_candidates_within_ppm(self):
        idx = _index()
        cids, ppm = idx.query(100.0, ppm=10.0, source="all")
        self.assertEqual(set(cids.tolist()), {11, 12})
        # 100.0 -> 0 ppm; 100.0005 -> 5 ppm
        by_id = dict(zip(cids.tolist(), ppm.tolist()))
        self.assertAlmostEqual(by_id[11], 0.0, places=6)
        self.assertAlmostEqual(by_id[12], 5.0, places=3)

    def test_query_respects_source_mask(self):
        idx = _index()
        cids, _ = idx.query(100.0, ppm=10.0, source="train")
        self.assertEqual(set(cids.tolist()), {11, 12})
        cids, _ = idx.query(100.0, ppm=10.0, source="coconut")
        self.assertEqual(set(cids.tolist()), set())
        cids, _ = idx.query(100.1, ppm=10.0, source="coconut")
        self.assertEqual(set(cids.tolist()), {13})

    def test_query_outside_range_is_empty(self):
        idx = _index()
        cids, ppm = idx.query(500.0, ppm=10.0, source="all")
        self.assertEqual(len(cids), 0)
        self.assertEqual(len(ppm), 0)

    def test_query_multi_unions_and_sorts_by_ppm(self):
        idx = _index()
        cids, ppm, hyp = idx.query_multi([100.0, 100.1], ppm=10.0, wide_ppm=25.0)
        self.assertEqual(set(cids.tolist()), {11, 12, 13})
        self.assertTrue(np.all(np.diff(np.abs(ppm)) >= -1e-9))
        self.assertEqual(len(cids), len(hyp))

    def test_query_multi_deduplicates(self):
        idx = _index()
        cids, ppm, hyp = idx.query_multi([100.0, 100.0001], ppm=10.0, wide_ppm=25.0)
        self.assertEqual(len(cids), len(set(cids.tolist())))

    def test_query_multi_falls_back_to_wide_gate(self):
        masses = np.array([100.002], dtype=np.float64)
        idx = MassIndex(
            masses=masses,
            mass_order=np.array([7], dtype=np.int64),
            masks={
                "train": np.array([True]),
                "coconut": np.array([False]),
                "pubchem": np.array([False]),
            },
        )
        # ~20 ppm away: outside tight 10 ppm, inside wide 25 ppm.
        cids, ppm, hyp = idx.query_multi([100.0], ppm=10.0, wide_ppm=25.0)
        self.assertEqual(cids.tolist(), [7])
        self.assertAlmostEqual(ppm[0], 20.0, places=3)

    def test_mass_compat_is_gaussian(self):
        self.assertAlmostEqual(float(compute_mass_compat(np.array([0.0]))[0]), 1.0)
        self.assertAlmostEqual(
            float(compute_mass_compat(np.array([8.0]), mass_sigma_ppm=8.0)[0]),
            float(np.exp(-0.5)),
        )
        vals = compute_mass_compat(np.array([0.0, 4.0, 8.0, 16.0]))
        self.assertTrue(np.all(np.diff(vals) < 0))


if __name__ == "__main__":
    unittest.main()
