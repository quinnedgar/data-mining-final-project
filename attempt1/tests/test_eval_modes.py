"""TASK 9 tests: realistic validation modes (known_loo, novel_coconut)."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from attempt1.src.casmi.eval.harness import (
    QueryMaskedRefIndex,
    _eval_catalog,
    plan_query,
)
from attempt1.src.casmi.eval.splits import MODES
from attempt1.src.casmi.tiers.tier1_train import ReferenceIndex


class FakeTier1:
    """Minimal corpus: spectrum i has peaks ``peaks[i]`` and precursor 300."""

    def __init__(self, peaks):
        self.peaks = peaks
        self.precursor_mz = np.full(len(peaks), 300.0)

    def get_ref_arrays(self, idx):
        pb = np.asarray(self.peaks[idx], dtype=np.uint32)
        pi = np.ones(len(pb), dtype=np.float64)
        return pb, pi, np.array([], dtype=np.uint32), np.array([], dtype=np.float64)


# spectra 0-2: library A (timsTOF-like); 3-4: library B; 5 duplicates spectrum 0.
PEAKS = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [1, 2]]
LIBS = np.array(["A", "A", "A", "B", "B", "B"], dtype=object)
QIDX = np.arange(6, dtype=np.int64)


class TestPlanQuery(unittest.TestCase):
    def setUp(self):
        self.tier1 = FakeTier1(PEAKS)

    def test_modes_registered(self):
        self.assertIn("known_loo", MODES)
        self.assertIn("novel_coconut", MODES)

    def test_legacy_modes_unchanged(self):
        query, drop = plan_query("K", QIDX, "novel_db", self.tier1)
        np.testing.assert_array_equal(query, QIDX)
        self.assertEqual(len(drop), 0)

    def test_query_library_restriction(self):
        query, _ = plan_query(
            "K", QIDX, "novel_coconut", self.tier1,
            spec_libs=LIBS, query_libraries=["A"],
        )
        np.testing.assert_array_equal(query, [0, 1, 2])
        self.assertIsNone(
            plan_query("K", QIDX, "novel_coconut", self.tier1,
                       spec_libs=LIBS, query_libraries=["Z"])
        )

    def test_known_loo_library_scope_hides_library_and_duplicates(self):
        query, drop = plan_query(
            "K", QIDX, "known_loo", self.tier1,
            spec_libs=LIBS, query_libraries=["A"], loo_scope="library",
        )
        np.testing.assert_array_equal(query, [0, 1, 2])
        # all of library A plus the cross-library duplicate (5) of spectrum 0
        np.testing.assert_array_equal(drop, [0, 1, 2, 5])

    def test_known_loo_spectrum_scope_caps_and_hides_query(self):
        query, drop = plan_query(
            "K", QIDX, "known_loo", self.tier1,
            spec_libs=LIBS, query_libraries=["A"],
            max_query_spectra=1, loo_scope="spectrum",
        )
        self.assertEqual(len(query), 1)
        self.assertTrue(set(query.tolist()) <= set(drop.tolist()))
        remaining = np.setdiff1d(QIDX, drop)
        self.assertGreater(len(remaining), 0)
        self.assertEqual(len(np.intersect1d(remaining, query)), 0)

    def test_known_loo_without_other_refs_is_skipped(self):
        libs = np.array(["A"] * 6, dtype=object)
        self.assertIsNone(
            plan_query("K", QIDX, "known_loo", self.tier1,
                       spec_libs=libs, query_libraries=["A"], loo_scope="library")
        )


class TestMaskedRefIndex(unittest.TestCase):
    def test_masks_only_gold(self):
        base = ReferenceIndex(
            keys=np.array(["G", "H"], dtype=object),
            offsets=np.array([0, 3, 5]),
            spectrum_idx=np.array([10, 11, 12, 20, 21]),
            reliable=np.ones(5, dtype=bool),
        )
        masked = QueryMaskedRefIndex(base, "G", np.array([10, 12]))
        np.testing.assert_array_equal(masked.get("G")[0], [11])
        np.testing.assert_array_equal(masked.get("H")[0], [20, 21])
        self.assertTrue(masked.has("G"))
        fully = QueryMaskedRefIndex(base, "G", np.array([10, 11, 12]))
        self.assertFalse(fully.has("G"))


class TestNovelCoconutCatalog(unittest.TestCase):
    def test_drops_train_only_heldout_and_flips_flag(self):
        catalog = pd.DataFrame(
            {
                "candidate_id": [0, 1, 2, 3],
                "inchikey14": ["HELDCOCO", "HELDTRAIN", "OTHER", "COCOONLY"],
                "in_train": [True, True, True, False],
                "in_coconut": [True, False, False, True],
                "in_pubchem": [False] * 4,
            }
        )
        base = SimpleNamespace(catalog=catalog)
        pool = _eval_catalog(base, "novel_coconut", {"HELDCOCO", "HELDTRAIN"})
        self.assertNotIn("HELDTRAIN", set(pool["inchikey14"]))
        row = pool[pool["inchikey14"] == "HELDCOCO"].iloc[0]
        self.assertFalse(bool(row["in_train"]))
        self.assertTrue(bool(row["in_coconut"]))
        self.assertTrue(bool(pool[pool["inchikey14"] == "OTHER"].iloc[0]["in_train"]))
        # known_loo keeps the full catalog untouched
        self.assertIs(_eval_catalog(base, "known_loo", {"HELDCOCO"}), catalog)


if __name__ == "__main__":
    unittest.main()
