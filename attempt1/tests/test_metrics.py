"""M1 tests: MRR/recall, candidate recall, and duplicate handling."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from attempt1.src.casmi.contracts import RankedCandidate
from attempt1.src.casmi.eval.metrics import (
    candidate_recall_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_ranks,
    unique_ranked_keys,
)


def _ranked(keys, scores=None):
    scores = np.linspace(1.0, 0.0, len(keys)) if scores is None else scores
    return [
        RankedCandidate(
            smiles=f"SMILES_{key}",
            inchikey14=key,
            score=float(score),
            sources=("test",),
            rank=i + 1,
        )
        for i, (key, score) in enumerate(zip(keys, scores))
    ]


class TestMetrics(unittest.TestCase):
    def test_reciprocal_rank(self):
        self.assertEqual(reciprocal_rank(1), 1.0)
        self.assertEqual(reciprocal_rank(4), 0.25)
        self.assertEqual(reciprocal_rank(None), 0.0)

    def test_recall_at_k(self):
        self.assertAlmostEqual(recall_at_k([1, None, 3], 1), 1 / 3)
        self.assertAlmostEqual(recall_at_k([1, None, 3], 2), 1 / 3)
        self.assertAlmostEqual(recall_at_k([1, None, 3], 3), 2 / 3)
        self.assertEqual(recall_at_k([None, None], 25), 0.0)

    def test_unique_ranked_keys_collapses_duplicates(self):
        ranked = _ranked(["A", "A", "B"])
        self.assertEqual(unique_ranked_keys(ranked), ["A", "B"])

    def test_candidate_recall(self):
        lists = [["A", "B"], ["A", "C"]]
        self.assertAlmostEqual(candidate_recall_at_k(lists, ["B", "B"], 1), 0.0)
        self.assertAlmostEqual(candidate_recall_at_k(lists, ["B", "B"], 2), 0.5)
        self.assertAlmostEqual(candidate_recall_at_k(lists, ["B", "Z"], 2), 0.5)

    def test_summary_uses_unique_ranked_keys(self):
        s = summarize_ranks(
            [1, 1],
            baseline_ranks=[2, 1],
            candidate_lists=[["A", "B"], ["B", "A"]],
            gold_keys=["A", "B"],
        )
        self.assertAlmostEqual(s["mrr@25"], 1.0)
        self.assertAlmostEqual(s["recall@25"], 1.0)
        self.assertAlmostEqual(s["baseline_mrr@25"], 0.75)
        self.assertAlmostEqual(s["coverage"], 1.0)
        self.assertAlmostEqual(s["candidate_recall@50"], 1.0)
        self.assertEqual(s["n_molecules"], 2)

if __name__ == "__main__":
    unittest.main()
