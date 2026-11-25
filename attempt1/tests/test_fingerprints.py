"""M2 tests: Morgan packing, fuzzy Tanimoto, and weighted query fingerprints."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from attempt1.src.casmi.features.fingerprints import (
    build_fingerprint_matrix,
    fuzzy_tanimoto,
    make_generator,
    n_bytes,
    smiles_to_packed,
    softmax_weights,
    unpack_bits,
    weighted_query_bits,
)


class TestPacking(unittest.TestCase):
    def test_n_bytes(self):
        self.assertEqual(n_bytes(2048), 256)
        with self.assertRaises(ValueError):
            n_bytes(2049)

    def test_packed_width_and_roundtrip(self):
        packed = smiles_to_packed("CCO")
        self.assertIsNotNone(packed)
        self.assertEqual(packed.shape, (256,))
        self.assertEqual(packed.dtype, np.uint8)
        bits = unpack_bits(packed)
        self.assertEqual(bits.shape, (2048,))
        self.assertEqual(int(bits.sum()), 6)

    def test_invalid_smiles(self):
        self.assertIsNone(smiles_to_packed("not-a-smiles"))

    def test_matrix_mask_alignment(self):
        packed, mask = build_fingerprint_matrix(
            ["CCO", "not-a-smiles", "c1ccccc1"]
        )
        self.assertEqual(packed.shape, (3, 256))
        self.assertEqual(mask.tolist(), [True, False, True])
        self.assertEqual(int(packed[1].sum()), 0)
        self.assertGreater(int(packed[0].sum()), 0)


class TestFuzzyTanimoto(unittest.TestCase):
    def test_matches_rdkit(self):
        smiles = ["CCO", "c1ccccc1", "CCCO", "CCN"]
        packed, _ = build_fingerprint_matrix(smiles)
        bits = unpack_bits(packed)
        query = bits[0].astype(np.float64)
        got = fuzzy_tanimoto(query, bits)

        gen = make_generator()
        ref = gen.GetFingerprint(Chem.MolFromSmiles(smiles[0]))
        expected = [
            DataStructs.TanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(s)), ref)
            for s in smiles
        ]
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)

    def test_synthetic_extremes(self):
        query = np.array([1, 1, 0, 0], dtype=np.float64)
        candidates = np.array(
            [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0]], dtype=np.uint8
        )
        got = fuzzy_tanimoto(query, candidates)
        np.testing.assert_allclose(got, [1.0, 0.0, 1.0 / 3.0])

    def test_fractional_query(self):
        query = np.array([1.0, 0.5, 0.0], dtype=np.float64)
        candidates = np.array([[1, 1, 0]], dtype=np.uint8)
        self.assertAlmostEqual(float(fuzzy_tanimoto(query, candidates)[0]), 0.75)


class TestWeightedQuery(unittest.TestCase):
    def test_zero_weight_selects_first(self):
        packed, _ = build_fingerprint_matrix(["CCO", "c1ccccc1"])
        got = weighted_query_bits(packed, [1.0, 0.0])
        expected = unpack_bits(packed[0]).astype(np.float64)
        np.testing.assert_allclose(got, expected)

    def test_weights_are_normalised(self):
        packed, _ = build_fingerprint_matrix(["CCO", "CCO"])
        got = weighted_query_bits(packed, [3.0, 1.0])
        expected = unpack_bits(packed[0]).astype(np.float64)
        np.testing.assert_allclose(got, expected)

    def test_invalid_inputs(self):
        packed, _ = build_fingerprint_matrix(["CCO"])
        self.assertIsNone(weighted_query_bits(np.zeros((0, 256), np.uint8), []))
        self.assertIsNone(weighted_query_bits(packed, [1.0, 2.0]))


class TestSoftmax(unittest.TestCase):
    def test_normalised_and_ordered(self):
        w = softmax_weights([1.0, 0.5, 0.1], tau=0.1)
        self.assertAlmostEqual(float(w.sum()), 1.0)
        self.assertGreater(w[0], w[1])
        self.assertGreater(w[1], w[2])

    def test_uniform_for_equal_scores(self):
        w = softmax_weights([0.4, 0.4, 0.4], tau=0.1)
        np.testing.assert_allclose(w, np.full(3, 1.0 / 3.0))

    def test_rejects_bad_tau(self):
        with self.assertRaises(ValueError):
            softmax_weights([1.0], tau=0.0)


if __name__ == "__main__":
    unittest.main()
