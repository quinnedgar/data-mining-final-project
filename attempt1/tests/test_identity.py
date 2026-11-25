"""M0 tests: canonical SMILES and tautomer-canonical InChIKey14 identity."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rdkit import Chem

from attempt1.src.casmi.identity import (
    canonical_smiles,
    compute_inchikey14_from_mol,
    round_trip_test,
    smiles_to_inchikey14,
    validate_smiles,
)


class TestIdentity(unittest.TestCase):
    def test_known_inchikey14(self):
        # Ethanol: LFQSCWFLJHTTHZ-UHFFFAOYSA-N
        self.assertEqual(smiles_to_inchikey14("CCO"), "LFQSCWFLJHTTHZ")

    def test_returns_key_block_not_inchi(self):
        ik = smiles_to_inchikey14("c1ccccc1")
        self.assertEqual(len(ik), 14)
        self.assertFalse(ik.startswith("InChI"))
        self.assertEqual(ik, "UHOVQNZJYSORNB")

    def test_tautomer_pair_shares_key(self):
        # 2-hydroxypyridine and 2-pyridone are tautomers; same connectivity block.
        a = smiles_to_inchikey14("Oc1ccccn1")
        b = smiles_to_inchikey14("O=c1cccc[nH]1")
        self.assertEqual(a, b)
        self.assertEqual(a, "UBQKCCHYAOITMY")

    def test_stereochemistry_is_ignored(self):
        self.assertEqual(
            smiles_to_inchikey14("C[C@H](O)C(=O)O"),
            smiles_to_inchikey14("C[C@@H](O)C(=O)O"),
        )

    def test_canonicalization_idempotent(self):
        canon = canonical_smiles("OCC")
        self.assertIsNotNone(canon)
        self.assertEqual(canonical_smiles(canon), canon)

    def test_invalid_smiles(self):
        self.assertIsNone(canonical_smiles("xyz"))
        self.assertIsNone(smiles_to_inchikey14("xyz"))
        self.assertFalse(validate_smiles("xyz"))

    def test_round_trip(self):
        self.assertTrue(round_trip_test("CC(=O)Oc1ccccc1C(=O)O"))
        self.assertTrue(round_trip_test("CCO"))

    def test_compute_from_mol_matches_smiles(self):
        mol = Chem.MolFromSmiles("CCO")
        self.assertEqual(compute_inchikey14_from_mol(mol), "LFQSCWFLJHTTHZ")


if __name__ == "__main__":
    unittest.main()
