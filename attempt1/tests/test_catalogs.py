"""M1 tests: catalog merge precedence, cleaning, priors, config hashing."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from attempt1.src.casmi.config import Config, MassConfig
from attempt1.src.casmi.corpus.build_catalogs import (
    _clean_structures,
    config_hash,
    merge_catalog,
)
from attempt1.src.casmi.corpus.mass_index import _prior_scores


def _train():
    return pd.DataFrame(
        {
            "inchikey14": ["AAA", "BBB"],
            "smiles": ["CC", "CCC"],
            "neutral_mass": [100.0, 150.0],
            "formula": ["C2H6", ""],
            "mass_source": ["formula", "formula"],
        }
    )


def _coconut():
    return pd.DataFrame(
        {
            "inchikey14": ["AAA", "CCC"],
            "smiles": ["CCO", "CCOC"],
            "neutral_mass": [100.0001, 200.0],
            "formula": ["C2H6O", "C3H8O"],
            "coconut_id": ["c1", "c2"],
            "np_likeness": [3.0, 0.5],
            "mass_source": ["coconut_exact_mw", "coconut_exact_mw"],
        }
    )


class TestCatalogMerge(unittest.TestCase):
    def test_train_precedence_and_provenance(self):
        merged = merge_catalog(_train(), _coconut()).set_index("inchikey14")
        self.assertEqual(len(merged), 3)
        self.assertTrue(merged.loc["AAA", "in_train"])
        self.assertTrue(merged.loc["AAA", "in_coconut"])
        # Train SMILES/mass win for overlaps.
        self.assertEqual(merged.loc["AAA", "smiles"], "CC")
        self.assertAlmostEqual(merged.loc["AAA", "neutral_mass"], 100.0)
        self.assertEqual(merged.loc["AAA", "np_likeness"], 3.0)
        self.assertEqual(merged.loc["AAA", "coconut_id"], "c1")
        self.assertEqual(merged.loc["AAA", "train_smiles"], "CC")

        self.assertFalse(merged.loc["BBB", "in_coconut"])
        self.assertEqual(merged.loc["BBB", "np_likeness"], 0.0)

        self.assertFalse(merged.loc["CCC", "in_train"])
        self.assertTrue(merged.loc["CCC", "in_coconut"])
        self.assertEqual(merged.loc["CCC", "smiles"], "CCOC")
        self.assertEqual(merged.loc["CCC", "train_smiles"], "")
        self.assertEqual(merged.loc["CCC", "coconut_id"], "c2")

    def test_candidate_ids_are_dense_and_sorted(self):
        merged = merge_catalog(_train(), _coconut())
        self.assertEqual(merged["candidate_id"].tolist(), [0, 1, 2])
        self.assertEqual(merged["inchikey14"].tolist(), ["AAA", "BBB", "CCC"])

    def test_clean_structures_filters_mass_smiles_and_dedupes(self):
        df = pd.DataFrame(
            {
                "inchikey14": ["A", "B", "C", "D", "A"],
                "smiles": ["CC", "", "CCC", "CCCC", "CC"],
                "neutral_mass": [100.0, 100.0, 10.0, 5000.0, 100.0],
                "formula": ["", "", "", "", ""],
                "mass_source": ["formula"] * 5,
            }
        )
        out = _clean_structures(df, Config(), label="test")
        self.assertEqual(out["inchikey14"].tolist(), ["A"])
        self.assertEqual(len(out), 1)

    def test_prior_precedence(self):
        rows = pd.DataFrame(
            {
                "in_train": [True, True, False, False, True],
                "in_coconut": [False, True, True, False, True],
                "in_pubchem": [False, False, True, True, False],
                "np_likeness": [0.0, 2.0, 1.0, 0.0, 3.0],
            }
        )
        prior = _prior_scores(rows, q75=2.0)
        self.assertAlmostEqual(prior[0], 0.5)  # train only
        self.assertAlmostEqual(prior[1], 0.7)  # COCONUT not top quartile
        self.assertAlmostEqual(prior[2], 0.7)  # COCONUT + PubChem
        self.assertAlmostEqual(prior[3], 0.4)  # PubChem only
        self.assertAlmostEqual(prior[4], 1.0)  # COCONUT top quartile

    def test_config_hash_is_stable(self):
        self.assertEqual(config_hash(Config()), config_hash(Config()))
        cfg2 = Config(mass=MassConfig(gate_ppm=11.0))
        self.assertNotEqual(config_hash(Config()), config_hash(cfg2))


if __name__ == "__main__":
    unittest.main()
