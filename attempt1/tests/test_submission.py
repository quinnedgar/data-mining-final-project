import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from attempt1.src.casmi.contracts import CandidateSet, RankedCandidate
from attempt1.src.casmi.pipeline.submission import (
    FALLBACK_SMILES,
    MAX_ENTRIES,
    build_submission_rows,
    read_sample_ids,
    validate_submission,
    write_submission,
)


def _ranked(smiles: str, rank: int = 1) -> RankedCandidate:
    return RankedCandidate(
        smiles=smiles,
        inchikey14="",
        score=1.0 / rank,
        sources=("train",),
        rank=rank,
    )


def _candidate_set(smiles, cids, compat, priors) -> CandidateSet:
    n = len(smiles)
    return CandidateSet(
        candidate_ids=np.asarray(cids, dtype=np.int64),
        inchikey14s=np.array([""] * n, dtype=object),
        smiles=np.array(smiles, dtype=object),
        neutral_masses=np.zeros(n, dtype=np.float64),
        in_train=np.ones(n, dtype=bool),
        in_coconut=np.zeros(n, dtype=bool),
        in_pubchem=np.zeros(n, dtype=bool),
        ppm_devs=np.zeros(n, dtype=np.float64),
        mass_compat=np.asarray(compat, dtype=np.float64),
        priors=np.asarray(priors, dtype=np.float64),
        train_mask=np.ones(n, dtype=bool),
        external_mask=np.zeros(n, dtype=bool),
    )


class TestSubmissionWriter(unittest.TestCase):
    def test_build_dedupes_invalid_and_backfills(self):
        sample_ids = ["m1", "m2", "m3"]
        ranked = {
            "m1": [
                _ranked("CCO", 1),
                _ranked("OCC", 2),
                _ranked("not_a_smiles", 3),
                _ranked("O", 4),
            ],
            "m2": [],
        }
        candidates = {
            "m2": _candidate_set(
                ["CCN", "not_a_smiles", "CCO"],
                cids=[10, 11, 12],
                compat=[0.90, 0.95, 0.99],
                priors=[0.5, 0.5, 0.5],
            )
        }
        df, stats = build_submission_rows(sample_ids, ranked, candidates)

        self.assertEqual(df["molecule_id"].tolist(), sample_ids)
        entries = [row.split(";") for row in df["smiles"]]
        self.assertEqual(entries[0], ["CCO", "O"])
        self.assertEqual(entries[1], ["CCO", "CCN"])
        self.assertEqual(entries[2], [FALLBACK_SMILES])
        self.assertEqual(stats.fallback_rows, 1)
        self.assertEqual(stats.duplicate_removed, 1)
        self.assertEqual(stats.invalid_removed, 2)
        self.assertEqual(stats.backfilled, 2)
        self.assertEqual(stats.min_entries, 1)
        self.assertEqual(stats.max_entries, 2)
        self.assertEqual(validate_submission(df, sample_ids)["rows"], 3)

    def test_target_cap_and_duplicate_identity(self):
        sample_ids = ["m1"]
        ranked = {"m1": [_ranked("C" * n, n) for n in range(1, 31)]}
        df, _ = build_submission_rows(sample_ids, ranked)
        entries = df.loc[0, "smiles"].split(";")
        self.assertEqual(len(entries), MAX_ENTRIES)

        dup = {"m1": [_ranked("CCO", 1), _ranked("OCC", 2), _ranked("CCN", 3)]}
        df2, stats2 = build_submission_rows(sample_ids, dup)
        self.assertEqual(df2.loc[0, "smiles"], "CCO;CCN")
        self.assertEqual(stats2.duplicate_removed, 1)

    def test_validation_rejects_bad_rows(self):
        sample_ids = ["m1", "m2"]
        good = pd.DataFrame(
            {"molecule_id": sample_ids, "smiles": ["CCO", "CCN"]}
        )
        validate_submission(good, sample_ids)

        with self.assertRaises(ValueError):
            validate_submission(
                pd.DataFrame({"molecule_id": ["m2", "m1"], "smiles": ["CCO", "CCN"]}),
                sample_ids,
            )
        with self.assertRaises(ValueError):
            validate_submission(
                pd.DataFrame({"molecule_id": ["m1", "m1"], "smiles": ["CCO", "CCN"]}),
                sample_ids,
            )
        with self.assertRaises(ValueError):
            validate_submission(
                pd.DataFrame({"molecule_id": sample_ids, "smiles": ["CCO;OCC", "CCN"]}),
                sample_ids,
            )
        with self.assertRaises(ValueError):
            validate_submission(
                pd.DataFrame({"molecule_id": sample_ids, "smiles": ["not_a_smiles", "CCN"]}),
                sample_ids,
            )
        with self.assertRaises(ValueError):
            validate_submission(
                pd.DataFrame(
                    {
                        "molecule_id": sample_ids,
                        "smiles": [";".join(["C"] * (MAX_ENTRIES + 1)), "CCN"],
                    }
                ),
                sample_ids,
            )
        with self.assertRaises(ValueError):
            validate_submission(
                pd.DataFrame({"molecule_id": sample_ids, "smiles": [None, "CCN"]}),
                sample_ids,
            )

    def test_read_and_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = root / "sample_submission.csv"
            pd.DataFrame(
                {"molecule_id": ["m1", "m2"], "smiles": ["CCO", "CCO"]}
            ).to_csv(sample, index=False)
            self.assertEqual(read_sample_ids(str(sample)), ["m1", "m2"])

            out = root / "submission.csv"
            df = pd.DataFrame({"molecule_id": ["m1", "m2"], "smiles": ["CCO", "CCN"]})
            report = write_submission(df, str(out), ["m1", "m2"])
            self.assertTrue(out.exists())
            self.assertEqual(report["rows"], 2)
            written = pd.read_csv(out)
            self.assertEqual(written.columns.tolist(), ["molecule_id", "smiles"])
            self.assertEqual(written["molecule_id"].tolist(), ["m1", "m2"])

            duplicate_sample = root / "dup.csv"
            pd.DataFrame(
                {"molecule_id": ["m1", "m1"], "smiles": ["CCO", "CCO"]}
            ).to_csv(duplicate_sample, index=False)
            with self.assertRaises(ValueError):
                read_sample_ids(str(duplicate_sample))


if __name__ == "__main__":
    unittest.main()
