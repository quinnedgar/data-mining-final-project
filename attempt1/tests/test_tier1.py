"""M1 tests: adduct families, cosine, reference selection, Tier 1 scoring."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from attempt1.src.casmi.contracts import CandidateSet, EncodedSpectrum, MoleculeQuery
from attempt1.src.casmi.ranking.spectral import (
    adduct_family,
    aggregate_candidate_score,
    cosine_binned,
    select_references,
)
from attempt1.src.casmi.tiers.tier1_train import (
    ReferenceIndex,
    Tier1Artifacts,
    Tier1Scorer,
)


def _meta(rows):
    return pd.DataFrame(rows).set_index("spectrum_idx", drop=False)


class TestSpectralPrimitives(unittest.TestCase):
    def test_adduct_family(self):
        self.assertEqual(adduct_family("[M+H]+"), "proton")
        self.assertEqual(adduct_family("[2M+H]+"), "proton")
        self.assertEqual(adduct_family("[M+Na]+"), "sodium")
        self.assertEqual(adduct_family("[2M+Na-2H]-"), "sodium")
        self.assertEqual(adduct_family("[M+NH4]+"), "ammonium")
        self.assertEqual(adduct_family("[M+K]+"), "potassium")
        self.assertEqual(adduct_family("[M+Cl]-"), "chloride")
        self.assertEqual(adduct_family("[M+CH2O2-H]-"), "formate")
        self.assertEqual(adduct_family("[M-H2O+H]+"), "waterloss")
        self.assertEqual(adduct_family("[M]+"), "molecular")

    def test_cosine_binned(self):
        b = np.array([100, 200, 300], dtype=np.uint32)
        i = np.array([1.0, 0.5, 0.25])
        self.assertAlmostEqual(cosine_binned(b, i, b, i), 1.0)
        self.assertEqual(cosine_binned(b, i, np.array([1, 2, 3]), i), 0.0)
        # Duplicate bins are aggregated before the dot product.
        dup = np.array([100, 100, 200], dtype=np.uint32)
        val = cosine_binned(dup, np.array([0.5, 0.5, 0.5]), b, np.array([1.0, 0.5, 0.0]))
        self.assertGreater(val, 0.0)

    def test_aggregate_candidate_score(self):
        self.assertAlmostEqual(aggregate_candidate_score([1.0]), 1.0)
        self.assertAlmostEqual(aggregate_candidate_score([1.0, 0.5]), 0.9)
        self.assertAlmostEqual(aggregate_candidate_score([0.2, 0.4, 0.6]), 0.56)
        self.assertEqual(aggregate_candidate_score([]), 0.0)


class TestReferenceSelection(unittest.TestCase):
    def setUp(self):
        self.meta = _meta(
            [
                {"spectrum_idx": 0, "precursor_mz": 301.0, "adduct": "[M+H]+",
                 "ionization_mode": "positive", "collision_energy": 40.0, "num_peaks": 20},
                {"spectrum_idx": 1, "precursor_mz": 301.0, "adduct": "[M+H]+",
                 "ionization_mode": "negative", "collision_energy": 40.0, "num_peaks": 50},
                {"spectrum_idx": 2, "precursor_mz": 323.0, "adduct": "[M+Na]+",
                 "ionization_mode": "positive", "collision_energy": 20.0, "num_peaks": 30},
                {"spectrum_idx": 3, "precursor_mz": 301.0, "adduct": "[M+H]+",
                 "ionization_mode": "positive", "collision_energy": 20.0, "num_peaks": 10},
            ]
        )
        self.query = [
            EncodedSpectrum(
                spectrum_id="q",
                peak_bins=np.array([100], dtype=np.uint32),
                peak_intens=np.array([1.0], dtype=np.float32),
                loss_bins=np.array([], dtype=np.uint32),
                loss_intens=np.array([], dtype=np.float32),
                precursor_mz=301.0,
                adduct="[M+H]+",
                ion_mode="positive",
                collision_energy=40.0,
            )
        ]

    def test_priority_without_cap(self):
        idx = np.array([0, 1, 2, 3])
        sel = select_references(
            self.query, idx, self.meta, np.ones(4, dtype=bool), max_refs=4
        )
        self.assertEqual(sel.tolist(), [0, 3, 2, 1])

    def test_cap_keeps_mode_and_family(self):
        idx = np.array([0, 2, 3])
        sel = select_references(
            self.query, idx, self.meta, np.ones(3, dtype=bool), max_refs=2
        )
        fams = {adduct_family(self.meta.loc[i, "adduct"]) for i in sel}
        self.assertEqual(fams, {"proton", "sodium"})
        self.assertIn(0, sel.tolist())


class TestTier1Scorer(unittest.TestCase):
    def _artifacts(self, tmp: Path):
        peaks_bin = np.array([100, 200, 100, 200, 150, 250], dtype=np.uint32)
        peaks_inten = np.array([1.0, 0.5, 1.0, 0.5, 1.0, 0.5], dtype=np.float16)
        peaks_offsets = np.array([0, 2, 4, 6], dtype=np.uint64)
        loss_bin = np.array([10, 20, 10, 20, 30, 40], dtype=np.uint32)
        loss_inten = np.array([1.0, 0.5, 1.0, 0.5, 1.0, 0.5], dtype=np.float16)
        loss_offsets = np.array([0, 2, 4, 6], dtype=np.uint64)
        for name, arr in [
            ("peaks_bin.npy", peaks_bin), ("peaks_inten.npy", peaks_inten),
            ("peaks_offsets.npy", peaks_offsets), ("loss_bin.npy", loss_bin),
            ("loss_inten.npy", loss_inten), ("loss_offsets.npy", loss_offsets),
        ]:
            np.save(tmp / name, arr)

        meta = _meta(
            [
                {"spectrum_idx": 0, "precursor_mz": 301.0, "adduct": "[M+H]+",
                 "ionization_mode": "positive", "collision_energy": 40.0, "num_peaks": 2},
                {"spectrum_idx": 1, "precursor_mz": 301.0, "adduct": "[M+H]+",
                 "ionization_mode": "positive", "collision_energy": 20.0, "num_peaks": 2},
                {"spectrum_idx": 2, "precursor_mz": 351.0, "adduct": "[M+H]+",
                 "ionization_mode": "positive", "collision_energy": 20.0, "num_peaks": 2},
            ]
        )
        ref = ReferenceIndex(
            keys=np.array(["AAA", "BBB"], dtype=object),
            offsets=np.array([0, 2, 3], dtype=np.uint64),
            spectrum_idx=np.array([0, 1, 2], dtype=np.uint32),
            reliable=np.array([True, True, True]),
        )
        return Tier1Artifacts(
            spectra_dir=tmp,
            ref_index=ref,
            meta=meta,
            precursor_mz=meta["precursor_mz"].to_numpy(dtype=np.float64),
            adduct=meta["adduct"].to_numpy(),
            ionization_mode=meta["ionization_mode"].to_numpy(),
            collision_energy=meta["collision_energy"].to_numpy(dtype=np.float64),
            num_peaks=meta["num_peaks"].to_numpy(dtype=np.float64),
            peaks_bin=peaks_bin,
            peaks_inten=peaks_inten,
            peaks_offsets=peaks_offsets,
            loss_bin=loss_bin,
            loss_inten=loss_inten,
            loss_offsets=loss_offsets,
        )

    def test_scoring_prefers_identical_reference(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            artifacts = self._artifacts(tmp)
            query = MoleculeQuery(
                molecule_id="m",
                spectra=(
                    EncodedSpectrum(
                        spectrum_id="q",
                        peak_bins=np.array([100, 200], dtype=np.uint32),
                        peak_intens=np.array([1.0, 0.5], dtype=np.float32),
                        loss_bins=np.array([10, 20], dtype=np.uint32),
                        loss_intens=np.array([1.0, 0.5], dtype=np.float32),
                        precursor_mz=301.0,
                        adduct="[M+H]+",
                        ion_mode="positive",
                        collision_energy=40.0,
                    ),
                ),
                adducts=("[M+H]+",),
                ion_modes=("positive",),
                collision_energies=(40.0,),
                num_spectra=1,
            )
            cands = CandidateSet(
                candidate_ids=np.array([0, 1]),
                inchikey14s=np.array(["AAA", "BBB"], dtype=object),
                smiles=np.array(["CC", "CCC"], dtype=object),
                neutral_masses=np.array([300.0, 350.0]),
                in_train=np.array([True, True]),
                in_coconut=np.array([False, False]),
                in_pubchem=np.array([False, False]),
                ppm_devs=np.array([0.0, 0.0]),
                mass_compat=np.array([1.0, 1.0]),
                priors=np.array([0.5, 0.5]),
                train_mask=np.array([True, True]),
                external_mask=np.array([False, False]),
            )
            result = Tier1Scorer(max_refs=40).score(query, cands, artifacts)
            self.assertEqual(result.candidate_ids.tolist(), [0, 1])
            self.assertAlmostEqual(float(result.raw_scores[0]), 1.0, places=6)
            self.assertLess(float(result.raw_scores[1]), 0.3)


class TestReferenceIndex(unittest.TestCase):
    def test_load_and_get(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ref.npz"
            np.savez_compressed(
                path,
                keys=np.array(["AAA", "BBB"], dtype=object),
                offsets=np.array([0, 2, 3], dtype=np.uint64),
                spectrum_idx=np.array([5, 6, 7], dtype=np.uint32),
                reliable=np.array([True, False, True]),
            )
            ref = ReferenceIndex.load(str(path))
            self.assertTrue(ref.has("AAA"))
            idx, reliable = ref.get("AAA")
            self.assertEqual(idx.tolist(), [5, 6])
            self.assertEqual(reliable.tolist(), [True, False])
            idx, _ = ref.get("ZZZ")
            self.assertEqual(len(idx), 0)

            excluded = ReferenceIndex.load(str(path), exclude_keys={"AAA"})
            self.assertFalse(excluded.has("AAA"))


if __name__ == "__main__":
    unittest.main()
