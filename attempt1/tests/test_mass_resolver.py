"""M1 tests: mass hypothesis clustering, reliability, and fallback."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from attempt1.src.casmi.config import Config
from attempt1.src.casmi.contracts import EncodedSpectrum, MoleculeQuery
from attempt1.src.casmi.pipeline.mass import resolve_mass_hypotheses

PROTON = 1.007276


def _spec(precursor_mz, adduct="[M+H]+", mode="positive", n=10):
    return EncodedSpectrum(
        spectrum_id=str(precursor_mz),
        peak_bins=np.arange(n, dtype=np.uint32) + 100,
        peak_intens=np.linspace(1.0, 0.2, n).astype(np.float32),
        loss_bins=np.arange(n, dtype=np.uint32) + 10,
        loss_intens=np.linspace(1.0, 0.2, n).astype(np.float32),
        precursor_mz=float(precursor_mz),
        adduct=adduct,
        ion_mode=mode,
        collision_energy=40.0,
    )


def _query(spectra):
    return MoleculeQuery(
        molecule_id="m",
        spectra=tuple(spectra),
        adducts=tuple(s.adduct for s in spectra),
        ion_modes=tuple(s.ion_mode for s in spectra),
        collision_energies=tuple(s.collision_energy for s in spectra),
        num_spectra=len(spectra),
    )


class TestMassResolver(unittest.TestCase):
    def setUp(self):
        self.config = Config()

    def test_single_cluster_main_and_reliable(self):
        masses = [300.0, 300.001, 300.002]
        spectra = [_spec(m + PROTON) for m in masses]
        hyps = resolve_mass_hypotheses(_query(spectra), self.config)
        self.assertEqual(len(hyps), 1)
        hyp = hyps[0]
        self.assertTrue(hyp.main)
        self.assertTrue(hyp.reliable)
        self.assertEqual(hyp.support, 3)
        self.assertAlmostEqual(hyp.neutral_mass, 300.001, places=4)
        self.assertEqual(set(hyp.spectra_assigned), {0, 1, 2})
        self.assertFalse(hyp.fallback)

    def test_two_clusters_second_kept_when_supported(self):
        masses = [300.0, 300.001, 300.002, 350.0, 350.001]
        spectra = [_spec(m + PROTON) for m in masses]
        hyps = resolve_mass_hypotheses(_query(spectra), self.config)
        self.assertEqual(len(hyps), 2)
        self.assertTrue(hyps[0].main)
        self.assertFalse(hyps[1].main)
        self.assertEqual(hyps[0].support, 3)
        self.assertEqual(hyps[1].support, 2)
        self.assertAlmostEqual(hyps[1].neutral_mass, 350.0005, places=4)

    def test_second_cluster_dropped_when_weak(self):
        masses = [300.0, 300.001, 300.002, 400.0]
        spectra = [_spec(m + PROTON) for m in masses]
        hyps = resolve_mass_hypotheses(_query(spectra), self.config)
        self.assertEqual(len(hyps), 1)
        self.assertEqual(hyps[0].support, 3)

    def test_single_common_adduct_is_reliable(self):
        hyps = resolve_mass_hypotheses(_query([_spec(301.007276)]), self.config)
        self.assertEqual(len(hyps), 1)
        self.assertTrue(hyps[0].reliable)

    def test_single_uncommon_adduct_is_not_reliable(self):
        # [M+Li]+ is a chemically valid but non-common adduct.
        hyps = resolve_mass_hypotheses(
            _query([_spec(306.941, adduct="[M+Li]+")]), self.config
        )
        self.assertEqual(len(hyps), 1)
        self.assertFalse(hyps[0].reliable)

    def test_unknown_adduct_falls_back_to_precursor(self):
        hyps = resolve_mass_hypotheses(
            _query([_spec(321.5, adduct="[M+???]+")]), self.config
        )
        self.assertEqual(len(hyps), 1)
        self.assertTrue(hyps[0].fallback)
        self.assertFalse(hyps[0].reliable)
        self.assertAlmostEqual(hyps[0].neutral_mass, 321.5)

    def test_mass_outside_range_falls_back(self):
        hyps = resolve_mass_hypotheses(_query([_spec(10.0)]), self.config)
        self.assertEqual(len(hyps), 1)
        self.assertTrue(hyps[0].fallback)

    def test_empty_query(self):
        self.assertEqual(resolve_mass_hypotheses(_query([]), self.config), [])


if __name__ == "__main__":
    unittest.main()
