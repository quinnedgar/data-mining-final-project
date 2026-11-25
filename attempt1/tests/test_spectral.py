"""M0 tests: spectrum encoding determinism, binning, and cosine self-match."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from attempt1.src.casmi.config import FeatureConfig
from attempt1.src.casmi.features.spectrum import SpectrumEncoder, cosine_similarity


MZ = np.array([50.0, 100.0, 150.0, 200.0])
INTENSITY = np.array([0.2, 1.0, 0.5, 0.1])


class TestSpectral(unittest.TestCase):
    def setUp(self):
        self.config = FeatureConfig()
        self.encoder = SpectrumEncoder(self.config)

    def _encode(self, mz=MZ, intensity=INTENSITY, precursor_mz=250.0):
        return self.encoder.encode_spectrum(
            mz=np.array(mz),
            intensity=np.array(intensity),
            precursor_mz=precursor_mz,
            adduct="[M+H]+",
            ion_mode="positive",
            collision_energy=35.0,
            spectrum_id="test",
        )

    def test_self_match_cosine_is_one(self):
        enc = self._encode()
        cos = cosine_similarity(enc.peak_bins, enc.peak_intens, enc.peak_bins, enc.peak_intens)
        self.assertAlmostEqual(cos, 1.0, places=6)

    def test_encoding_is_deterministic(self):
        a = self._encode()
        b = self._encode()
        np.testing.assert_array_equal(a.peak_bins, b.peak_bins)
        np.testing.assert_array_equal(a.peak_intens, b.peak_intens)
        np.testing.assert_array_equal(a.loss_bins, b.loss_bins)
        np.testing.assert_array_equal(a.loss_intens, b.loss_intens)

    def test_peak_bins_match_floor(self):
        enc = self._encode()
        expected = np.floor(np.sort(MZ) / self.config.bin_width_da).astype(np.uint32)
        np.testing.assert_array_equal(enc.peak_bins, expected)

    def test_loss_bins_from_precursor(self):
        enc = self._encode(precursor_mz=250.0)
        expected_losses = 250.0 - np.sort(MZ)  # [200, 150, 100, 50]
        expected = np.floor(expected_losses / self.config.loss_bin_width_da).astype(np.uint32)
        np.testing.assert_array_equal(enc.loss_bins, expected)

    def test_duplicate_spectrum_has_high_cosine(self):
        a = self._encode()
        b = self._encode(intensity=np.array([0.2, 0.95, 0.52, 0.1]))
        cos = cosine_similarity(a.peak_bins, a.peak_intens, b.peak_bins, b.peak_intens)
        self.assertGreater(cos, 0.99)

    def test_disjoint_spectra_have_zero_cosine(self):
        a = self._encode()
        b = self._encode(mz=np.array([300.0, 310.0]), intensity=np.array([1.0, 1.0]))
        cos = cosine_similarity(a.peak_bins, a.peak_intens, b.peak_bins, b.peak_intens)
        self.assertEqual(cos, 0.0)

    def test_max_peaks_cap_enforced(self):
        config = FeatureConfig(max_peaks=5)
        encoder = SpectrumEncoder(config)
        rng = np.random.default_rng(42)
        enc = encoder.encode_spectrum(
            mz=np.linspace(50, 200, 50),
            intensity=rng.random(50) + 0.1,
            precursor_mz=250.0,
            adduct="[M+H]+",
            ion_mode="positive",
        )
        self.assertLessEqual(len(enc.peak_bins), 5)

    def test_bins_sorted_ascending(self):
        enc = self._encode(mz=np.array([200.0, 50.0, 150.0, 100.0]))
        self.assertTrue(np.all(np.diff(enc.peak_bins) >= 0))


if __name__ == "__main__":
    unittest.main()
