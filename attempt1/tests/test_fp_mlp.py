"""TASK 10 tests: fp-MLP featurizer parity, numpy forward, scoring, fusion."""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from attempt1.src.casmi.config import FusionConfig
from attempt1.src.casmi.contracts import CandidateSet, EncodedSpectrum, TierResult
from attempt1.src.casmi.features.fp_mlp import (
    FPMLP, N_META, N_PEAK, N_TOKENS, meta_tokens, score_candidates,
    tokens_from_csr, tokens_from_spectra,
)
from attempt1.src.casmi.ranking.fusion import fuse_and_rank


def _load_train_script():
    path = ROOT / "attempt1" / "scripts" / "08_train_fp_mlp.py"
    spec = importlib.util.spec_from_file_location("train_fp_mlp", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SPECTRA = [
    # (peak_bins@0.01Da, intens, loss_bins@0.02Da, intens, prec, adduct, mode, ce)
    ([10000, 10001, 20050, 160000], [1.0, 0.5, 0.25, 0.9], [500, 501, 30000], [0.3, 0.2, 0.9],
     301.1, "[M+H]+", "positive", 20.0),
    ([5000], [1.0], [], [], 155.0, "[2M+Na]+", "positive", None),
    ([12345, 22222], [0.4, 0.8], [1000], [1.0], 450.2, "[M-H]-", "negative", 60.0),
]


def _encoded():
    return [
        EncodedSpectrum(
            spectrum_id=f"s{i}",
            peak_bins=np.array(pb, dtype=np.uint32),
            peak_intens=np.array(pi, dtype=np.float32),
            loss_bins=np.array(lb, dtype=np.uint32),
            loss_intens=np.array(li, dtype=np.float32),
            precursor_mz=prec, adduct=add, ion_mode=mode, collision_energy=ce,
        )
        for i, (pb, pi, lb, li, prec, add, mode, ce) in enumerate(SPECTRA)
    ]


def _csr():
    def pack(col_b, col_i):
        bins = np.concatenate([np.array(s[col_b], dtype=np.uint32) for s in SPECTRA])
        inten = np.concatenate([np.array(s[col_i], dtype=np.float32) for s in SPECTRA])
        off = np.concatenate([[0], np.cumsum([len(s[col_b]) for s in SPECTRA])])
        return bins, inten, off
    pb, pi, po = pack(0, 1)
    lb, li, lo = pack(2, 3)
    return dict(peaks_bin=pb, peaks_inten=pi, peaks_offsets=po,
                loss_bin=lb, loss_inten=li, loss_offsets=lo)


class TestFeaturizer(unittest.TestCase):
    def test_train_and_inference_paths_match(self):
        meta_df = pd.DataFrame({
            "ionization_mode": [s[6] for s in SPECTRA],
            "adduct": [s[5] for s in SPECTRA],
            "collision_energy": [s[7] for s in SPECTRA],
            "precursor_mz": [s[4] for s in SPECTRA],
        })
        train_meta = _load_train_script().meta_matrix(meta_df)
        infer_meta = np.stack([meta_tokens(s[6], s[5], s[7], s[4]) for s in SPECTRA])
        np.testing.assert_array_equal(train_meta, infer_meta)

        a = tokens_from_csr(np.arange(3), meta=train_meta, **_csr())
        b = tokens_from_spectra(_encoded())
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-6)

    def test_token_ranges_and_normalisation(self):
        idx, w, off = tokens_from_spectra(_encoded())
        self.assertTrue((idx >= 0).all() and (idx < N_TOKENS).all())
        # peak at 1600 Da (bin 160000) is beyond PEAK_MAX and dropped
        self.assertNotIn(16000, idx[: off[1]].tolist())
        # duplicate 0.1 Da bins merged; peak part of spectrum 0 is unit-norm
        s0_idx, s0_w = idx[: off[1]], w[: off[1]]
        peaks = s0_idx < N_PEAK
        self.assertAlmostEqual(float(np.sum(s0_w[peaks] ** 2)), 1.0, places=5)
        self.assertEqual(len(set(s0_idx.tolist())), len(s0_idx))
        self.assertEqual(sum(1 for t in meta_tokens("positive", "[M+H]+", 20.0, 300.0) if t >= 0), N_META - 1)


class TestModelAndScoring(unittest.TestCase):
    def test_numpy_forward_shapes(self):
        rng = np.random.default_rng(0)
        H, B = 8, 16
        model = FPMLP(
            rng.normal(size=(N_TOKENS, H)).astype(np.float32), np.zeros(H, np.float32),
            rng.normal(size=(H, H)).astype(np.float32), np.zeros(H, np.float32),
            rng.normal(size=(H, B)).astype(np.float32), np.zeros(B, np.float32),
        )
        probs = model.predict_spectra(_encoded())
        self.assertEqual(probs.shape, (B,))
        self.assertTrue(((probs > 0) & (probs < 1)).all())

    def test_score_prefers_matching_bits(self):
        probs = np.array([0.9, 0.9, 0.1, 0.1])
        cands = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0]])
        for method in ("loglik", "tanimoto", "cosine"):
            s = score_candidates(probs, cands, method)
            self.assertEqual(int(np.argmax(s)), 0, method)
            self.assertLess(s[1], s[2], method)


class TestFusionFP(unittest.TestCase):
    def test_fp_channel_breaks_mass_ties(self):
        n = 3
        cands = CandidateSet(
            candidate_ids=np.arange(n), inchikey14s=np.array(["A", "B", "C"], dtype=object),
            smiles=np.array(["C", "CC", "CCC"], dtype=object),
            neutral_masses=np.full(n, 100.0), in_train=np.zeros(n, bool),
            in_coconut=np.ones(n, bool), in_pubchem=np.zeros(n, bool),
            ppm_devs=np.zeros(n), mass_compat=np.ones(n), priors=np.zeros(n),
            train_mask=np.zeros(n, bool), external_mask=np.ones(n, bool),
        )
        # log-likelihood raw scores are negative: must not be gated to zero
        fp = TierResult("fp", np.arange(n), np.array([-50.0, -10.0, -30.0]))
        cfg = FusionConfig(mode="hybrid", w_t1=0, w_t2=0, w_mass=0.0, w_prior=0, w_fp=1.0)
        ranked = fuse_and_rank([fp], cands, cfg)
        self.assertEqual([r.inchikey14 for r in ranked], ["B", "C", "A"])
        self.assertIn("fp", ranked[0].sources)


if __name__ == "__main__":
    unittest.main()
