"""
Spectrum -> Morgan fingerprint MLP (TASK 10, CLAUDE.md plan item C).

Shared by training (``scripts/08_train_fp_mlp.py``, torch) and inference
(numpy only, so the Kaggle notebook needs no torch).

Input: a sparse "bag of tokens" per spectrum
  * fragment peaks, 0.1 Da bins up to 1500 Da (sqrt intensity, L2-normalised),
  * neutral losses, 0.1 Da bins up to 500 Da (L2-normalised),
  * metadata tokens: ion mode, adduct family, multimer flag, CE bucket,
    precursor m/z bucket (weight 1).
Model: EmbeddingBag(sum) -> ReLU -> Linear -> ReLU -> Linear(2048 logits).
A molecule's fingerprint is the mean predicted bit probability over its spectra.
Candidates are scored against it (log-likelihood, Tanimoto or cosine).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..ranking.spectral import adduct_family

PEAK_INPUT_BIN_DA = 0.01  # corpus peak_bins resolution
LOSS_INPUT_BIN_DA = 0.02  # corpus loss_bins resolution
TOKEN_BIN_DA = 0.1
PEAK_MAX_DA = 1500.0
LOSS_MAX_DA = 500.0

N_PEAK = int(round(PEAK_MAX_DA / TOKEN_BIN_DA))  # 15000
N_LOSS = int(round(LOSS_MAX_DA / TOKEN_BIN_DA))  # 5000
PEAK_DIV = int(round(TOKEN_BIN_DA / PEAK_INPUT_BIN_DA))  # 10
LOSS_DIV = int(round(TOKEN_BIN_DA / LOSS_INPUT_BIN_DA))  # 5

ADDUCT_FAMILIES = (
    "proton", "sodium", "ammonium", "potassium", "chloride", "formate",
    "acetate", "waterloss", "molecular", "unknown", "other",
)
CE_EDGES = (15.0, 25.0, 35.0, 50.0, 70.0)  # + "missing" bucket
PREC_BUCKET_DA = 25.0
N_PREC = 80

MODE_OFFSET = N_PEAK + N_LOSS
ADDUCT_OFFSET = MODE_OFFSET + 2
MULTIMER_OFFSET = ADDUCT_OFFSET + len(ADDUCT_FAMILIES)
CE_OFFSET = MULTIMER_OFFSET + 1
PREC_OFFSET = CE_OFFSET + len(CE_EDGES) + 2
N_TOKENS = PREC_OFFSET + N_PREC
N_META = 5


def meta_tokens(
    ion_mode: Optional[str],
    adduct: Optional[str],
    collision_energy: Optional[float],
    precursor_mz: Optional[float],
) -> np.ndarray:
    """Metadata token ids for one spectrum (-1 = absent)."""
    out = np.full(N_META, -1, dtype=np.int64)
    mode = str(ion_mode or "").lower()
    if mode.startswith("pos"):
        out[0] = MODE_OFFSET
    elif mode.startswith("neg"):
        out[0] = MODE_OFFSET + 1
    fam = adduct_family(adduct) if isinstance(adduct, str) else "unknown"
    if fam not in ADDUCT_FAMILIES:
        fam = "other"
    out[1] = ADDUCT_OFFSET + ADDUCT_FAMILIES.index(fam)
    a = str(adduct or "").replace(" ", "")
    if a.startswith("[2M") or a.startswith("[3M"):
        out[2] = MULTIMER_OFFSET
    if collision_energy is None or not np.isfinite(collision_energy):
        out[3] = CE_OFFSET + len(CE_EDGES) + 1
    else:
        out[3] = CE_OFFSET + int(np.searchsorted(CE_EDGES, abs(float(collision_energy))))
    if precursor_mz is not None and np.isfinite(precursor_mz) and precursor_mz > 0:
        out[4] = PREC_OFFSET + min(int(precursor_mz // PREC_BUCKET_DA), N_PREC - 1)
    return out


def _gather(starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flat positions for CSR segments and the owning segment of each."""
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    lengths = np.maximum(ends - starts, 0)
    total = int(lengths.sum())
    if total == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    seg = np.repeat(np.arange(len(starts), dtype=np.int64), lengths)
    first = np.cumsum(lengths) - lengths
    pos = np.arange(total, dtype=np.int64) - np.repeat(first, lengths) + np.repeat(
        starts, lengths
    )
    return pos, seg


def _bag(sample: np.ndarray, token: np.ndarray, weight: np.ndarray, n: int):
    """Sum duplicate tokens per sample and L2-normalise each sample's bag."""
    if len(token) == 0:
        return sample, token, weight
    key = sample * N_TOKENS + token
    uniq, inv = np.unique(key, return_inverse=True)
    w = np.bincount(inv, weights=weight).astype(np.float64)
    s = uniq // N_TOKENS
    t = uniq % N_TOKENS
    norms = np.sqrt(np.bincount(s, weights=w * w, minlength=n))
    w = w / np.maximum(norms[s], 1e-12)
    return s, t, w


def tokens_from_csr(
    rows: np.ndarray,
    peaks_bin, peaks_inten, peaks_offsets,
    loss_bin, loss_inten, loss_offsets,
    meta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Token bags for corpus spectra ``rows``.

    ``meta`` is the ``(len(rows), N_META)`` metadata-token matrix for those rows.
    Returns ``(indices, weights, offsets)`` in EmbeddingBag layout.
    """
    rows = np.asarray(rows, dtype=np.int64)
    n = len(rows)
    p_pos, p_seg = _gather(
        np.asarray(peaks_offsets[rows]), np.asarray(peaks_offsets[rows + 1])
    )
    l_pos, l_seg = _gather(
        np.asarray(loss_offsets[rows]), np.asarray(loss_offsets[rows + 1])
    )
    return _assemble(
        n,
        np.asarray(peaks_bin[p_pos]), np.asarray(peaks_inten[p_pos]), p_seg,
        np.asarray(loss_bin[l_pos]), np.asarray(loss_inten[l_pos]), l_seg,
        np.asarray(meta, dtype=np.int64),
    )


def _assemble(n, pb, pi, p_seg, lb, li, l_seg, meta):
    pt = (np.asarray(pb, dtype=np.int64) // PEAK_DIV)
    pk = pt < N_PEAK
    ps, ptok, pw = _bag(p_seg[pk], pt[pk], np.asarray(pi, dtype=np.float64)[pk], n)

    lt = (np.asarray(lb, dtype=np.int64) // LOSS_DIV)
    lk = (lt > 0) & (lt < N_LOSS)
    ls, ltok, lw = _bag(l_seg[lk], lt[lk] + N_PEAK, np.asarray(li, dtype=np.float64)[lk], n)

    m_seg = np.repeat(np.arange(n, dtype=np.int64), meta.shape[1])
    m_tok = meta.reshape(-1)
    mk = m_tok >= 0
    samples = np.concatenate([ps, ls, m_seg[mk]])
    tokens = np.concatenate([ptok, ltok, m_tok[mk]])
    weights = np.concatenate([pw, lw, np.ones(int(mk.sum()))])
    order = np.argsort(samples, kind="stable")
    samples, tokens, weights = samples[order], tokens[order], weights[order]
    offsets = np.searchsorted(samples, np.arange(n, dtype=np.int64))
    return tokens.astype(np.int64), weights.astype(np.float32), offsets.astype(np.int64)


def tokens_from_spectra(spectra: Sequence) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Token bags for ``EncodedSpectrum`` objects (inference path)."""
    n = len(spectra)
    pb = [np.asarray(s.peak_bins) for s in spectra]
    pi = [np.asarray(s.peak_intens, dtype=np.float64) for s in spectra]
    lb = [np.asarray(s.loss_bins) for s in spectra]
    li = [np.asarray(s.loss_intens, dtype=np.float64) for s in spectra]
    p_seg = np.repeat(np.arange(n), [len(x) for x in pb])
    l_seg = np.repeat(np.arange(n), [len(x) for x in lb])
    meta = np.stack(
        [
            meta_tokens(s.ion_mode, s.adduct, s.collision_energy, s.precursor_mz)
            for s in spectra
        ]
    ) if n else np.zeros((0, N_META), dtype=np.int64)
    cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.array([], dtype=dt)
    return _assemble(
        n,
        cat(pb, np.int64), cat(pi, np.float64), p_seg,
        cat(lb, np.int64), cat(li, np.float64), l_seg,
        meta,
    )


@dataclass
class FPMLP:
    """Numpy forward pass of the trained MLP (weights exported from torch)."""

    emb: np.ndarray  # (N_TOKENS, H1)
    b1: np.ndarray
    w2: np.ndarray  # (H1, H2)
    b2: np.ndarray
    w3: np.ndarray  # (H2, n_bits)
    b3: np.ndarray

    @classmethod
    def load(cls, path: str) -> "FPMLP":
        d = np.load(path)
        f = lambda k: np.asarray(d[k], dtype=np.float32)
        model = cls(f("emb"), f("b1"), f("w2"), f("b2"), f("w3"), f("b3"))
        if model.emb.shape[0] != N_TOKENS:
            raise ValueError(
                f"model expects {model.emb.shape[0]} tokens, featurizer has {N_TOKENS}"
            )
        return model

    def logits(self, indices, weights, offsets) -> np.ndarray:
        n = len(offsets)
        h = np.zeros((n, self.emb.shape[1]), dtype=np.float32)
        if len(indices):
            seg = np.searchsorted(offsets, np.arange(len(indices)), side="right") - 1
            np.add.at(h, seg, self.emb[indices] * weights[:, None])
        h = np.maximum(h + self.b1, 0.0)
        h = np.maximum(h @ self.w2 + self.b2, 0.0)
        return h @ self.w3 + self.b3

    def predict_spectra(self, spectra: Sequence) -> np.ndarray:
        """Mean bit probability over a molecule's spectra, shape ``(n_bits,)``."""
        idx, w, off = tokens_from_spectra(spectra)
        z = self.logits(idx, w, off)
        return (1.0 / (1.0 + np.exp(-z))).mean(axis=0)


def score_candidates(
    probs: np.ndarray, candidate_bits: np.ndarray, method: str = "loglik"
) -> np.ndarray:
    """Similarity between a predicted bit-probability vector and 0/1 candidates."""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    c = np.asarray(candidate_bits, dtype=np.float64)
    if c.ndim == 1:
        c = c[None, :]
    if method == "loglik":
        q = np.clip(p, 1e-3, 1 - 1e-3)
        return c @ np.log(q) + (1.0 - c) @ np.log(1.0 - q)
    if method == "tanimoto":
        inter = c @ p
        return inter / np.maximum(c.sum(axis=1) + p.sum() - inter, 1e-12)
    if method == "cosine":
        return (c @ p) / np.maximum(
            np.linalg.norm(c, axis=1) * np.linalg.norm(p), 1e-12
        )
    raise ValueError(f"unknown fp score method {method}")


def default_model_path(artifact_root: str, relative: str) -> Path:
    path = Path(relative)
    return path if path.is_absolute() else Path(artifact_root) / path
