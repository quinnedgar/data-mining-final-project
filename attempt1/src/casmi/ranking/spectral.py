"""
Spectral scoring primitives for Tier 1 (C7).

All components are in [0, 1]; the weighted sum uses the C7 defaults.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from ..contracts import EncodedSpectrum


@dataclass(frozen=True)
class Tier1Weights:
    w_peak: float = 0.55
    w_loss: float = 0.20
    w_prec: float = 0.10
    w_mode: float = 0.05
    w_adduct: float = 0.10

    def total(self) -> float:
        return self.w_peak + self.w_loss + self.w_prec + self.w_mode + self.w_adduct


DEFAULT_WEIGHTS = Tier1Weights()


def adduct_family(adduct: str) -> str:
    """Coarse adduct family used for mode/adduct matching."""
    if not isinstance(adduct, str) or not adduct:
        return "unknown"
    a = adduct.replace(" ", "")
    # Multimers share the family of their monomer adduct.
    for prefix in ("3M", "2M"):
        if a.startswith("[" + prefix):
            a = "[" + "M" + a[len(prefix) + 1 :]
            break
    if "Na" in a:
        return "sodium"
    if "NH4" in a:
        return "ammonium"
    if a.startswith("[M+K]") or "+K" in a:
        return "potassium"
    if "Cl" in a:
        return "chloride"
    if "CH2O2" in a:
        return "formate"
    if "C2H4O2" in a:
        return "acetate"
    if "H2O" in a:
        return "waterloss"
    if a in ("[M]+", "[M]-", "[M]"):
        return "molecular"
    if "+H" in a or "-H" in a or "+2H" in a or "-2H" in a:
        return "proton"
    return a


def cosine_binned(
    bins_a: np.ndarray,
    intens_a: np.ndarray,
    bins_b: np.ndarray,
    intens_b: np.ndarray,
) -> float:
    """Exact-bin cosine similarity with per-bin intensity aggregation."""
    if len(bins_a) == 0 or len(bins_b) == 0:
        return 0.0

    ua, inv_a = np.unique(np.asarray(bins_a), return_inverse=True)
    va = np.bincount(inv_a, weights=np.asarray(intens_a, dtype=np.float64))
    ub, inv_b = np.unique(np.asarray(bins_b), return_inverse=True)
    vb = np.bincount(inv_b, weights=np.asarray(intens_b, dtype=np.float64))

    norm_a = float(np.dot(va, va))
    norm_b = float(np.dot(vb, vb))
    if norm_a <= 0 or norm_b <= 0:
        return 0.0

    common, ia, ib = np.intersect1d(ua, ub, assume_unique=True, return_indices=True)
    if len(common) == 0:
        return 0.0
    dot = float(np.dot(va[ia], vb[ib]))
    return float(dot / np.sqrt(norm_a * norm_b))


def precursor_match(ppm: float, sigma_ppm: float = 15.0) -> float:
    if ppm is None or not np.isfinite(ppm):
        return 0.0
    return float(np.exp(-0.5 * (ppm / sigma_ppm) ** 2))


def precursor_ppm(precursor_q: float, precursor_r: float) -> float:
    if (
        precursor_q is None
        or precursor_r is None
        or not np.isfinite(precursor_q)
        or not np.isfinite(precursor_r)
        or precursor_r == 0
    ):
        return float("nan")
    return float(1e6 * (precursor_q - precursor_r) / precursor_r)


def spectrum_similarity(
    query: EncodedSpectrum,
    ref_bins: np.ndarray,
    ref_intens: np.ndarray,
    ref_loss_bins: np.ndarray,
    ref_loss_intens: np.ndarray,
    ref_precursor_mz: float,
    ref_adduct: str,
    ref_mode: str,
    weights: Tier1Weights = DEFAULT_WEIGHTS,
) -> float:
    """Weighted C7 spectrum-to-spectrum score."""
    peak_cos = cosine_binned(query.peak_bins, query.peak_intens, ref_bins, ref_intens)
    loss_cos = cosine_binned(
        query.loss_bins, query.loss_intens, ref_loss_bins, ref_loss_intens
    )
    prec = precursor_match(precursor_ppm(query.precursor_mz, ref_precursor_mz))
    mode = 1.0 if query.ion_mode == ref_mode else 0.0
    adduct = 1.0 if adduct_family(query.adduct) == adduct_family(ref_adduct) else 0.0
    return float(
        weights.w_peak * peak_cos
        + weights.w_loss * loss_cos
        + weights.w_prec * prec
        + weights.w_mode * mode
        + weights.w_adduct * adduct
    )


def _ce_distance(query_ces: Sequence[float], ref_ce: float) -> float:
    if not np.isfinite(ref_ce) or not query_ces:
        return float("inf")
    return float(min(abs(ref_ce - ce) for ce in query_ces))


def select_references(
    query_spectra: Sequence[EncodedSpectrum],
    ref_indices: np.ndarray,
    meta: pd.DataFrame,
    reliable: np.ndarray,
    max_refs: int,
) -> np.ndarray:
    """Choose up to ``max_refs`` reference spectra for a candidate (C7 step 2).

    Priority: reliable, same ion mode, same adduct family, closest CE, then
    highest peak count. At least one reference per observed (mode, family)
    group is retained when the cap permits.
    """
    ref_indices = np.asarray(ref_indices, dtype=np.int64)
    if len(ref_indices) == 0 or max_refs <= 0:
        return np.array([], dtype=np.int64)

    rows = meta.loc[ref_indices]
    q_modes = {s.ion_mode for s in query_spectra}
    q_families = {adduct_family(s.adduct) for s in query_spectra}
    q_ces = [
        float(s.collision_energy)
        for s in query_spectra
        if s.collision_energy is not None and np.isfinite(s.collision_energy)
    ]

    modes = rows["ionization_mode"].fillna("").to_numpy()
    families = np.array([adduct_family(a) for a in rows["adduct"].fillna("")], dtype=object)
    ces = rows["collision_energy"].to_numpy(dtype=np.float64)
    peaks = rows["num_peaks"].fillna(0).to_numpy(dtype=np.float64)
    groups = np.array(
        [f"{m}|{f}" for m, f in zip(modes, families)], dtype=object
    )

    reliable = np.asarray(reliable, dtype=bool)
    if len(reliable) != len(ref_indices):
        reliable = np.ones(len(ref_indices), dtype=bool)

    def key(pos: int):
        ce_dist = _ce_distance(q_ces, ces[pos])
        ce_key = ce_dist if np.isfinite(ce_dist) else 1e9
        return (
            0 if modes[pos] in q_modes else 1,
            0 if families[pos] in q_families else 1,
            0 if reliable[pos] else 1,
            ce_key,
            -peaks[pos],
            int(ref_indices[pos]),
        )

    order = sorted(range(len(ref_indices)), key=key)
    if len(order) <= max_refs:
        return ref_indices[np.array(order, dtype=np.int64)]

    selected = order[:max_refs]
    covered = {groups[i] for i in selected}
    all_groups = set(groups.tolist())

    for group in sorted(all_groups - covered):
        best = next((i for i in order if groups[i] == group), None)
        if best is None or best in selected:
            continue
        if len(selected) < max_refs:
            selected.append(best)
            continue
        counts = {g: sum(1 for i in selected if groups[i] == g) for g in covered}
        droppable = [i for i in reversed(selected) if counts[groups[i]] > 1]
        if droppable:
            selected.remove(droppable[0])
            selected.append(best)
            covered = {groups[i] for i in selected}

    return ref_indices[np.array(selected, dtype=np.int64)]


def aggregate_candidate_score(per_query_scores: Sequence[float]) -> float:
    """Molecule score: 0.6*max + 0.4*mean(top-2 query scores)."""
    if len(per_query_scores) == 0:
        return 0.0
    scores = np.sort(np.asarray(per_query_scores, dtype=np.float64))[::-1]
    top2 = scores[:2]
    return float(0.6 * scores[0] + 0.4 * float(top2.mean()))
