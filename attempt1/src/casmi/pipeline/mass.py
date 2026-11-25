"""
Mass hypothesis resolution for one molecule's spectra (C5).

Uses the validated adduct/neutral-mass helpers in ``output/scripts/schema.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import Config
from ..contracts import EncodedSpectrum, MassHypothesis, MoleculeQuery

_SCHEMA_DIR = Path(__file__).resolve().parents[4] / "output" / "scripts"
if str(_SCHEMA_DIR) not in sys.path:
    sys.path.insert(0, str(_SCHEMA_DIR))

from schema import compute_neutral_mass  # noqa: E402

COMMON_ADDUCTS = {
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[2M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[2M+H]+",
    "[2M-H]-",
    "[M]+",
    "[M]-",
    "[M+Cl]-",
    "[M+CH2O2-H]-",
    "[M+C2H4O2-H]-",
}


def spectrum_evidence(encoded: EncodedSpectrum) -> float:
    """Peak-count times top-5 intensity fraction (on the encoded intensities)."""
    n = len(encoded.peak_intens)
    if n == 0:
        return 0.0
    inten = np.asarray(encoded.peak_intens, dtype=np.float64)
    total = float(inten.sum())
    if total <= 0:
        return 0.0
    top5 = np.sort(inten)[-5:]
    return float(n * (top5.sum() / total))


def _adduct_common_weight(adduct: str) -> float:
    return 1.0 if adduct in COMMON_ADDUCTS else 0.4


def _cluster_masses(
    masses: np.ndarray, cluster_ppm: float
) -> list[np.ndarray]:
    """Greedy single-linkage clustering on sorted masses."""
    if len(masses) == 0:
        return []
    order = np.argsort(masses, kind="mergesort")
    sorted_masses = masses[order]
    clusters: list[list[int]] = [[int(order[0])]]
    for pos in range(1, len(sorted_masses)):
        prev = sorted_masses[pos - 1]
        gap_ppm = 1e6 * (sorted_masses[pos] - prev) / prev if prev > 0 else np.inf
        idx = int(order[pos])
        if gap_ppm <= cluster_ppm:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])
    return [np.array(c, dtype=np.int64) for c in clusters]


def resolve_mass_hypotheses(
    query: MoleculeQuery,
    config: Config,
) -> list[MassHypothesis]:
    """Resolve a molecule's spectra into up to ``max_hypotheses`` neutral masses."""
    mcfg = config.mass
    spectra = query.spectra
    n = len(spectra)
    if n == 0:
        return []

    neutral = np.full(n, np.nan, dtype=np.float64)
    for i, spec in enumerate(spectra):
        try:
            nm = compute_neutral_mass(float(spec.precursor_mz), spec.adduct)
        except Exception:
            nm = None
        if nm is not None and np.isfinite(nm) and mcfg.min_mass <= nm <= mcfg.max_mass:
            neutral[i] = float(nm)

    finite_idx = np.flatnonzero(np.isfinite(neutral))
    if len(finite_idx) == 0:
        precursors = np.array([s.precursor_mz for s in spectra], dtype=np.float64)
        precursors = precursors[np.isfinite(precursors)]
        if len(precursors) == 0:
            return []
        # Explicit fallback: unreliable gating reference, flagged for reporting.
        return [
            MassHypothesis(
                neutral_mass=float(np.median(precursors)),
                support=n,
                main=True,
                reliable=False,
                spectra_assigned=tuple(range(n)),
                fallback=True,
            )
        ]

    finite_masses = neutral[finite_idx]
    clusters = _cluster_masses(finite_masses, mcfg.cluster_ppm)
    centers = np.array(
        [float(np.median(finite_masses[c])) for c in clusters], dtype=np.float64
    )

    # Assign every finite spectrum to its nearest cluster center.
    assigned: list[list[int]] = [[] for _ in clusters]
    for pos, spec_idx in enumerate(finite_idx):
        dist = np.abs(centers - neutral[spec_idx])
        nearest = int(np.argmin(dist))
        assigned[nearest].append(int(spec_idx))

    median_all = float(np.median(finite_masses))
    evidence = np.array([spectrum_evidence(s) for s in spectra], dtype=np.float64)
    hass = np.array(
        [_adduct_common_weight(s.adduct) for s in spectra], dtype=np.float64
    )

    max_evidence = max(
        (float(evidence[a].sum()) for a in assigned if len(a)), default=0.0
    )
    max_support = max((len(a) for a in assigned), default=1)

    scored = []
    for ci, members in enumerate(assigned):
        support = len(members)
        if support == 0:
            continue
        if max_evidence > 0:
            evidence_norm = float(evidence[members].sum()) / max_evidence
        else:
            evidence_norm = 0.0
        adduct_common = float(hass[members].mean())
        ppm_to_median = (
            1e6 * abs(centers[ci] - median_all) / median_all if median_all > 0 else 0.0
        )
        closeness = 1.0 - min(ppm_to_median / mcfg.cluster_ppm, 1.0)
        # Support is integer and dominant; the rest are tie-breakers.
        score = (
            float(support)
            + 0.30 * evidence_norm
            + 0.15 * adduct_common
            + 0.05 * closeness
        )
        scored.append((score, support, centers[ci], members))

    scored.sort(key=lambda t: (-t[0], t[2]))

    chosen = scored[: max(1, mcfg.max_hypotheses)]
    if len(chosen) > 1:
        top_support = chosen[0][1]
        min_second = max(1, int(np.ceil(0.5 * top_support)))
        chosen = [chosen[0]] + [c for c in chosen[1:] if c[1] >= min_second]

    hypotheses: list[MassHypothesis] = []
    for rank, (_, support, center, members) in enumerate(chosen):
        reliable = support >= 2 or (
            support == 1
            and _adduct_common_weight(spectra[members[0]].adduct) == 1.0
            and np.isfinite(center)
        )
        hypotheses.append(
            MassHypothesis(
                neutral_mass=float(center),
                support=int(support),
                main=(rank == 0),
                reliable=bool(reliable),
                spectra_assigned=tuple(int(m) for m in members),
            )
        )
    return hypotheses
