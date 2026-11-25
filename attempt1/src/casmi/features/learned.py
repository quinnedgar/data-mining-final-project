"""
Spectrum/molecule feature hashing for learned fingerprint prediction (M3 Tier 2b).

Deterministic feature extraction using stable hashing (blake2b) for peak/loss bins,
plus fixed categorical/aggregate features. Returns scipy.sparse float32 vectors.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import sparse

from .fingerprints import DEFAULT_N_BITS
from ..contracts import EncodedSpectrum, MoleculeQuery
from ..config import FPConfig


@dataclass
class SpectrumFeatureConfig:
    """Configuration for spectrum feature hashing."""
    hash_dim: int = 8192
    peak_weight_power: float = 0.5
    loss_weight_power: float = 0.5
    use_categorical: bool = True


@dataclass
class MoleculeFeatureConfig:
    """Configuration for molecule-level feature aggregation."""
    max_spectra: int = 20
    weight_power: float = 1.0


# Fixed categorical feature dimensions (deterministic ordering)
ION_MODES = ("positive", "negative")
ADDUCT_FAMILIES = (
    "H", "Na", "NH4", "K", "Li", "CH3OH", "ACN", "FA", "TFA",
    "H2O", "Cl", "Br", "other"
)
CE_BUCKETS = ("missing", "0-20", "20-40", "40-60", "gt60")

CAT_DIM = len(ION_MODES) + len(ADDUCT_FAMILIES) + len(CE_BUCKETS) + 2  # 2+13+5+2=22


def _stable_hash(text: str, dim: int, seed: int = 0x9E3779B97F4A7C15) -> int:
    """Deterministic hash to [0, dim) using blake2b."""
    h = hashlib.blake2b(text.encode("utf-8"), digest_size=8, person=b"casmi_fp")
    return int.from_bytes(h.digest(), "big") % dim


def _adduct_family(adduct: str) -> str:
    """Map canonical adduct to a family name."""
    a = adduct.strip()
    if a.startswith("[M+H"):
        return "H"
    if a.startswith("[M+Na"):
        return "Na"
    if a.startswith("[M+NH4"):
        return "NH4"
    if a.startswith("[M+K"):
        return "K"
    if a.startswith("[M+Li"):
        return "Li"
    if a.startswith("[M+CH3OH"):
        return "CH3OH"
    if a.startswith("[M+ACN"):
        return "ACN"
    if a.startswith("[M+FA"):
        return "FA"
    if a.startswith("[M+TFA"):
        return "TFA"
    if a.startswith("[M-H"):
        return "H"
    if a.startswith("[M+Cl"):
        return "Cl"
    if a.startswith("[M+Br"):
        return "Br"
    if a.startswith("[M-H2O"):
        return "H2O"
    return "other"


def _ce_bucket(ce: Optional[float]) -> str:
    """Bucket collision energy."""
    if ce is None or not np.isfinite(ce):
        return "missing"
    if ce < 20:
        return "0-20"
    if ce < 40:
        return "20-40"
    if ce < 60:
        return "40-60"
    return "gt60"


def _precursor_peak_present(peak_bins: np.ndarray, peak_intens: np.ndarray,
                             precursor_mz: float, bin_width: float = 0.01,
                             tol_bins: int = 1) -> bool:
    """Check if precursor m/z peak is present within tolerance."""
    if len(peak_bins) == 0:
        return False
    target_bin = int(round(precursor_mz / bin_width))
    for i, b in enumerate(peak_bins):
        # Cast to int64 to avoid uint32 underflow
        if abs(int(b) - target_bin) <= tol_bins:
            return True
    return False


def _top5_intensity_fraction(peak_intens: np.ndarray) -> float:
    """Fraction of total intensity in top 5 peaks."""
    if len(peak_intens) == 0:
        return 0.0
    sorted_intens = np.sort(peak_intens)[::-1]
    top5 = sorted_intens[:5].sum()
    total = sorted_intens.sum()
    if total <= 0:
        return 0.0
    return float(top5 / total)


def encode_spectrum(spec: EncodedSpectrum, config: SpectrumFeatureConfig,
                    fp_config: FPConfig) -> sparse.csr_array:
    """
    Encode a single spectrum into a sparse feature vector.

    Layout: [peak_hash_dim (8192) | loss_hash_dim (8192) | categorical (22)]
    Total: 8192 * 2 + 22 = 16406 dimensions
    """
    n_peak = config.hash_dim
    n_loss = config.hash_dim
    n_cat = CAT_DIM if config.use_categorical else 0
    total_dim = n_peak + n_loss + n_cat

    rows = []
    cols = []
    data = []

    # Peak bins -> hash_dim dimensions, weighted by sqrt(intensity)
    if len(spec.peak_bins) > 0 and len(spec.peak_intens) > 0:
        weights = np.sqrt(np.maximum(spec.peak_intens, 0.0))
        if config.peak_weight_power != 0.5:
            weights = weights ** (config.peak_weight_power / 0.5)
        for b, w in zip(spec.peak_bins, weights):
            if w <= 0:
                continue
            h = _stable_hash(f"peak:{int(b)}", n_peak)
            rows.append(0)
            cols.append(h)
            data.append(float(w))

    # Loss bins -> second hash_dim block, weighted by sqrt(intensity)
    if len(spec.loss_bins) > 0 and len(spec.loss_intens) > 0:
        weights = np.sqrt(np.maximum(spec.loss_intens, 0.0))
        if config.loss_weight_power != 0.5:
            weights = weights ** (config.loss_weight_power / 0.5)
        for b, w in zip(spec.loss_bins, weights):
            if w <= 0:
                continue
            h = _stable_hash(f"loss:{int(b)}", n_loss)
            rows.append(0)
            cols.append(n_peak + h)
            data.append(float(w))

    # Categorical features (one-hot per category group)
    if config.use_categorical:
        offset = n_peak + n_loss
        # Ion mode
        mode_idx = ION_MODES.index(spec.ion_mode) if spec.ion_mode in ION_MODES else 0
        rows.append(0)
        cols.append(offset + mode_idx)
        data.append(1.0)

        # Adduct family
        fam = _adduct_family(spec.adduct)
        fam_idx = ADDUCT_FAMILIES.index(fam) if fam in ADDUCT_FAMILIES else len(ADDUCT_FAMILIES) - 1
        rows.append(0)
        cols.append(offset + len(ION_MODES) + fam_idx)
        data.append(1.0)

        # CE bucket
        ce_idx = CE_BUCKETS.index(_ce_bucket(spec.collision_energy))
        rows.append(0)
        cols.append(offset + len(ION_MODES) + len(ADDUCT_FAMILIES) + ce_idx)
        data.append(1.0)

        # Precursor peak present
        has_prec = _precursor_peak_present(
            spec.peak_bins, spec.peak_intens, spec.precursor_mz,
            fp_config.bin_width_da if hasattr(fp_config, 'bin_width_da') else 0.01
        )
        rows.append(0)
        cols.append(offset + len(ION_MODES) + len(ADDUCT_FAMILIES) + len(CE_BUCKETS))
        data.append(1.0 if has_prec else 0.0)

        # Top-5 intensity fraction
        top5_frac = _top5_intensity_fraction(spec.peak_intens)
        rows.append(0)
        cols.append(offset + len(ION_MODES) + len(ADDUCT_FAMILIES) + len(CE_BUCKETS) + 1)
        data.append(top5_frac)

    vec = sparse.csr_array((data, (rows, cols)), shape=(1, total_dim), dtype=np.float32)

    # L2 normalize
    norm = np.sqrt(vec.multiply(vec).sum())
    if norm > 0:
        vec = vec / norm

    return vec


def encode_molecule(query: MoleculeQuery, config: SpectrumFeatureConfig,
                    mol_config: MoleculeFeatureConfig,
                    fp_config: FPConfig) -> sparse.csr_array:
    """
    Encode a molecule query (multiple spectra) into a single feature vector.

    Weighted average of spectrum vectors with weight = peak_count * (0.5 + top5_frac).
    Caps at max_spectra spectra per molecule.
    """
    n_peak = config.hash_dim
    n_loss = config.hash_dim
    n_cat = CAT_DIM if config.use_categorical else 0
    total_dim = n_peak + n_loss + n_cat

    spec_vectors = []
    weights = []

    for spec in query.spectra[:mol_config.max_spectra]:
        vec = encode_spectrum(spec, config, fp_config)
        peak_count = len(spec.peak_bins)
        top5_frac = _top5_intensity_fraction(spec.peak_intens)
        w = peak_count * (0.5 + top5_frac)
        if w > 0:
            spec_vectors.append(vec)
            weights.append(w)

    if not spec_vectors:
        return sparse.csr_array((1, total_dim), dtype=np.float32)

    # Weighted average
    weights = np.array(weights, dtype=np.float32)
    weights = weights / weights.sum()
    result = sparse.csr_array((1, total_dim), dtype=np.float32)
    for vec, w in zip(spec_vectors, weights):
        result += vec.multiply(w)

    # L2 normalize final molecule vector
    norm = np.sqrt(result.multiply(result).sum())
    if norm > 0:
        result = result / norm

    return result


def get_feature_dim(config: SpectrumFeatureConfig) -> int:
    """Return total feature dimension."""
    n_cat = CAT_DIM if config.use_categorical else 0
    return config.hash_dim * 2 + n_cat