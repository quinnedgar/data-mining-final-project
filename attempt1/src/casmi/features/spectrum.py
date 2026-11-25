"""
Spectrum encoding: binning, neutral losses, feature hashing.
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np

from ..config import FeatureConfig
from ..contracts import EncodedSpectrum, MoleculeQuery


@dataclass
class SpectrumEncoder:
    """Encode spectra to binned peak/loss vectors with sqrt intensities."""
    config: FeatureConfig

    def __post_init__(self):
        self.bin_width = self.config.bin_width_da
        self.loss_bin_width = self.config.loss_bin_width_da
        self.max_peaks = self.config.max_peaks
        self.min_rel_inten = self.config.min_relative_intensity
        self.sqrt_inten = self.config.sqrt_intensity

    def encode_spectrum(
        self,
        mz: np.ndarray,
        intensity: np.ndarray,
        precursor_mz: float,
        adduct: str,
        ion_mode: str,
        collision_energy: Optional[float] = None,
        spectrum_id: str = "",
    ) -> EncodedSpectrum:
        """Encode a single spectrum to binned representation."""
        # Filter valid peaks
        valid = np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0)
        mz = mz[valid]
        intensity = intensity[valid]

        if len(mz) == 0:
            return EncodedSpectrum(
                spectrum_id=spectrum_id,
                peak_bins=np.array([], dtype=np.uint32),
                peak_intens=np.array([], dtype=np.float16),
                loss_bins=np.array([], dtype=np.uint32),
                loss_intens=np.array([], dtype=np.float16),
                precursor_mz=precursor_mz,
                adduct=adduct,
                ion_mode=ion_mode,
                collision_energy=collision_energy,
            )

        # Filter by m/z range
        max_mz = precursor_mz + 1.0
        in_range = (mz >= 0) & (mz <= max_mz)
        mz = mz[in_range]
        intensity = intensity[in_range]

        if len(mz) == 0:
            return EncodedSpectrum(
                spectrum_id=spectrum_id,
                peak_bins=np.array([], dtype=np.uint32),
                peak_intens=np.array([], dtype=np.float16),
                loss_bins=np.array([], dtype=np.uint32),
                loss_intens=np.array([], dtype=np.float16),
                precursor_mz=precursor_mz,
                adduct=adduct,
                ion_mode=ion_mode,
                collision_energy=collision_energy,
            )

        # Normalize intensities to max=1
        max_inten = intensity.max()
        if max_inten > 0:
            intensity = intensity / max_inten

        # Filter by relative intensity
        if self.min_rel_inten > 0:
            keep = intensity >= self.min_rel_inten
            mz = mz[keep]
            intensity = intensity[keep]

        # Top-K peaks
        if len(mz) > self.max_peaks:
            idx = np.argpartition(intensity, -self.max_peaks)[-self.max_peaks:]
            mz = mz[idx]
            intensity = intensity[idx]

        # Sort by m/z for deterministic binning
        order = np.argsort(mz)
        mz = mz[order]
        intensity = intensity[order]

        # Sqrt intensity scaling
        if self.sqrt_inten:
            intensity = np.sqrt(intensity)

        # Peak binning
        peak_bins = np.floor(mz / self.bin_width).astype(np.uint32)
        peak_intens = intensity.astype(np.float16)

        # Neutral loss binning
        losses = precursor_mz - mz
        loss_mask = (losses >= 1.0) & (losses < precursor_mz)
        if np.any(loss_mask):
            loss_bins = np.floor(losses[loss_mask] / self.loss_bin_width).astype(np.uint32)
            loss_intens = intensity[loss_mask].astype(np.float16)
        else:
            loss_bins = np.array([], dtype=np.uint32)
            loss_intens = np.array([], dtype=np.float16)

        return EncodedSpectrum(
            spectrum_id=spectrum_id,
            peak_bins=peak_bins,
            peak_intens=peak_intens,
            loss_bins=loss_bins,
            loss_intens=loss_intens,
            precursor_mz=precursor_mz,
            adduct=adduct,
            ion_mode=ion_mode,
            collision_energy=collision_energy,
        )

    def encode_molecule(
        self,
        molecule_id: str,
        spectra_data: list[dict],
    ) -> MoleculeQuery:
        """Encode all spectra for a molecule into a MoleculeQuery."""
        encoded_spectra = []
        adducts = []
        ion_modes = []
        collision_energies = []

        for spec in spectra_data:
            enc = self.encode_spectrum(
                mz=np.array(spec["ms2_mzs"]),
                intensity=np.array(spec["ms2_normalized_intensities"]),
                precursor_mz=spec["precursor_mz"],
                adduct=spec["adduct"],
                ion_mode=spec["ionization_mode"],
                collision_energy=spec.get("collision_energy_ev", [None])[0] if spec.get("collision_energy_ev") else None,
                spectrum_id=spec.get("spectrum_id", ""),
            )
            encoded_spectra.append(enc)
            adducts.append(spec["adduct"])
            ion_modes.append(spec["ionization_mode"])
            collision_energies.append(
                spec.get("collision_energy_ev", [None])[0] if spec.get("collision_energy_ev") else None
            )

        return MoleculeQuery(
            molecule_id=molecule_id,
            spectra=tuple(encoded_spectra),
            adducts=tuple(adducts),
            ion_modes=tuple(ion_modes),
            collision_energies=tuple(collision_energies),
            num_spectra=len(encoded_spectra),
        )


def cosine_similarity(
    bins_a: np.ndarray,
    intens_a: np.ndarray,
    bins_b: np.ndarray,
    intens_b: np.ndarray,
    tolerance: int = 0,
) -> float:
    """Compute cosine similarity between two binned spectra.
    
    Args:
        bins_a, bins_b: uint32 bin indices
        intens_a, intens_b: float16 intensities
        tolerance: bin tolerance (0 = exact match, 1 = ±1 bin)
    """
    if len(bins_a) == 0 or len(bins_b) == 0:
        return 0.0

    if tolerance == 0:
        # Exact bin matching using two-pointer merge
        i = j = 0
        dot = 0.0
        norm_a = 0.0
        norm_b = 0.0
        while i < len(bins_a) and j < len(bins_b):
            if bins_a[i] == bins_b[j]:
                dot += float(intens_a[i]) * float(intens_b[j])
                i += 1
                j += 1
            elif bins_a[i] < bins_b[j]:
                i += 1
            else:
                j += 1
        norm_a = np.sum(intens_a.astype(np.float32) ** 2)
        norm_b = np.sum(intens_b.astype(np.float32) ** 2)
    else:
        # Tolerant matching: expand bins
        # For each bin in A, check bins in B within tolerance
        dot = 0.0
        bins_b_set = set(bins_b)
        for i, b in enumerate(bins_a):
            for t in range(-tolerance, tolerance + 1):
                if (b + t) in bins_b_set:
                    # Find matching intensity in B
                    idx = np.where(bins_b == b + t)[0]
                    if len(idx) > 0:
                        dot += float(intens_a[i]) * float(intens_b[idx[0]])
                        break
        norm_a = np.sum(intens_a.astype(np.float32) ** 2)
        norm_b = np.sum(intens_b.astype(np.float32) ** 2)

    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (np.sqrt(norm_a) * np.sqrt(norm_b)))


def compute_spectrum_features(
    encoded: EncodedSpectrum,
    hash_dim: int = 8192,
) -> np.ndarray:
    """Compute feature-hashed spectrum vector for learned models."""
    # Peak hashing
    peak_vec = np.zeros(hash_dim, dtype=np.float32)
    if len(encoded.peak_bins) > 0:
        hashed = encoded.peak_bins % hash_dim
        for h, i in zip(hashed, encoded.peak_intens):
            peak_vec[h] += float(i)
    
    # Loss hashing (offset by hash_dim)
    loss_vec = np.zeros(hash_dim, dtype=np.float32)
    if len(encoded.loss_bins) > 0:
        hashed = encoded.loss_bins % hash_dim
        for h, i in zip(hashed, encoded.loss_intens):
            loss_vec[h] += float(i)
    
    # Concatenate
    vec = np.concatenate([peak_vec, loss_vec])
    
    # L2 normalize
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    
    return vec.astype(np.float32)