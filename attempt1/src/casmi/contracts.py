"""
Data contracts for A7 Hybrid Molecule Identification System.
Dataclasses defining the interfaces between components.
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class EncodedSpectrum:
    spectrum_id: str
    peak_bins: np.ndarray
    peak_intens: np.ndarray
    loss_bins: np.ndarray
    loss_intens: np.ndarray
    precursor_mz: float
    adduct: str
    ion_mode: str
    collision_energy: Optional[float]


@dataclass(frozen=True)
class MoleculeQuery:
    molecule_id: str
    spectra: tuple[EncodedSpectrum, ...]
    adducts: tuple[str, ...]
    ion_modes: tuple[str, ...]
    collision_energies: tuple[Optional[float], ...]
    num_spectra: int


@dataclass(frozen=True)
class MassHypothesis:
    neutral_mass: float
    support: int
    main: bool
    reliable: bool
    spectra_assigned: tuple[int, ...]
    fallback: bool = False


@dataclass(frozen=True)
class Candidate:
    candidate_id: int
    inchikey14: str
    smiles: str
    neutral_mass: float
    in_train: bool
    in_coconut: bool
    in_pubchem: bool
    ppm_dev: float
    mass_compat: float
    prior: float


@dataclass
class CandidateSet:
    candidate_ids: np.ndarray
    inchikey14s: np.ndarray
    smiles: np.ndarray
    neutral_masses: np.ndarray
    in_train: np.ndarray
    in_coconut: np.ndarray
    in_pubchem: np.ndarray
    ppm_devs: np.ndarray
    mass_compat: np.ndarray
    priors: np.ndarray
    train_mask: np.ndarray
    external_mask: np.ndarray

    @property
    def train_view(self) -> "CandidateSet":
        mask = self.train_mask
        return CandidateSet(
            candidate_ids=self.candidate_ids[mask],
            inchikey14s=self.inchikey14s[mask],
            smiles=self.smiles[mask],
            neutral_masses=self.neutral_masses[mask],
            in_train=self.in_train[mask],
            in_coconut=self.in_coconut[mask],
            in_pubchem=self.in_pubchem[mask],
            ppm_devs=self.ppm_devs[mask],
            mass_compat=self.mass_compat[mask],
            priors=self.priors[mask],
            train_mask=np.ones(mask.sum(), dtype=bool),
            external_mask=np.zeros(mask.sum(), dtype=bool),
        )

    @property
    def external_view(self) -> "CandidateSet":
        mask = self.external_mask
        return CandidateSet(
            candidate_ids=self.candidate_ids[mask],
            inchikey14s=self.inchikey14s[mask],
            smiles=self.smiles[mask],
            neutral_masses=self.neutral_masses[mask],
            in_train=self.in_train[mask],
            in_coconut=self.in_coconut[mask],
            in_pubchem=self.in_pubchem[mask],
            ppm_devs=self.ppm_devs[mask],
            mass_compat=self.mass_compat[mask],
            priors=self.priors[mask],
            train_mask=np.zeros(mask.sum(), dtype=bool),
            external_mask=np.ones(mask.sum(), dtype=bool),
        )

    def __len__(self) -> int:
        return len(self.candidate_ids)


@dataclass
class TierResult:
    tier: str
    candidate_ids: np.ndarray
    raw_scores: np.ndarray

    def __len__(self) -> int:
        return len(self.candidate_ids)


@dataclass(frozen=True)
class RankedCandidate:
    smiles: str
    inchikey14: str
    score: float
    sources: tuple[str, ...]
    rank: int


@dataclass(frozen=True)
class Proposal:
    smiles: str
    inchikey14: str
    score: float
    source: str


def assert_contract(obj, expected_type, context: str = "") -> None:
    """Assert that obj matches expected_type; raise with context if not."""
    if not isinstance(obj, expected_type):
        raise TypeError(
            f"{context}Expected {expected_type.__name__}, got {type(obj).__name__}"
        )


def assert_array_shape(arr: np.ndarray, expected_shape: tuple, context: str = "") -> None:
    """Assert array shape matches expected."""
    if arr.shape != expected_shape:
        raise ValueError(
            f"{context}Expected shape {expected_shape}, got {arr.shape}"
        )


def assert_finite(arr: np.ndarray, context: str = "") -> None:
    """Assert all values in array are finite."""
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{context}Array contains non-finite values")