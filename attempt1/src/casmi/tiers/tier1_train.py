"""
Tier 1: train-library spectral retrieval (C7).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..contracts import CandidateSet, EncodedSpectrum, MoleculeQuery, TierResult
from ..ranking.spectral import (
    DEFAULT_WEIGHTS,
    Tier1Weights,
    aggregate_candidate_score,
    select_references,
    spectrum_similarity,
)


class ReferenceIndex:
    """Maps ``inchikey14`` -> corpus spectrum positions."""

    def __init__(
        self,
        keys: np.ndarray,
        offsets: np.ndarray,
        spectrum_idx: np.ndarray,
        reliable: np.ndarray,
        exclude_keys: Optional[set] = None,
    ):
        self.keys = keys
        self.offsets = offsets
        self.spectrum_idx = spectrum_idx
        self.reliable = reliable
        self.exclude_keys = frozenset(exclude_keys or ())
        self._index = {
            str(k): i for i, k in enumerate(keys) if str(k) not in self.exclude_keys
        }

    @classmethod
    def load(cls, path: str, exclude_keys: Optional[set] = None) -> "ReferenceIndex":
        data = np.load(path, allow_pickle=True)
        return cls(
            keys=data["keys"],
            offsets=data["offsets"],
            spectrum_idx=data["spectrum_idx"],
            reliable=data["reliable"],
            exclude_keys=exclude_keys,
        )

    def has(self, key: str) -> bool:
        return str(key) in self._index

    def get(self, key: str) -> tuple[np.ndarray, np.ndarray]:
        pos = self._index.get(str(key))
        if pos is None:
            return np.array([], dtype=np.int64), np.array([], dtype=bool)
        start, end = int(self.offsets[pos]), int(self.offsets[pos + 1])
        return (
            self.spectrum_idx[start:end].astype(np.int64, copy=False),
            self.reliable[start:end].astype(bool, copy=False),
        )

    def keys_with_refs(self) -> set:
        return set(self._index)


@dataclass
class Tier1Artifacts:
    """Memmapped corpus + reference index used by the Tier 1 scorer."""

    spectra_dir: Path
    ref_index: ReferenceIndex
    meta: pd.DataFrame
    precursor_mz: np.ndarray
    adduct: np.ndarray
    ionization_mode: np.ndarray
    collision_energy: np.ndarray
    num_peaks: np.ndarray
    peaks_bin: np.ndarray
    peaks_inten: np.ndarray
    peaks_offsets: np.ndarray
    loss_bin: np.ndarray
    loss_inten: np.ndarray
    loss_offsets: np.ndarray

    @classmethod
    def load(
        cls, spectra_dir: str, ref_index: ReferenceIndex
    ) -> "Tier1Artifacts":
        d = Path(spectra_dir)
        meta = pd.read_parquet(
            d / "meta.parquet",
            columns=[
                "spectrum_idx",
                "precursor_mz",
                "adduct",
                "ionization_mode",
                "collision_energy",
                "num_peaks",
            ],
        ).set_index("spectrum_idx", drop=False)

        def col(name: str) -> np.ndarray:
            return meta[name].to_numpy()

        return cls(
            spectra_dir=d,
            ref_index=ref_index,
            meta=meta,
            precursor_mz=col("precursor_mz").astype(np.float64),
            adduct=col("adduct"),
            ionization_mode=col("ionization_mode"),
            collision_energy=pd.to_numeric(
                meta["collision_energy"], errors="coerce"
            ).to_numpy(dtype=np.float64),
            num_peaks=pd.to_numeric(meta["num_peaks"], errors="coerce")
            .fillna(0)
            .to_numpy(dtype=np.float64),
            peaks_bin=np.load(d / "peaks_bin.npy", mmap_mode="r"),
            peaks_inten=np.load(d / "peaks_inten.npy", mmap_mode="r"),
            peaks_offsets=np.load(d / "peaks_offsets.npy", mmap_mode="r"),
            loss_bin=np.load(d / "loss_bin.npy", mmap_mode="r"),
            loss_inten=np.load(d / "loss_inten.npy", mmap_mode="r"),
            loss_offsets=np.load(d / "loss_offsets.npy", mmap_mode="r"),
        )

    def get_ref_arrays(self, idx: int) -> tuple[np.ndarray, ...]:
        p0, p1 = int(self.peaks_offsets[idx]), int(self.peaks_offsets[idx + 1])
        l0, l1 = int(self.loss_offsets[idx]), int(self.loss_offsets[idx + 1])
        return (
            np.asarray(self.peaks_bin[p0:p1]),
            np.asarray(self.peaks_inten[p0:p1], dtype=np.float64),
            np.asarray(self.loss_bin[l0:l1]),
            np.asarray(self.loss_inten[l0:l1], dtype=np.float64),
        )


@dataclass
class Tier1Scorer:
    weights: Tier1Weights = field(default_factory=lambda: DEFAULT_WEIGHTS)
    max_refs: int = 40

    def score(
        self,
        query: MoleculeQuery,
        candidates: CandidateSet,
        artifacts: Tier1Artifacts,
    ) -> TierResult:
        """Score every candidate that has reference spectra."""
        cids: list[int] = []
        scores: list[float] = []

        for cid, key in zip(candidates.candidate_ids, candidates.inchikey14s):
            refs, reliable = artifacts.ref_index.get(str(key))
            if len(refs) == 0:
                continue
            selected = select_references(
                query.spectra, refs, artifacts.meta, reliable, self.max_refs
            )
            if len(selected) == 0:
                continue

            refs_data = [artifacts.get_ref_arrays(int(r)) for r in selected]
            per_query: list[float] = []
            for q in query.spectra:
                best = 0.0
                for ridx, (pb, pi, lb, li) in zip(selected, refs_data):
                    sim = spectrum_similarity(
                        q,
                        pb,
                        pi,
                        lb,
                        li,
                        float(artifacts.precursor_mz[ridx]),
                        str(artifacts.adduct[ridx]),
                        str(artifacts.ionization_mode[ridx]),
                        self.weights,
                    )
                    if sim > best:
                        best = sim
                per_query.append(best)

            cids.append(int(cid))
            scores.append(aggregate_candidate_score(per_query))

        return TierResult(
            tier="tier1",
            candidate_ids=np.array(cids, dtype=np.int64),
            raw_scores=np.array(scores, dtype=np.float64),
        )
