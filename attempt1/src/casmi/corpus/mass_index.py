"""
Mass index utilities: gating queries and ``CandidateSet`` construction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from ..config import MassConfig
from ..contracts import CandidateSet


@dataclass
class MassIndex:
    """Mass-sorted index for fast candidate retrieval."""
    masses: np.ndarray  # float64, sorted ascending
    mass_order: np.ndarray  # int64 candidate_ids in mass order
    masks: dict  # source -> bool array

    @classmethod
    def load(cls, indices_dir: str) -> "MassIndex":
        from ..corpus.build_catalogs import load_mass_index

        masses, mass_order, masks = load_mass_index(indices_dir)
        return cls(masses, mass_order, masks)

    def query(
        self,
        target_mass: float,
        ppm: float,
        source: str = "all",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(candidate_ids, ppm_devs)`` within ``ppm`` of ``target_mass``."""
        tol = target_mass * ppm * 1e-6
        left = np.searchsorted(self.masses, target_mass - tol, side="left")
        right = np.searchsorted(self.masses, target_mass + tol, side="right")
        if left >= right:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

        candidate_ids = self.mass_order[left:right]
        if source == "train":
            mask = self.masks["train"][left:right]
        elif source == "coconut":
            mask = self.masks["coconut"][left:right]
        elif source == "pubchem":
            mask = self.masks["pubchem"][left:right]
        elif source == "external":
            mask = self.masks["coconut"][left:right] | self.masks["pubchem"][left:right]
        else:
            mask = np.ones(right - left, dtype=bool)

        candidate_ids = candidate_ids[mask]
        gated_masses = np.asarray(self.masses[left:right][mask], dtype=np.float64)
        ppm_devs = 1e6 * (gated_masses - target_mass) / target_mass
        return candidate_ids, ppm_devs

    def query_multi(
        self,
        hypotheses: list[float],
        ppm: float,
        wide_ppm: float,
        source: str = "all",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Union of tight and wide gates across hypotheses.

        Per C6 step 1 both windows are queried; wide-only candidates survive with
        a larger |ppm| so ``mass_compat`` can down-weight them.

        Returns:
            candidate_ids, ppm_devs (to nearest hypothesis), hypothesis_idx
        """
        if not hypotheses:
            return (
                np.array([], dtype=np.int64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.int32),
            )

        all_cids = []
        all_ppm = []
        all_hyp = []
        for hyp_idx, mass in enumerate(hypotheses):
            if not np.isfinite(mass):
                continue
            for window in (ppm, wide_ppm):
                cids, ppm_devs = self.query(mass, window, source)
                if len(cids):
                    all_cids.append(cids)
                    all_ppm.append(ppm_devs)
                    all_hyp.append(np.full(len(cids), hyp_idx, dtype=np.int32))

        if not all_cids:
            return (
                np.array([], dtype=np.int64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.int32),
            )

        cids = np.concatenate(all_cids)
        ppm_devs = np.concatenate(all_ppm)
        hyp_idx = np.concatenate(all_hyp)

        # Deduplicate by candidate_id, keeping the smallest |ppm| (nearest hypothesis).
        order = np.lexsort((np.abs(ppm_devs), cids))
        cids_sorted = cids[order]
        first = np.ones(len(cids_sorted), dtype=bool)
        first[1:] = cids_sorted[1:] != cids_sorted[:-1]
        keep = order[first]

        cids = cids[keep]
        ppm_devs = ppm_devs[keep]
        hyp_idx = hyp_idx[keep]

        order = np.lexsort((cids, np.abs(ppm_devs)))
        return cids[order], ppm_devs[order], hyp_idx[order]


def compute_mass_compat(ppm_devs: np.ndarray, mass_sigma_ppm: float = 8.0) -> np.ndarray:
    """Gaussian mass compatibility from ppm deviations."""
    return np.exp(-0.5 * (np.asarray(ppm_devs) / mass_sigma_ppm) ** 2)


def _prior_scores(rows: pd.DataFrame, q75: float) -> np.ndarray:
    """C10 prior: COCONUT top-quartile 1.0, COCONUT 0.7, train-only 0.5, PubChem 0.4."""
    in_coconut = rows["in_coconut"].to_numpy(dtype=bool)
    in_train = rows["in_train"].to_numpy(dtype=bool)
    in_pubchem = rows["in_pubchem"].to_numpy(dtype=bool)
    np_likeness = rows["np_likeness"].to_numpy(dtype=np.float64)

    prior = np.zeros(len(rows), dtype=np.float64)
    prior[in_pubchem & ~in_coconut & ~in_train] = 0.4
    prior[in_coconut] = 0.7
    prior[in_coconut & (np_likeness > q75)] = 1.0
    prior[in_train & ~in_coconut] = 0.5
    return prior


def _cap_indices(
    compat: np.ndarray,
    prior: np.ndarray,
    hyp_idx: np.ndarray,
    cids: np.ndarray,
    cap: int,
) -> np.ndarray:
    """Select at most ``cap`` indices with a per-hypothesis quota.

    Ranking is deterministic: mass compatibility desc, prior desc, id asc.
    """
    if len(cids) <= cap:
        return np.arange(len(cids))

    n_hyp = max(int(hyp_idx.max()) + 1, 1)
    quota = max(1, cap // n_hyp)
    keep: list[int] = []
    for h in range(n_hyp):
        members = np.flatnonzero(hyp_idx == h)
        if len(members) == 0:
            continue
        order = np.lexsort((cids[members], -prior[members], -compat[members]))
        keep.extend(members[order[:quota]].tolist())

    keep = list(dict.fromkeys(keep))
    if len(keep) < cap:
        chosen = set(keep)
        rest = np.array([i for i in range(len(cids)) if i not in chosen], dtype=np.int64)
        if len(rest):
            order = np.lexsort((cids[rest], -prior[rest], -compat[rest]))
            keep.extend(rest[order[: cap - len(keep)]].tolist())

    return np.array(sorted(set(keep)), dtype=np.int64)


def build_candidate_set(
    candidate_ids: np.ndarray,
    ppm_devs: np.ndarray,
    mass_compat: np.ndarray,
    catalog: pd.DataFrame,
    config: MassConfig,
    max_per_tier: int = 5000,
    hyp_idx: Optional[np.ndarray] = None,
    np_likeness_q75: Optional[float] = None,
    train_keys_with_refs: Optional[set] = None,
) -> CandidateSet:
    """Build a deduplicated ``CandidateSet`` with train/external masks.

    ``catalog`` must be indexed by ``candidate_id`` (the build script enforces
    this); rows are fetched with ``.loc``.
    """
    if len(candidate_ids) == 0:
        return _empty_candidate_set()

    rows = catalog.loc[candidate_ids]
    if hyp_idx is None:
        hyp_idx = np.zeros(len(candidate_ids), dtype=np.int32)

    if np_likeness_q75 is None:
        coconut_like = catalog.loc[catalog["in_coconut"], "np_likeness"]
        np_likeness_q75 = float(coconut_like.quantile(0.75)) if len(coconut_like) else 0.0

    prior = _prior_scores(rows, np_likeness_q75)

    in_train = rows["in_train"].to_numpy(dtype=bool)
    if train_keys_with_refs is not None:
        has_ref = np.fromiter(
            (k in train_keys_with_refs for k in rows["inchikey14"]),
            dtype=bool,
            count=len(rows),
        )
        train_mask = in_train & has_ref
    else:
        train_mask = in_train
    external_mask = (rows["in_coconut"] | rows["in_pubchem"]).to_numpy(dtype=bool)

    # Per-tier safety cap. M1 counts (train+COCONUT) stay well below this.
    keep = np.arange(len(candidate_ids), dtype=np.int64)
    if int(train_mask.sum()) > max_per_tier or int(external_mask.sum()) > max_per_tier:
        train_keep = (
            _cap_indices(
                mass_compat[train_mask],
                prior[train_mask],
                hyp_idx[train_mask],
                candidate_ids[train_mask],
                max_per_tier,
            )
            if int(train_mask.sum()) > max_per_tier
            else np.arange(int(train_mask.sum()))
        )
        ext_keep = (
            _cap_indices(
                mass_compat[external_mask],
                prior[external_mask],
                hyp_idx[external_mask],
                candidate_ids[external_mask],
                max_per_tier,
            )
            if int(external_mask.sum()) > max_per_tier
            else np.arange(int(external_mask.sum()))
        )
        train_pos = np.flatnonzero(train_mask)
        ext_pos = np.flatnonzero(external_mask)
        keep = np.union1d(train_pos[train_keep], ext_pos[ext_keep])

    order = np.lexsort((candidate_ids[keep], np.abs(ppm_devs[keep])))
    keep = keep[order]

    rows = rows.iloc[keep]
    return CandidateSet(
        candidate_ids=candidate_ids[keep],
        inchikey14s=rows["inchikey14"].to_numpy(),
        smiles=rows["smiles"].to_numpy(),
        neutral_masses=rows["neutral_mass"].to_numpy(dtype=np.float64),
        in_train=rows["in_train"].to_numpy(dtype=bool),
        in_coconut=rows["in_coconut"].to_numpy(dtype=bool),
        in_pubchem=rows["in_pubchem"].to_numpy(dtype=bool),
        ppm_devs=ppm_devs[keep],
        mass_compat=mass_compat[keep],
        priors=prior[keep],
        train_mask=train_mask[keep],
        external_mask=external_mask[keep],
    )


def _empty_candidate_set() -> CandidateSet:
    return CandidateSet(
        candidate_ids=np.array([], dtype=np.int64),
        inchikey14s=np.array([], dtype=object),
        smiles=np.array([], dtype=object),
        neutral_masses=np.array([], dtype=np.float64),
        in_train=np.array([], dtype=bool),
        in_coconut=np.array([], dtype=bool),
        in_pubchem=np.array([], dtype=bool),
        ppm_devs=np.array([], dtype=np.float64),
        mass_compat=np.array([], dtype=np.float32),
        priors=np.array([], dtype=np.float32),
        train_mask=np.array([], dtype=bool),
        external_mask=np.array([], dtype=bool),
    )
