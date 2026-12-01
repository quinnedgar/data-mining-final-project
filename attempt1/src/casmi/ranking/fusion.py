"""
Fusion, dedupe, and top-25 selection (C10).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from ..config import FusionConfig
from ..contracts import CandidateSet, RankedCandidate, TierResult

_SOURCE_ORDER = ("train", "coconut", "pubchem", "tier1", "tier2", "tier3", "fp", "backfill")


def tier_rank_scores(result: TierResult) -> Dict[int, float]:
    """Convert raw tier scores to ``1 - (rank-1)/max(n-1, 1)``."""
    cids = np.asarray(result.candidate_ids, dtype=np.int64)
    scores = np.asarray(result.raw_scores, dtype=np.float64)
    if len(cids) == 0:
        return {}
    order = np.lexsort((cids, -scores))
    n = len(cids)
    denom = max(n - 1, 1)
    return {int(cids[pos]): 1.0 - float(rank) / denom for rank, pos in enumerate(order)}


def mass_rank_scores(candidates: CandidateSet) -> Dict[int, float]:
    """Rank every candidate by exact-mass compatibility (prior-free)."""
    cids = np.asarray(candidates.candidate_ids, dtype=np.int64)
    if len(cids) == 0:
        return {}
    compat = np.asarray(candidates.mass_compat, dtype=np.float64)
    order = np.lexsort((cids, -compat))
    n = len(cids)
    denom = max(n - 1, 1)
    return {int(cids[pos]): 1.0 - float(rank) / denom for rank, pos in enumerate(order)}


def _confidence(
    raw_scores: np.ndarray, floor: float, ceiling: float
) -> np.ndarray:
    if ceiling <= floor:
        return np.zeros(len(raw_scores), dtype=np.float64)
    return np.clip(
        (np.asarray(raw_scores, dtype=np.float64) - floor) / (ceiling - floor),
        0.0,
        1.0,
    )


def _candidate_sources(
    in_train: bool, in_coconut: bool, in_pubchem: bool, tiers: Sequence[str]
) -> tuple[str, ...]:
    present = set(tiers)
    if in_train:
        present.add("train")
    if in_coconut:
        present.add("coconut")
    if in_pubchem:
        present.add("pubchem")
    return tuple(s for s in _SOURCE_ORDER if s in present)


def _tier_contribution(
    result: TierResult,
    rank_map: Dict[int, float],
    weight: float,
    floor: Optional[float],
    ceiling: Optional[float],
    mode: str,
) -> Dict[int, float]:
    cids = np.asarray(result.candidate_ids, dtype=np.int64)
    if len(cids) == 0 or weight == 0.0:
        return {}
    if mode == "hybrid" and floor is not None:
        conf = _confidence(result.raw_scores, floor, ceiling)
    else:
        conf = np.ones(len(cids), dtype=np.float64)
    out: Dict[int, float] = {}
    for cid, value in zip(cids, conf):
        rank_score = rank_map.get(int(cid))
        if rank_score is None:
            continue
        out[int(cid)] = float(weight * value * rank_score)
    return out


def fuse_and_rank(
    tier_results: Sequence[TierResult],
    candidates: CandidateSet,
    config: FusionConfig,
    top_k: int = 25,
    rank_maps: Optional[dict[str, Dict[int, float]]] = None,
    mass_rank: Optional[Dict[int, float]] = None,
) -> List[RankedCandidate]:
    """Fuse tier evidence and return the deterministic top-``top_k`` list."""
    if len(candidates) == 0:
        return []

    if rank_maps is None:
        rank_maps = {r.tier: tier_rank_scores(r) for r in tier_results}

    cids = np.asarray(candidates.candidate_ids, dtype=np.int64)
    keys = np.asarray(candidates.inchikey14s, dtype=object)
    smiles = np.asarray(candidates.smiles, dtype=object)
    compat = np.asarray(candidates.mass_compat, dtype=np.float64)
    priors = np.asarray(candidates.priors, dtype=np.float64)

    fused = np.zeros(len(cids), dtype=np.float64)
    contributing: list[list[str]] = [[] for _ in range(len(cids))]
    cid_to_pos = {int(cid): pos for pos, cid in enumerate(cids)}

    tier_weight = {
        "tier1": config.w_t1,
        "tier2": config.w_t2,
        "tier3": config.w_t3,
        "fp": config.w_fp,
    }
    tier_floor = {
        "tier1": (config.tier1_floor, config.tier1_ceiling),
        "tier2": (config.tier2_floor, config.tier2_ceiling),
        "tier3": (0.0, 1.0),
        # fp raw scores are log-likelihoods (not in [0, 1]): rank only, no gate.
        "fp": (None, None),
    }
    for result in tier_results:
        name = result.tier
        weight = tier_weight.get(name, 0.0)
        if weight == 0.0:
            continue
        floor, ceiling = tier_floor.get(name, (0.0, 1.0))
        contributions = _tier_contribution(
            result,
            rank_maps.get(name, {}),
            weight,
            floor,
            ceiling,
            config.mode,
        )
        for cid, value in contributions.items():
            pos = cid_to_pos.get(cid)
            if pos is None:
                continue
            fused[pos] += value
            contributing[pos].append(name)

    if config.mode == "hybrid":
        if mass_rank is None:
            mass_rank = mass_rank_scores(candidates)
        for pos, cid in enumerate(cids):
            fused[pos] += config.w_mass * mass_rank.get(int(cid), 0.0)
            fused[pos] += config.w_prior * priors[pos]
    else:
        fused += config.w_mass * compat + config.w_prior * priors

    order = np.lexsort((cids, keys, -fused))

    selected: list[int] = []
    seen_keys: set[str] = set()
    for pos in order:
        key = str(keys[pos])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        selected.append(int(pos))
        if len(selected) >= top_k:
            break

    ranked: list[RankedCandidate] = []
    for rank, pos in enumerate(selected, start=1):
        tiers = contributing[pos]
        if not tiers:
            tiers = ["backfill"]
        ranked.append(
            RankedCandidate(
                smiles=str(smiles[pos]),
                inchikey14=str(keys[pos]),
                score=float(fused[pos]),
                sources=_candidate_sources(
                    bool(candidates.in_train[pos]),
                    bool(candidates.in_coconut[pos]),
                    bool(candidates.in_pubchem[pos]),
                    tiers,
                ),
                rank=rank,
            )
        )
    return ranked
