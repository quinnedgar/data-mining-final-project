"""
Deterministic GroupKFold splits by ``inchikey14`` and evaluation modes (C12).
"""
from __future__ import annotations

import hashlib
from typing import Iterable, Sequence

import pandas as pd

from ..config import Config

MODES = ("closed_world", "novel_db", "novel_strict", "enveda_np_holdout")


def stable_int(text: str, seed: int = 42) -> int:
    h = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big", signed=False)


def assign_folds(
    keys: Iterable[str], n_splits: int = 5, seed: int = 42
) -> dict[str, int]:
    """Assign whole groups to folds with a stable hash (GroupKFold semantics)."""
    return {str(k): stable_int(str(k), seed) % n_splits for k in keys}


def fold_keys(keys: Sequence[str], fold: int, n_splits: int = 5, seed: int = 42) -> set:
    folds = assign_folds(keys, n_splits=n_splits, seed=seed)
    return {k for k, f in folds.items() if f == fold}


def stable_shuffle(keys: Iterable[str], seed: int = 42) -> list[str]:
    return sorted((str(k) for k in keys), key=lambda k: stable_int(k, seed))


def sample_keys(keys: Iterable[str], limit: int, seed: int = 42) -> list[str]:
    ordered = stable_shuffle(keys, seed=seed)
    if limit and limit > 0:
        return ordered[:limit]
    return ordered


def enveda_np_keys(config: Config) -> set:
    """Keys from the 250-row ``enveda-np-examples`` library."""
    aggs = pd.read_parquet(config.paths.structure_aggregates, columns=["inchikey14", "libraries"])
    out = set()
    for key, libs in zip(aggs["inchikey14"], aggs["libraries"]):
        if libs is not None and "enveda-np-examples" in libs:
            out.add(str(key))
    return out


def heldout_keys(
    all_keys: Sequence[str],
    mode: str,
    fold: int,
    config: Config,
    n_splits: int = 5,
) -> set:
    """Return the held-out key set for a mode/fold."""
    if mode not in MODES:
        raise ValueError(f"unknown split mode: {mode}")
    if mode == "enveda_np_holdout":
        return enveda_np_keys(config) & set(map(str, all_keys))
    return fold_keys(all_keys, fold, n_splits=n_splits, seed=config.runtime.seed)
