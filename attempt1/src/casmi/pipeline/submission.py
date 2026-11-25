"""
Submission writer and validator (C11).

The writer consumes the same ranked candidates produced by the inference
orchestrator used during evaluation. It recomputes structure identity from the
predicted SMILES instead of trusting catalog keys, deduplicates by InChIKey14,
and writes the competition CSV with one ``molecule_id`` per row.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ..contracts import CandidateSet, RankedCandidate
from ..identity import canonical_smiles, smiles_to_inchikey14

MAX_ENTRIES = 25
FALLBACK_SMILES = "C"
SUBMISSION_COLUMNS = ["molecule_id", "smiles"]


@dataclass
class SubmissionStats:
    rows: int = 0
    total_entries: int = 0
    min_entries: int = 0
    max_entries: int = 0
    fallback_rows: int = 0
    missing_prediction_rows: int = 0
    invalid_removed: int = 0
    duplicate_removed: int = 0
    backfilled: int = 0
    partial: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def read_sample_ids(path: str) -> list[str]:
    """Return the canonical molecule order from ``sample_submission.csv``."""
    df = pd.read_csv(path)
    if "molecule_id" not in df.columns:
        raise ValueError(f"{path} has no molecule_id column")
    ids = df["molecule_id"].astype(str).tolist()
    if not ids:
        raise ValueError(f"{path} contains no molecule IDs")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path} contains duplicate molecule IDs")
    return ids


def _canonical_entry(smiles: object) -> Optional[tuple[str, str]]:
    if smiles is None:
        return None
    text = str(smiles)
    if not text:
        return None
    canon = canonical_smiles(text)
    if canon is None:
        return None
    key = smiles_to_inchikey14(canon)
    if key is None:
        return None
    return canon, key


def _append_ranked(
    entries: list[str],
    seen: set[str],
    ranked: Iterable[RankedCandidate],
    stats: SubmissionStats,
    limit: int,
) -> None:
    for candidate in ranked:
        if len(entries) >= limit:
            break
        parsed = _canonical_entry(candidate.smiles)
        if parsed is None:
            stats.invalid_removed += 1
            continue
        canon, key = parsed
        if key in seen:
            stats.duplicate_removed += 1
            continue
        seen.add(key)
        entries.append(canon)
        stats.total_entries += 1


def _backfill(
    entries: list[str],
    seen: set[str],
    candidates: CandidateSet,
    stats: SubmissionStats,
    limit: int,
) -> None:
    if len(entries) >= limit or len(candidates) == 0:
        return
    compat = np.asarray(candidates.mass_compat, dtype=np.float64)
    priors = np.asarray(candidates.priors, dtype=np.float64)
    cids = np.asarray(candidates.candidate_ids, dtype=np.int64)
    order = np.lexsort((cids, -priors, -compat))
    for pos in order:
        if len(entries) >= limit:
            break
        parsed = _canonical_entry(candidates.smiles[pos])
        if parsed is None:
            stats.invalid_removed += 1
            continue
        canon, key = parsed
        if key in seen:
            stats.duplicate_removed += 1
            continue
        seen.add(key)
        entries.append(canon)
        stats.total_entries += 1
        stats.backfilled += 1


def build_submission_rows(
    sample_ids: Sequence[str],
    ranked_by_id: Mapping[str, Sequence[RankedCandidate]],
    candidates_by_id: Optional[Mapping[str, CandidateSet]] = None,
    target_entries: int = MAX_ENTRIES,
    fallback_smiles: str = FALLBACK_SMILES,
    partial: bool = False,
) -> tuple[pd.DataFrame, SubmissionStats]:
    """Build and validate submission rows in canonical sample order."""
    if target_entries < 1 or target_entries > MAX_ENTRIES:
        raise ValueError(f"target_entries must be in 1..{MAX_ENTRIES}")
    fallback = _canonical_entry(fallback_smiles)
    if fallback is None:
        raise ValueError("fallback smiles is not valid")

    stats = SubmissionStats(rows=len(sample_ids), partial=partial)
    lengths: list[int] = []
    rows: list[dict] = []

    for molecule_id in sample_ids:
        entries: list[str] = []
        seen: set[str] = set()
        ranked = ranked_by_id.get(str(molecule_id))
        if ranked is None:
            stats.missing_prediction_rows += 1
        else:
            _append_ranked(entries, seen, ranked, stats, target_entries)

        if candidates_by_id is not None:
            candidates = candidates_by_id.get(str(molecule_id))
            if candidates is not None:
                _backfill(entries, seen, candidates, stats, target_entries)

        if not entries:
            canon, key = fallback
            entries.append(canon)
            seen.add(key)
            stats.fallback_rows += 1
            stats.total_entries += 1

        lengths.append(len(entries))
        rows.append({"molecule_id": str(molecule_id), "smiles": ";".join(entries)})

    stats.min_entries = min(lengths) if lengths else 0
    stats.max_entries = max(lengths) if lengths else 0
    df = pd.DataFrame(rows, columns=SUBMISSION_COLUMNS)
    validate_submission(df, sample_ids, allow_partial=partial)
    return df, stats


def validate_submission(
    df: pd.DataFrame,
    sample_ids: Sequence[str],
    allow_partial: bool = False,
) -> dict:
    """Validate schema, row order, SMILES, list length, and InChIKey uniqueness."""
    errors: list[str] = []
    if list(df.columns) != SUBMISSION_COLUMNS:
        errors.append(f"columns must be {SUBMISSION_COLUMNS}, got {list(df.columns)}")
    if len(df) == 0:
        errors.append("submission has no rows")

    ids = df["molecule_id"].astype(str).tolist() if "molecule_id" in df else []
    expected = list(sample_ids[: len(ids)]) if allow_partial else list(sample_ids)
    if ids != expected:
        errors.append("molecule_id order or ID set does not match sample submission")
    if len(set(ids)) != len(ids):
        errors.append("molecule_id values are not unique")

    total = 0
    for row_idx, row in df.iterrows():
        molecule_id = row.get("molecule_id")
        smiles_text = row.get("smiles")
        if pd.isna(molecule_id) or str(molecule_id) == "":
            errors.append(f"row {row_idx}: empty molecule_id")
            continue
        if pd.isna(smiles_text) or str(smiles_text) == "":
            errors.append(f"row {row_idx}: empty smiles")
            continue
        entries = str(smiles_text).split(";")
        if not 1 <= len(entries) <= MAX_ENTRIES:
            errors.append(
                f"row {row_idx}: {len(entries)} entries is outside 1..{MAX_ENTRIES}"
            )
        keys: list[str] = []
        for entry_idx, entry in enumerate(entries):
            if not entry or entry != entry.strip():
                errors.append(f"row {row_idx}: invalid empty/padded entry {entry_idx}")
                continue
            canon = canonical_smiles(entry)
            key = smiles_to_inchikey14(entry) if canon is not None else None
            if key is None:
                errors.append(f"row {row_idx}: invalid SMILES at entry {entry_idx}")
                continue
            keys.append(key)
        if len(set(keys)) != len(keys):
            errors.append(f"row {row_idx}: duplicate InChIKey14 entries")
        total += len(entries)

    if errors:
        raise ValueError("submission validation failed:\n- " + "\n- ".join(errors[:20]))
    return {
        "rows": len(df),
        "total_entries": total,
        "min_entries": int(min(len(str(x).split(";")) for x in df["smiles"])),
        "max_entries": int(max(len(str(x).split(";")) for x in df["smiles"])),
    }


def write_submission(
    df: pd.DataFrame,
    output_path: str,
    sample_ids: Sequence[str],
    allow_partial: bool = False,
) -> dict:
    """Validate and write ``submission.csv`` plus a JSON sidecar of statistics."""
    report = validate_submission(df, sample_ids, allow_partial=allow_partial)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError(f"failed to write non-empty submission at {output}")
    return report
