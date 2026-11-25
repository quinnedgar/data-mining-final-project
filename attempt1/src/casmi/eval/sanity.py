"""
Cheap sanity checks for the evaluation plumbing (C12).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import Config
from ..ranking.spectral import cosine_binned
from .metrics import mrr_at_k, recall_at_k


def toy_mrr_cases() -> dict:
    """Known-answer MRR/Recall checks (rank 1, 5, >25, missing, duplicates)."""
    cases = {
        "rank1": [1],
        "rank5": [5],
        "rank25": [25],
        "rank26": [26],
        "mixed": [1, 2, 5, 26, None],
        "duplicate_rank1": [1, 1],
    }
    expected = {
        "rank1": (1.0, 1.0),
        "rank5": (0.2, 1.0),
        "rank25": (0.04, 1.0),
        "rank26": (0.0, 0.0),
        "mixed": ((1 + 0.5 + 0.2) / 5, 3 / 5),
        "duplicate_rank1": (1.0, 1.0),
    }
    results = {}
    for name, ranks in cases.items():
        mrr = mrr_at_k(ranks, 25)
        rec = recall_at_k(ranks, 25)
        exp_mrr, exp_rec = expected[name]
        results[name] = {
            "mrr": mrr,
            "recall": rec,
            "pass": bool(np.isclose(mrr, exp_mrr) and np.isclose(rec, exp_rec)),
        }
    return results


def identity_round_trip(config: Config, n: int = 20) -> dict:
    """Canonicalize catalog SMILES and re-derive the key on a small sample."""
    import pandas as pd

    from ..identity import canonical_smiles, smiles_to_inchikey14

    path = f"{config.paths.artifact_root}/catalogs/candidates.parquet"
    catalog = pd.read_parquet(path, columns=["inchikey14", "smiles"])
    sample = catalog.sample(n=min(n, len(catalog)), random_state=config.runtime.seed)
    agree = 0
    for _, row in sample.iterrows():
        canon = canonical_smiles(row["smiles"])
        if canon is not None and smiles_to_inchikey14(canon) == row["inchikey14"]:
            agree += 1
    return {"n": len(sample), "agree": agree, "rate": agree / len(sample) if len(sample) else 0.0}


def self_match_cosine(tier1, n: int = 25, seed: int = 42) -> dict:
    """Cosine of randomly sampled corpus spectra against themselves (M0 check)."""
    total = len(tier1.meta)
    if total == 0:
        return {"n": 0, "min": 0.0, "mean": 0.0, "pass": False}
    rng = np.random.default_rng(seed)
    idx = rng.choice(total, size=min(n, total), replace=False)
    values = []
    for i in idx:
        pb, pi, _, _ = tier1.get_ref_arrays(int(i))
        if len(pi) == 0:
            continue
        values.append(float(cosine_binned(pb, pi, pb, pi)))
    if not values:
        return {"n": 0, "min": 0.0, "mean": 0.0, "pass": False}
    return {
        "n": len(values),
        "min": float(min(values)),
        "mean": float(np.mean(values)),
        "pass": bool(min(values) >= 0.99),
    }


def exact_mass_baseline_ranks(
    candidate_keys: list[list[str]], gold_keys: list[str]
) -> list[Optional[int]]:
    """Rank by candidate order (mass-sorted) for a baseline comparison."""
    out: list[Optional[int]] = []
    for cands, gold in zip(candidate_keys, gold_keys):
        out.append(cands.index(gold) + 1 if gold in cands else None)
    return out
