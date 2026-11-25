#!/usr/bin/env python
"""Diagnose open-world ranking failures for TASK 8 / M5.

Caches one inference pass per query, then reports where the gold sits in the
candidate pool, which tiers can score it, and how fusion vs the mass-only
baseline rank it. Read-only with respect to model artifacts.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from attempt1.src.casmi.config import Config
from attempt1.src.casmi.eval.harness import (
    cache_fold,
    evaluate_cached,
    load_library_map,
)
from attempt1.src.casmi.eval.splits import MODES
from attempt1.src.casmi.pipeline.infer import load_artifacts
from attempt1.src.casmi.tiers.tier2_external import tier1_is_decisive


def _parse_list(value: str) -> list:
    return [v.strip() for v in value.split(",") if v.strip()]


def _gold_tier_score(result, gold_key, key_lookup):
    if result is None:
        return None
    target = key_lookup.get(gold_key)
    if target is None:
        return None
    cids = np.asarray(result.candidate_ids, dtype=np.int64)
    pos = np.flatnonzero(cids == target)
    if len(pos) == 0:
        return None
    return float(result.raw_scores[int(pos[0])])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="attempt1/configs/default.json")
    parser.add_argument("--modes", default="novel_db")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--limit-molecules", type=int, default=50)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = Config.load(args.config)
    modes = _parse_list(args.modes)
    folds = [int(f) for f in _parse_list(args.folds)]
    for mode in modes:
        if mode not in MODES:
            raise SystemExit(f"unknown mode {mode}; choose from {MODES}")

    run_id = args.run_id or datetime.now(timezone.utc).strftime(
        "m5_diagnosis_%Y%m%dT%H%M%SZ"
    )
    out_dir = Path(
        args.output_dir or (Path(config.paths.artifact_root) / "eval" / run_id)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading artifacts...")
    base = load_artifacts(config)
    libs = load_library_map(config)

    summary = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "limit_molecules": args.limit_molecules,
        "modes": {},
    }
    all_rows = []

    for mode in modes:
        mode_folds = [0] if mode == "enveda_np_holdout" else folds
        for fold in mode_folds:
            print(f"[{mode}] caching fold {fold} ...")
            cached = cache_fold(
                config,
                mode,
                fold,
                limit_molecules=args.limit_molecules,
                base=base,
                library_map=libs,
            )
            metrics = evaluate_cached(
                config,
                cached,
                library_map=libs,
                mode=mode,
                fold=fold,
                limit_molecules=args.limit_molecules,
            )
            key_to_cid = {
                str(k): int(c)
                for c, k in zip(base.catalog["candidate_id"], base.catalog["inchikey14"])
            }
            for cq, rec in zip(cached, metrics["records"]):
                t1_gold = _gold_tier_score(cq.tier1, cq.gold_key, key_to_cid)
                t2_gold = _gold_tier_score(cq.tier2, cq.gold_key, key_to_cid)
                t1_max = (
                    float(np.max(cq.tier1.raw_scores)) if cq.tier1 is not None else None
                )
                t2_max = (
                    float(np.max(cq.tier2.raw_scores)) if cq.tier2 is not None else None
                )
                row = {
                    "mode": mode,
                    "fold": fold,
                    "molecule_id": cq.gold_key,
                    "libraries": "|".join(cq.libraries),
                    "n_candidates": rec["n_candidates"],
                    "n_train_candidates": rec["n_train_candidates"],
                    "gold_in_train": bool(cq.candidates.in_train.any())
                    and cq.gold_key
                    in set(map(str, cq.candidates.inchikey14s[cq.candidates.in_train])),
                    "gold_in_coconut": cq.gold_key
                    in set(
                        map(
                            str,
                            cq.candidates.inchikey14s[cq.candidates.in_coconut],
                        )
                    ),
                    "gold_in_pubchem": cq.gold_key
                    in set(
                        map(
                            str,
                            cq.candidates.inchikey14s[cq.candidates.in_pubchem],
                        )
                    ),
                    "tier1_decisive": tier1_is_decisive(
                        cq.tier1, config.tier2.activation_gate
                    ),
                    "tier1_max": t1_max,
                    "tier2_max": t2_max,
                    "tier1_gold": t1_gold,
                    "tier2_gold": t2_gold,
                    "gold_scored": t1_gold is not None or t2_gold is not None,
                    "rank": rec["rank"],
                    "baseline_rank": rec["baseline_rank"],
                    "candidate_rank": rec["candidate_rank"],
                    "fused_wins": bool(
                        rec["rank"] is not None
                        and (
                            rec["baseline_rank"] is None
                            or rec["rank"] < rec["baseline_rank"]
                        )
                    ),
                }
                all_rows.append(row)

            unscored = [r for r in all_rows if r["mode"] == mode and r["fold"] == fold]
            unscored = [r for r in unscored if not r["gold_scored"]]
            print(
                f"  n={metrics['n_molecules']} MRR={metrics['mrr@25']:.4f} "
                f"baseline={metrics['baseline_mrr@25']:.4f} "
                f"gold_unscored={len(unscored)}"
            )
            summary["modes"].setdefault(mode, {})[str(fold)] = {
                "n_molecules": metrics["n_molecules"],
                "mrr@25": metrics["mrr@25"],
                "baseline_mrr@25": metrics["baseline_mrr@25"],
                "recall@25": metrics["recall@25"],
                "candidate_recall@50": metrics.get("candidate_recall@50"),
                "candidate_recall@500": metrics.get("candidate_recall@500"),
                "mean_candidates": metrics["mean_candidates"],
                "fallback_rate": metrics["fallback_rate"],
                "gold_scored_rate": float(
                    np.mean([r["gold_scored"] for r in all_rows if r["mode"] == mode and r["fold"] == fold])
                )
                if all_rows
                else 0.0,
                "tier1_decisive_rate": float(
                    np.mean([r["tier1_decisive"] for r in all_rows if r["mode"] == mode and r["fold"] == fold])
                )
                if all_rows
                else 0.0,
                "per_library": metrics.get("per_library", {}),
            }

    rows = pd.DataFrame(all_rows)
    rows.to_csv(out_dir / "diagnosis_queries.csv", index=False)
    with open(out_dir / "diagnosis_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nWrote {out_dir}")
    for mode, folds_data in summary["modes"].items():
        mrr = np.mean([v["mrr@25"] for v in folds_data.values()])
        base_mrr = np.mean([v["baseline_mrr@25"] for v in folds_data.values()])
        scored = np.mean([v["gold_scored_rate"] for v in folds_data.values()])
        decisive = np.mean([v["tier1_decisive_rate"] for v in folds_data.values()])
        print(
            f"  {mode:14s} MRR={mrr:.4f} baseline={base_mrr:.4f} "
            f"gold_scored={scored:.3f} tier1_decisive={decisive:.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
