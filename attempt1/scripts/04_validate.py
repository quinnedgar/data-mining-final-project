#!/usr/bin/env python3
"""Evaluate the Tier 1 pipeline on deterministic GroupKFold splits.

Examples:
    ./venv/bin/python attempt1/scripts/04_validate.py --limit-molecules 50
    ./venv/bin/python attempt1/scripts/04_validate.py --modes closed_world,novel_db \\
        --folds 0 --limit-molecules 200
    ./venv/bin/python attempt1/scripts/04_validate.py --enveda --limit-molecules 0
    # Hidden-test-like validation (TASK 9):
    ./venv/bin/python attempt1/scripts/04_validate.py --config attempt1/configs/m5.json \\
        --modes known_loo,novel_coconut --query-libraries timstof \\
        --max-query-spectra 4 --limit-molecules 50 --no-sanity
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from attempt1.src.casmi.config import Config
from attempt1.src.casmi.corpus.build_catalogs import config_hash
from attempt1.src.casmi.eval.harness import evaluate_fold, save_metrics
from attempt1.src.casmi.eval.sanity import (
    identity_round_trip,
    self_match_cosine,
    toy_mrr_cases,
)
from attempt1.src.casmi.eval.harness import LOO_SCOPES
from attempt1.src.casmi.eval.splits import MODES, TIMSTOF_LIBRARIES
from attempt1.src.casmi.pipeline.infer import load_artifacts


def _parse_list(value: str) -> list:
    return [v.strip() for v in value.split(",") if v.strip()]


def _query_libraries(value: str):
    """``""`` = all libraries; ``timstof`` = hidden-test-like timsTOF libraries."""
    if not value:
        return None
    if value.strip().lower() == "timstof":
        return list(TIMSTOF_LIBRARIES)
    return _parse_list(value)


def _library_map(config: Config) -> dict:
    aggs = pd.read_parquet(
        config.paths.structure_aggregates, columns=["inchikey14", "libraries"]
    )
    return {
        str(k): list(libs) if libs is not None else []
        for k, libs in zip(aggs["inchikey14"], aggs["libraries"])
    }


def _aggregate(fold_metrics: list[dict]) -> dict:
    keys = [
        "n_molecules",
        "mrr@25",
        "recall@25",
        "baseline_mrr@25",
        "baseline_recall@25",
        "coverage",
        "candidate_recall@50",
        "candidate_recall@100",
        "candidate_recall@500",
        "candidate_recall@2000",
        "mean_candidates",
        "mean_train_candidates",
        "fallback_rate",
    ]
    out = {"folds": len(fold_metrics)}
    for key in keys:
        vals = [m[key] for m in fold_metrics if key in m]
        out[key] = float(np.mean(vals)) if vals else None

    # Per-library means are weighted by the number of molecules in each fold.
    lib_acc: dict[str, dict] = {}
    for m in fold_metrics:
        for lib, vals in (m.get("per_library") or {}).items():
            n = int(vals["n_molecules"])
            acc = lib_acc.setdefault(
                lib, {"n": 0, "mrr": 0.0, "recall": 0.0, "baseline": 0.0}
            )
            acc["n"] += n
            acc["mrr"] += float(vals["mrr@25"]) * n
            acc["recall"] += float(vals["recall@25"]) * n
            acc["baseline"] += float(vals["baseline_mrr@25"]) * n
    if lib_acc:
        out["per_library"] = {
            lib: {
                "n_molecules": acc["n"],
                "mrr@25": acc["mrr"] / acc["n"],
                "recall@25": acc["recall"] / acc["n"],
                "baseline_mrr@25": acc["baseline"] / acc["n"],
            }
            for lib, acc in sorted(lib_acc.items())
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="attempt1/configs/default.json")
    parser.add_argument("--modes", default="closed_world,novel_db,novel_strict")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--limit-molecules", type=int, default=200,
                        help="queries per fold; 0 = all")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--enveda", action="store_true",
                        help="also run enveda_np_holdout (fold 0)")
    parser.add_argument("--no-sanity", action="store_true")
    parser.add_argument("--query-libraries", default="",
                        help="restrict queries to these libraries "
                             "('timstof' = enveda-np-examples,enveda-180)")
    parser.add_argument("--max-query-spectra", type=int, default=0,
                        help="cap spectra per query (0 = all; hidden test median 3)")
    parser.add_argument("--loo-scope", default="library", choices=LOO_SCOPES,
                        help="known_loo: hide only query spectra (+duplicates) or "
                             "all gold spectra from the query library")
    args = parser.parse_args()
    query_libraries = _query_libraries(args.query_libraries)
    query_kwargs = {
        "query_libraries": query_libraries,
        "max_query_spectra": args.max_query_spectra,
        "loo_scope": args.loo_scope,
    }

    config = Config.load(args.config)
    modes = _parse_list(args.modes)
    folds = [int(f) for f in _parse_list(args.folds)]
    run_id = args.run_id or datetime.now(timezone.utc).strftime("tier1_%Y%m%dT%H%M%SZ")
    out_dir = Path(args.output_dir or (Path(config.paths.artifact_root) / "eval" / run_id))
    out_dir.mkdir(parents=True, exist_ok=True)

    for mode in modes:
        if mode not in MODES:
            raise SystemExit(f"unknown mode {mode}; choose from {MODES}")

    print("Loading artifacts...")
    base = load_artifacts(config)
    libs = _library_map(config)

    if not args.no_sanity:
        sanity = {
            "toy_mrr": toy_mrr_cases(),
            "self_match_cosine": self_match_cosine(base.tier1, n=25, seed=config.runtime.seed),
            "identity_round_trip": identity_round_trip(config, n=25),
        }
        with open(out_dir / "sanity.json", "w") as f:
            json.dump(sanity, f, indent=2, default=str)
        bad = [k for k, v in sanity["toy_mrr"].items() if not v["pass"]]
        print(
            f"Sanity: toy MRR failures={bad}; "
            f"self-match min={sanity['self_match_cosine']['min']:.6f}; "
            f"identity rate={sanity['identity_round_trip']['rate']:.2%}"
        )

    results = {}
    for mode in modes:
        mode_folds = [0] if mode == "enveda_np_holdout" else folds
        fold_metrics = []
        for fold in mode_folds:
            print(f"[{mode}] fold {fold} ...")
            m = evaluate_fold(
                config,
                mode,
                fold,
                limit_molecules=args.limit_molecules,
                base=base,
                library_map=libs,
                write_dir=str(out_dir),
                **query_kwargs,
            )
            fold_metrics.append(m)
            print(
                f"  n={m['n_molecules']} MRR@25={m['mrr@25']:.4f} "
                f"baseline={m.get('baseline_mrr@25', 0):.4f} "
                f"cand_recall@100={m.get('candidate_recall@100', 0):.3f}"
            )
        results[mode] = {
            "per_fold": [{k: v for k, v in m.items() if k != "records"} for m in fold_metrics],
            "aggregate": _aggregate(fold_metrics),
        }

    if args.enveda and "enveda_np_holdout" not in results:
        print("[enveda_np_holdout] ...")
        m = evaluate_fold(
            config,
            "enveda_np_holdout",
            0,
            limit_molecules=args.limit_molecules,
            base=base,
            library_map=libs,
            write_dir=str(out_dir),
            **query_kwargs,
        )
        results["enveda_np_holdout"] = {
            "per_fold": [{k: v for k, v in m.items() if k != "records"}],
            "aggregate": _aggregate([m]),
        }

    payload = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": args.config,
        "config_hash": config_hash(config),
        "limit_molecules": args.limit_molecules,
        "query_libraries": query_libraries,
        "max_query_spectra": args.max_query_spectra,
        "loo_scope": args.loo_scope,
        "modes": results,
    }
    save_metrics(payload, str(out_dir / "metrics.json"))
    with open(out_dir / "run_manifest.json", "w") as f:
        json.dump(
            {
                "created_utc": payload["created_utc"],
                "config_hash": payload["config_hash"],
                "command": " ".join(sys.argv),
                "seed": config.runtime.seed,
                "run_id": run_id,
            },
            f,
            indent=2,
        )

    print(f"\nWrote {out_dir / 'metrics.json'}")
    for mode, data in results.items():
        agg = data["aggregate"]
        print(
            f"  {mode:16s} MRR@25={agg['mrr@25']:.4f} "
            f"baseline={agg['baseline_mrr@25']:.4f} "
            f"recall@25={agg['recall@25']:.3f} "
            f"cand_recall@500={agg['candidate_recall@500']:.3f} "
            f"n={agg['n_molecules']:.0f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
