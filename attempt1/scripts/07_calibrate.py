#!/usr/bin/env python
"""
Fusion calibration on the realistic validation modes (TASK 9).

Usage:
    ./venv/bin/python attempt1/scripts/07_calibrate.py --config attempt1/configs/m5.json \\
        --modes known_loo,novel_coconut --query-libraries timstof \\
        --max-query-spectra 4 --limit-molecules 50 \\
        --output-dir attempt1/artifacts/calibration/task9
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from attempt1.src.casmi.config import Config
from attempt1.src.casmi.eval.calibrate import DEFAULT_OBJECTIVE, calibrate_fusion
from attempt1.src.casmi.eval.harness import LOO_SCOPES
from attempt1.src.casmi.eval.splits import TIMSTOF_LIBRARIES


def _parse_pairs(value: str) -> dict:
    out = {}
    for item in value.split(","):
        if item.strip():
            name, weight = item.split(":")
            out[name.strip()] = float(weight)
    return out


def main():
    parser = argparse.ArgumentParser(description="Calibrate fusion on known_loo/novel_coconut")
    parser.add_argument("--config", default="attempt1/configs/m5.json",
                        help="Path to config JSON")
    parser.add_argument("--modes", default="known_loo,novel_coconut",
                        help="Comma-separated modes to calibrate on")
    parser.add_argument("--folds", default="0,1,2,3,4",
                        help="Comma-separated folds")
    parser.add_argument("--limit-molecules", type=int, default=50,
                        help="Queries per fold")
    parser.add_argument("--weight-step", type=float, default=0.1,
                        help="Step size for the coarse weight grid")
    parser.add_argument("--refine-step", type=float, default=0.05,
                        help="Step size for the local refinement grid")
    parser.add_argument("--refine-radius", type=float, default=0.1,
                        help="Local refinement radius around the best weights")
    parser.add_argument("--objective",
                        default=",".join(f"{k}:{v}" for k, v in DEFAULT_OBJECTIVE.items()),
                        help="mode:weight pairs for the objective (weighted mean MRR@25)")
    parser.add_argument("--constraints", default="",
                        help="optional mode:min_mrr pairs, e.g. known_loo:0.3")
    parser.add_argument("--query-libraries", default="timstof",
                        help="'timstof', '' (all), or comma-separated libraries")
    parser.add_argument("--max-query-spectra", type=int, default=4)
    parser.add_argument("--loo-scope", default="library", choices=LOO_SCOPES)
    parser.add_argument("--no-refine", action="store_true",
                        help="Skip local refinement")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory for calibration artifacts")
    parser.add_argument("--artifact-root", default=None,
                        help="Override artifact root from config")
    args = parser.parse_args()

    config = Config.load(args.config)
    if args.artifact_root:
        config.paths.artifact_root = args.artifact_root

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not args.query_libraries:
        query_libraries = None
    elif args.query_libraries.strip().lower() == "timstof":
        query_libraries = list(TIMSTOF_LIBRARIES)
    else:
        query_libraries = [v.strip() for v in args.query_libraries.split(",") if v.strip()]
    folds = [int(f.strip()) for f in args.folds.split(",") if f.strip()]

    try:
        report = calibrate_fusion(
            config,
            modes=modes,
            folds=folds,
            limit_molecules=args.limit_molecules,
            weight_step=args.weight_step,
            refine_step=args.refine_step,
            refine_radius=args.refine_radius,
            artifact_root=config.paths.artifact_root,
            output_dir=args.output_dir,
            objective_weights=_parse_pairs(args.objective),
            constraints=_parse_pairs(args.constraints),
            refine=not args.no_refine,
            query_libraries=query_libraries,
            max_query_spectra=args.max_query_spectra,
            loo_scope=args.loo_scope,
        )
        print("Calibration completed successfully")
        print(f"Best objective: {report['best_objective']:.4f}")
        return 0
    except Exception as e:
        print(f"Calibration failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())