#!/usr/bin/env python
"""
Fusion weight calibration for M3 Tier 2b.

Usage:
    python attempt1/scripts/07_calibrate.py --config /tmp/m3.json --limit-molecules 50
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from attempt1.src.casmi.config import Config
from attempt1.src.casmi.eval.calibrate import calibrate_fusion


def main():
    parser = argparse.ArgumentParser(description="Calibrate fusion weights (M3 Tier 2b)")
    parser.add_argument("--config", default="attempt1/configs/default.json",
                        help="Path to config JSON")
    parser.add_argument("--modes", default="closed_world,novel_db",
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
    parser.add_argument("--closed-world-floor", type=float, default=0.9539,
                        help="Minimum closed-world MRR@25 constraint")
    parser.add_argument("--enveda-floor", type=float, default=0.0694,
                        help="Minimum enveda-180 subset MRR@25 constraint")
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
            closed_world_floor=args.closed_world_floor,
            enveda_floor=args.enveda_floor,
            refine=not args.no_refine,
        )
        print("Calibration completed successfully")
        print(f"Best novel_db MRR: {report['best_novel_db_mrr']:.4f}")
        return 0
    except Exception as e:
        print(f"Calibration failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())