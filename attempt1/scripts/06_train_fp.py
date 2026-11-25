#!/usr/bin/env python
"""
Train fingerprint predictor for M3 Tier 2b.

Usage:
    python attempt1/scripts/06_train_fp.py --config attempt1/configs/default.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from attempt1.src.casmi.config import Config
from attempt1.src.casmi.models.train_fp import run_training


def main():
    parser = argparse.ArgumentParser(description="Train fingerprint predictor (M3 Tier 2b)")
    parser.add_argument("--config", default="attempt1/configs/default.json",
                        help="Path to config JSON")
    parser.add_argument("--max-structures", type=int, default=None,
                        help="Maximum structures to train on (for testing)")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory for models (default: artifact_root/models)")
    parser.add_argument("--artifact-root", default=None,
                        help="Override artifact root from config")
    args = parser.parse_args()

    config = Config.load(args.config)
    if args.artifact_root:
        config.paths.artifact_root = args.artifact_root

    try:
        manifest = run_training(
            config,
            config.paths.artifact_root,
            args.max_structures,
            args.output_dir,
        )
        print("Training completed successfully")
        print(f"Manifest: {manifest}")
        return 0
    except Exception as e:
        print(f"Training failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())