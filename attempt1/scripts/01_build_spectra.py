#!/usr/bin/env python3
"""Build binned spectrum corpus from train.parquet.

Usage:
    python -m attempt1.scripts.01_build_spectra --sample-fraction 0.01
    python -m attempt1.scripts.01_build_spectra  # full build
"""
import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from attempt1.src.casmi.config import Config
from attempt1.src.casmi.corpus.build_spectra import build_spectrum_corpus, build_reference_map, self_match_test


def main():
    parser = argparse.ArgumentParser(description="Build spectrum corpus")
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=1.0,
        help="Fraction of data to process (default: 1.0 for full build)",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=200000,
        help="Shard size for processing (default: 200000)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: attempt1/artifacts/spectra)",
    )
    parser.add_argument(
        "--skip-refmap",
        action="store_true",
        help="Skip building reference map",
    )
    parser.add_argument(
        "--self-match-test",
        action="store_true",
        help="Run self-match cosine test after build",
    )
    args = parser.parse_args()
    
    config = Config.load("attempt1/configs/default.json")
    
    print("=" * 60)
    print("Building spectrum corpus")
    print(f"  Sample fraction: {args.sample_fraction}")
    print(f"  Shard size: {args.shard_size}")
    print("=" * 60)
    
    # Build corpus
    manifest = build_spectrum_corpus(
        config,
        sample_fraction=args.sample_fraction,
        shard_size=args.shard_size,
        output_dir=args.output_dir,
    )
    
    print(f"\nCorpus built:")
    print(f"  Spectra: {manifest['total_spectra']:,}")
    print(f"  Peaks: {manifest['total_peaks']:,}")
    print(f"  Losses: {manifest['total_losses']:,}")
    
    # Build reference map
    if not args.skip_refmap:
        print("\nBuilding reference map...")
        ref_manifest = build_reference_map(config)
        print(f"  Structures: {ref_manifest['num_structures']:,}")
        print(f"  Spectra in map: {ref_manifest['total_spectra']:,}")
    
    # Self-match test
    if args.self_match_test or args.sample_fraction < 1.0:
        spectra_dir = args.output_dir or str(Path(config.paths.artifact_root) / "spectra")
        print("\nRunning self-match test...")
        mean_cos = self_match_test(spectra_dir, num_tests=100)
        print(f"  Mean self-match cosine: {mean_cos:.6f}")
        if mean_cos < 0.99:
            print(f"  WARNING: Self-match cosine below 0.99!")
            sys.exit(1)
    
    print("\nDone!")
    return 0


if __name__ == "__main__":
    sys.exit(main())