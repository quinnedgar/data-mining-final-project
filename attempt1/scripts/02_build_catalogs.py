#!/usr/bin/env python3
"""Build unified candidate catalog and mass index.

Usage:
    python -m attempt1.scripts.02_build_catalogs
    python -m attempt1.scripts.02_build_catalogs --include-pubchem
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from attempt1.src.casmi.config import Config
from attempt1.src.casmi.corpus.build_catalogs import build_catalogs, build_mass_index


def main():
    parser = argparse.ArgumentParser(description="Build candidate catalogs and mass index")
    parser.add_argument(
        "--include-pubchem",
        action="store_true",
        help="Include PubChem candidates (warning: 115M rows, very slow)",
    )
    parser.add_argument(
        "--pubchem-chunk-size",
        type=int,
        default=1000000,
        help="Chunk size for PubChem streaming (default: 1M)",
    )
    args = parser.parse_args()
    
    config = Config.load("attempt1/configs/default.json")
    
    print("=" * 60)
    print("Building candidate catalogs")
    print(f"  Include PubChem: {args.include_pubchem}")
    print("=" * 60)
    
    # Build catalogs
    manifest = build_catalogs(
        config,
        include_pubchem=args.include_pubchem,
        pubchem_chunk_size=args.pubchem_chunk_size,
    )
    
    print(f"\nCatalog built:")
    print(f"  Total candidates: {manifest['total_candidates']:,}")
    print(f"  Train: {manifest['train_count']:,}")
    print(f"  COCONUT: {manifest['coconut_count']:,}")
    print(f"  PubChem: {manifest['pubchem_count']:,}")
    print(f"  Train-COCOUN overlap: {manifest['train_coconut_overlap']:,}")
    
    # Build mass index
    print("\nBuilding mass index...")
    index_manifest = build_mass_index(config)
    print(f"  Candidates indexed: {index_manifest['num_candidates']:,}")
    print(f"  Mass range: {index_manifest['mass_min']:.2f} - {index_manifest['mass_max']:.2f}")
    
    print("\nDone!")
    return 0


if __name__ == "__main__":
    sys.exit(main())