#!/usr/bin/env python3
"""Build packed Morgan fingerprints for every catalog candidate.

Usage:
    ./venv/bin/python attempt1/scripts/03_build_fingerprints.py
    ./venv/bin/python attempt1/scripts/03_build_fingerprints.py --limit 2000 \
        --output-dir /tmp/fp_smoke
"""
import argparse
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import rdkit

from attempt1.src.casmi.config import Config
from attempt1.src.casmi.corpus.build_catalogs import config_hash
from attempt1.src.casmi.features.fingerprints import build_fingerprint_matrix, n_bytes
from attempt1.src.casmi.io import write_manifest


def _provenance(path: Path) -> dict:
    stat = path.stat()
    return {"bytes": int(stat.st_size), "mtime": float(stat.st_mtime)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build catalog fingerprints")
    parser.add_argument("--config", default="attempt1/configs/default.json")
    parser.add_argument("--limit", type=int, default=0,
                        help="only fingerprint the first N rows (smoke tests)")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    config = Config.load(args.config)
    catalog_path = Path(config.paths.artifact_root) / "catalogs" / "candidates.parquet"
    if not catalog_path.exists():
        raise SystemExit(
            f"Missing catalog {catalog_path}; run 02_build_catalogs.py first"
        )

    catalog = pd.read_parquet(catalog_path, columns=["candidate_id", "smiles"])
    if args.limit and args.limit > 0:
        catalog = catalog.head(args.limit).copy()

    cids = catalog["candidate_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(cids, np.arange(len(catalog), dtype=np.int64)):
        raise SystemExit(
            "catalog candidate_id must be contiguous 0..N-1 to index fingerprint rows"
        )

    radius = config.fp.radius
    n_bits = config.fp.n_bits
    started = time.perf_counter()
    packed, mask = build_fingerprint_matrix(
        catalog["smiles"].tolist(),
        radius=radius,
        n_bits=n_bits,
        show_progress=not args.quiet,
    )
    elapsed = time.perf_counter() - started

    out_dir = Path(args.output_dir or (Path(config.paths.artifact_root) / "fingerprints"))
    out_dir.mkdir(parents=True, exist_ok=True)
    fp_path = out_dir / "catalog_fp.npy"
    mask_path = out_dir / "catalog_fp_mask.npy"
    np.save(fp_path, packed)
    np.save(mask_path, mask)

    invalid = np.flatnonzero(~mask)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "config_hash": config_hash(config),
        "catalog_path": str(catalog_path),
        "catalog_rows": int(len(catalog)),
        "fingerprint_rows": int(packed.shape[0]),
        "radius": int(radius),
        "n_bits": int(n_bits),
        "n_bytes_per_row": int(n_bytes(n_bits)),
        "n_valid": int(mask.sum()),
        "n_invalid": int((~mask).sum()),
        "invalid_examples": [
            str(catalog["smiles"].iloc[i]) for i in invalid[:10].tolist()
        ],
        "elapsed_seconds": float(elapsed),
        "rdkit_version": rdkit.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "python_version": platform.python_version(),
        "outputs": {
            str(fp_path): _provenance(fp_path),
            str(mask_path): _provenance(mask_path),
        },
    }
    write_manifest(manifest, str(out_dir / "build_fingerprints_manifest.json"))

    print(
        f"Wrote {packed.shape[0]:,} fingerprints ({n_bits} bits, "
        f"{n_bytes(n_bits)} B/row) to {out_dir} in {elapsed:.1f}s; "
        f"invalid={manifest['n_invalid']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
