#!/usr/bin/env python3
"""Generate a Kaggle submission CSV from ``test.parquet``.

The script reuses the same artifact loader and inference orchestrator as the
evaluation harness. It never trains or re-scores with a separate path.

Examples:
    python attempt1/scripts/05_predict.py
    python attempt1/scripts/05_predict.py --dry-run
    python attempt1/scripts/05_predict.py --artifact-root /kaggle/input/casmi26-artifacts/artifacts \\
        --test /kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet \\
        --sample-submission /kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/sample_submission.csv \\
        --output /kaggle/working/submission.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from attempt1.src.casmi.config import Config
from attempt1.src.casmi.corpus.build_catalogs import config_hash
from attempt1.src.casmi.pipeline.infer import (
    infer_molecule_with_state,
    iter_test_queries,
    load_artifacts,
)
from attempt1.src.casmi.pipeline.submission import (
    build_submission_rows,
    read_sample_ids,
    write_submission,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="attempt1/configs/default.json",
        help="Path to the inference config JSON",
    )
    parser.add_argument("--test", default=None, help="Override raw_test path")
    parser.add_argument(
        "--sample-submission",
        default=None,
        help="Override sample_submission path",
    )
    parser.add_argument(
        "--artifact-root",
        default=None,
        help="Override artifact_root path",
    )
    parser.add_argument(
        "--output",
        default="submission.csv",
        help="Output CSV path (default: submission.csv)",
    )
    parser.add_argument("--run-id", default=None, help="Run identifier for the sidecar")
    parser.add_argument(
        "--limit-molecules",
        type=int,
        default=0,
        help="Smoke-run only: number of sample molecules to write (0 = all)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Local format check; writes under artifacts/submissions unless --output is set",
    )
    return parser.parse_args()


def _apply_overrides(config: Config, args: argparse.Namespace) -> None:
    if args.test:
        config.paths.raw_test = str(Path(args.test).expanduser())
    if args.sample_submission:
        config.paths.sample_submission = str(Path(args.sample_submission).expanduser())
    if args.artifact_root:
        config.paths.artifact_root = str(Path(args.artifact_root).expanduser())


def _resolve_output(args: argparse.Namespace, run_id: str) -> Path:
    if args.output != "submission.csv":
        return Path(args.output).expanduser()
    if args.dry_run:
        return (
            Path("attempt1/artifacts/submissions") / f"submission_{run_id}.csv"
        ).resolve()
    return Path("submission.csv").resolve()


def main() -> int:
    args = _parse_args()
    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    config = Config.load(str(config_path))
    _apply_overrides(config, args)

    test_path = Path(config.paths.raw_test)
    sample_path = Path(config.paths.sample_submission)
    artifact_root = Path(config.paths.artifact_root)
    if not test_path.exists():
        raise FileNotFoundError(f"test parquet not found: {test_path}")
    if not sample_path.exists():
        raise FileNotFoundError(f"sample submission not found: {sample_path}")
    if not artifact_root.exists():
        raise FileNotFoundError(f"artifact root not found: {artifact_root}")

    sample_ids = read_sample_ids(str(sample_path))
    partial = 0 < args.limit_molecules
    if partial:
        sample_ids = sample_ids[: args.limit_molecules]
        print(
            f"WARNING: smoke mode writes only {len(sample_ids)} rows; "
            "the result is not a valid full submission"
        )

    output_path = _resolve_output(args, run_id)
    print(f"Loading artifacts from {artifact_root} ...")
    artifacts = load_artifacts(config)

    print(f"Running inference on {len(sample_ids)} sample molecules ...")
    rows: dict[str, list] = {}
    candidate_sets: dict[str, object] = {}
    started = time.time()
    for pos, query in enumerate(
        iter_test_queries(config, limit_molecules=args.limit_molecules), start=1
    ):
        _, candidates, ranked = infer_molecule_with_state(query, artifacts, config)
        rows[query.molecule_id] = ranked
        candidate_sets[query.molecule_id] = candidates
        if pos % 25 == 0:
            print(f"  {pos} queries, {time.time() - started:.0f}s", flush=True)

    if not partial:
        missing = sorted(set(sample_ids) - set(rows))
        extra = sorted(set(rows) - set(sample_ids))
        if missing or extra:
            raise RuntimeError(
                "test/sample_submission molecule_id mismatch: "
                f"missing={missing[:5]} extra={extra[:5]}"
            )

    df, stats = build_submission_rows(
        sample_ids,
        rows,
        candidate_sets,
        target_entries=25,
        partial=partial,
    )
    report = write_submission(df, str(output_path), sample_ids, allow_partial=partial)

    sidecar = output_path.with_suffix(".stats.json")
    payload = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "config_hash": config_hash(config),
        "test_path": str(test_path),
        "sample_submission": str(sample_path),
        "artifact_root": str(artifact_root),
        "dry_run": bool(args.dry_run),
        "partial": partial,
        "report": report,
        "stats": stats.to_dict(),
    }
    sidecar.write_text(json.dumps(payload, indent=2))

    print(
        f"Wrote {output_path} ({report['rows']} rows, "
        f"entries {report['min_entries']}-{report['max_entries']})"
    )
    print(f"Wrote {sidecar}")
    print(
        f"Removed invalid={stats.invalid_removed}, duplicates={stats.duplicate_removed}, "
        f"backfilled={stats.backfilled}, fallback_rows={stats.fallback_rows}"
    )
    print(f"Elapsed {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
