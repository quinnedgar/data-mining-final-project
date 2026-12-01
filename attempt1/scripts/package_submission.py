#!/usr/bin/env python3
"""Check, restore, build, and verify the CASMI submission package.

Usage:
    python attempt1/scripts/package_submission.py --check
    python attempt1/scripts/package_submission.py --restore
    python attempt1/scripts/package_submission.py --restore --force
    python attempt1/scripts/package_submission.py --build
    python attempt1/scripts/package_submission.py --build-code
    python attempt1/scripts/package_submission.py --build-artifacts
    python attempt1/scripts/package_submission.py --verify
    python attempt1/scripts/package_submission.py --build --output-dir /tmp/casmi_pkg
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_ZIP = ROOT / "data.zip"
REPO_ARTIFACT_ZIP = ROOT / "attempt1" / "artifacts.zip"
CODE_ZIP = ROOT / "attempt1" / "kaggle_submission" / "code_dataset.zip"
ARTIFACT_ZIP = ROOT / "attempt1" / "kaggle_submission" / "artifacts_dataset.zip"
CONFIG = ROOT / "attempt1" / "configs" / "task10_submit.json"
# TASK 10 spectrum->fingerprint MLP weights (path relative to the artifact root
# must match fp_mlp.model_path in CONFIG).
FP_MLP_MODEL = ROOT / "attempt1" / "artifacts" / "fp_mlp_full" / "model.npz"
HELPER = ROOT / "output" / "scripts" / "schema.py"

CODE_REQUIRED = [
    "attempt1/__init__.py",
    "attempt1/src/casmi/pipeline/infer.py",
    "attempt1/configs/task10_submit.json",
    "attempt1/src/casmi/features/fp_mlp.py",
    "attempt1/src/casmi/tiers/fp_channel.py",
    "attempt1/scripts/05_predict.py",
    "output/scripts/schema.py",
]

ARTIFACT_REQUIRED = [
    "artifacts/catalogs/candidates.parquet",
    "artifacts/indices/mass.npy",
    "artifacts/indices/mass_order.npy",
    "artifacts/spectra/meta.parquet",
    "artifacts/fingerprints/catalog_fp.npy",
    "artifacts/fingerprints/catalog_fp_mask.npy",
    "artifacts/fp_mlp_full/model.npz",
]

DATA_ARCHIVE_REQUIRED = [
    "data/raw/train.parquet",
    "data/raw/test.parquet",
    "data/raw/sample_submission.csv",
    "data/processed/spectrum_summaries.parquet",
    "data/competition_data/coconut_pubchem_candidates/coconut_candidates.parquet",
]

ARTIFACT_ARCHIVE_REQUIRED = [
    "attempt1/artifacts/catalogs/candidates.parquet",
    "attempt1/artifacts/indices/mass.npy",
    "attempt1/artifacts/spectra/meta.parquet",
    "attempt1/artifacts/fingerprints/catalog_fp.npy",
]

SKIP_NAMES = {"__pycache__", ".DS_Store"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def members(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        return [name for name in archive.namelist() if not name.endswith("/")]


def iter_files(root: Path, suffixes: set[str] | None = None):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_NAMES for part in path.parts):
            continue
        if path.suffix in SKIP_SUFFIXES:
            continue
        if suffixes is not None and path.suffix not in suffixes:
            continue
        yield path


def add_tree(archive: zipfile.ZipFile, root: Path, arc_prefix: str, suffixes=None):
    for path in iter_files(root, suffixes=suffixes):
        arcname = f"{arc_prefix}/{path.relative_to(root).as_posix()}"
        archive.write(path, arcname)


def add_file(archive: zipfile.ZipFile, path: Path):
    archive.write(path, path.relative_to(ROOT).as_posix())


def build_code_zip(destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        add_file(archive, ROOT / "attempt1" / "__init__.py")
        add_tree(archive, ROOT / "attempt1" / "src", "attempt1/src", {".py"})
        add_file(archive, CONFIG)
        add_file(archive, ROOT / "attempt1" / "scripts" / "05_predict.py")
        add_file(archive, HELPER)
    tmp.replace(destination)


def build_artifact_zip(destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    source = ROOT / "attempt1" / "artifacts"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("catalogs", "indices", "spectra", "fingerprints"):
            directory = source / name
            if not directory.is_dir():
                raise FileNotFoundError(f"Missing artifact directory: {directory}")
            add_tree(archive, directory, f"artifacts/{name}")
        if not FP_MLP_MODEL.is_file():
            raise FileNotFoundError(
                f"Missing fp-MLP model {FP_MLP_MODEL}; run "
                "08_train_fp_mlp.py --no-exclude --out-dir attempt1/artifacts/fp_mlp_full"
            )
        archive.write(FP_MLP_MODEL, "artifacts/fp_mlp_full/model.npz")
    tmp.replace(destination)


def verify_zip(path: Path, required: list[str], label: str) -> bool:
    if not path.is_file():
        print(f"FAIL {label}: missing {path}")
        return False
    try:
        present = set(members(path))
    except zipfile.BadZipFile:
        print(f"FAIL {label}: not a valid zip: {path}")
        return False
    missing = [name for name in required if name not in present]
    if missing:
        print(f"FAIL {label}: missing members: {', '.join(missing)}")
        return False
    print(f"OK   {label}: {path} ({path.stat().st_size} bytes)")
    print(f"     sha256 {sha256(path)}")
    return True


def check_config() -> bool:
    if not CONFIG.is_file():
        print(f"FAIL config: missing {CONFIG}")
        return False
    with CONFIG.open() as handle:
        config = json.load(handle)
    fusion = config.get("fusion", {})
    tiers = config.get("tiers", {})
    problems = []
    if fusion.get("mode") != "hybrid":
        problems.append(f"fusion.mode={fusion.get('mode')!r} (expected 'hybrid')")
    if not tiers.get("fp_mlp") or float(fusion.get("w_fp", 0.0)) <= 0:
        problems.append("fp_mlp channel disabled (tiers.fp_mlp / fusion.w_fp)")
    model_rel = config.get("fp_mlp", {}).get("model_path")
    if model_rel != "fp_mlp_full/model.npz":
        problems.append(f"fp_mlp.model_path={model_rel!r} (expected fp_mlp_full/model.npz)")
    if not FP_MLP_MODEL.is_file():
        problems.append(f"missing model {FP_MLP_MODEL}")
    if problems:
        print("FAIL config: " + "; ".join(problems))
        return False
    print(f"OK   config: {CONFIG.relative_to(ROOT)} (hybrid, fp_mlp on, w_fp={fusion['w_fp']})")
    return True


def check_helper() -> bool:
    if not HELPER.is_file():
        print(f"FAIL helper: missing {HELPER}")
        return False
    print(f"OK   helper: {HELPER}")
    return True


def check_restore_archives() -> bool:
    ok = True
    ok &= verify_zip(DATA_ZIP, DATA_ARCHIVE_REQUIRED, "data restore archive")
    ok &= verify_zip(
        REPO_ARTIFACT_ZIP,
        ARTIFACT_ARCHIVE_REQUIRED,
        "artifact restore archive",
    )
    return ok


def check() -> bool:
    ok = True
    ok &= check_config()
    ok &= check_helper()
    ok &= check_restore_archives()
    ok &= verify_zip(CODE_ZIP, CODE_REQUIRED, "Kaggle code dataset")
    ok &= verify_zip(ARTIFACT_ZIP, ARTIFACT_REQUIRED, "Kaggle artifact dataset")
    if not ok:
        print("\nCheck failed. Fix the missing inputs or regenerate the archives.")
        return False
    print("\nCheck passed.")
    return True


def verify() -> bool:
    ok = True
    ok &= verify_zip(CODE_ZIP, CODE_REQUIRED, "Kaggle code dataset")
    ok &= verify_zip(ARTIFACT_ZIP, ARTIFACT_REQUIRED, "Kaggle artifact dataset")
    if not ok:
        print("\nVerification failed.")
        return False
    print("\nVerification passed.")
    return True


def safe_extract(path: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            target = (destination / info.filename).resolve()
            if target != destination and destination not in target.parents:
                raise RuntimeError(f"Unsafe path in {path}: {info.filename}")
        archive.extractall(destination)


def restore(force: bool) -> bool:
    if not DATA_ZIP.is_file() or not REPO_ARTIFACT_ZIP.is_file():
        print("FAIL restore: data.zip and attempt1/artifacts.zip must both exist.")
        return False
    if not members(DATA_ZIP) or not members(REPO_ARTIFACT_ZIP):
        print("FAIL restore: one or both restore archives are empty.")
        return False

    data_dir = ROOT / "data"
    artifact_dir = ROOT / "attempt1" / "artifacts"
    if data_dir.exists() and any(data_dir.iterdir()) and not force:
        print(f"SKIP data restore: {data_dir} already exists; use --force to overwrite.")
    else:
        print(f"Restoring {DATA_ZIP} -> {ROOT}")
        safe_extract(DATA_ZIP, ROOT)

    if artifact_dir.exists() and any(artifact_dir.iterdir()) and not force:
        print(
            f"SKIP artifact restore: {artifact_dir} already exists; "
            "use --force to overwrite."
        )
    else:
        print(f"Restoring {REPO_ARTIFACT_ZIP} -> {ROOT}")
        safe_extract(REPO_ARTIFACT_ZIP, ROOT)
    return True


def build_code(output_dir: Path | None) -> bool:
    if not HELPER.is_file():
        print(f"FAIL build: missing tracked helper {HELPER}")
        return False
    destination = CODE_ZIP if output_dir is None else output_dir / "code_dataset.zip"
    build_code_zip(destination)
    print(f"BUILT code dataset: {destination} ({destination.stat().st_size} bytes)")
    return True


def build_artifacts(output_dir: Path | None) -> bool:
    destination = (
        ARTIFACT_ZIP if output_dir is None else output_dir / "artifacts_dataset.zip"
    )
    build_artifact_zip(destination)
    print(
        f"BUILT artifact dataset: {destination} "
        f"({destination.stat().st_size} bytes)"
    )
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate all inputs")
    parser.add_argument("--restore", action="store_true", help="Unzip restore archives")
    parser.add_argument("--build", action="store_true", help="Rebuild both Kaggle zips")
    parser.add_argument("--build-code", action="store_true", help="Rebuild code zip")
    parser.add_argument(
        "--build-artifacts", action="store_true", help="Rebuild artifact zip"
    )
    parser.add_argument("--verify", action="store_true", help="Verify Kaggle zips")
    parser.add_argument("--force", action="store_true", help="Overwrite restored trees")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not any(
        (
            args.check,
            args.restore,
            args.build,
            args.build_code,
            args.build_artifacts,
            args.verify,
        )
    ):
        args.check = True
    ok = True
    if args.check:
        ok &= check()
    if args.restore:
        ok &= restore(args.force)
    if args.build or args.build_code:
        ok &= build_code(args.output_dir)
    if args.build or args.build_artifacts:
        ok &= build_artifacts(args.output_dir)
    if args.verify:
        ok &= verify()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
