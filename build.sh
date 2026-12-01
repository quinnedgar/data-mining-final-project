#!/usr/bin/env bash
# build.sh - Rebuild the CASMI 2026 solution end to end from a fresh clone.
#
# Prerequisite: the large data files are in place (see README.md, "Required data"):
#   data/raw/train.parquet
#   data/raw/test.parquet
#   data/raw/sample_submission.csv
#   data/competition_data/coconut_pubchem_candidates/coconut_candidates.parquet
#
# Usage:
#   ./build.sh                 # run every stage; stages whose outputs exist are skipped
#   ./build.sh --force         # rebuild every stage even if outputs exist
#   ./build.sh --only STAGE    # run a single stage (names below)
#   ./build.sh --figures       # also regenerate the EDA figures (output/figures)
#
# Stages, in order:
#   env       create venv/ (main) and venv-torch/ (training) from requirements*.txt
#   caches    data/processed/*.parquet           (output/scripts/run_all.sh --caches-only)
#   spectra   attempt1/artifacts/spectra/        (01_build_spectra.py)
#   catalogs  attempt1/artifacts/catalogs, indices (02_build_catalogs.py)
#   fps       attempt1/artifacts/fingerprints/   (03_build_fingerprints.py)
#   train     attempt1/artifacts/fp_mlp_full/model.npz (08_train_fp_mlp.py, torch)
#   test      unit tests
#   predict   output/submission.csv on the local test set (task10_submit.json)
#   package   attempt1/kaggle_submission/{code,artifacts}_dataset.zip
#
# Env overrides:
#   PYTHON_MAIN   interpreter used to create venv/        (default: python3)
#   PYTHON_TORCH  interpreter used to create venv-torch/  (default: python3.12, else python3)
#   TRAIN_DEVICE  cpu | cuda | mps for the MLP            (default: auto-detect)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

FORCE=0
ONLY=""
FIGURES=0
while [ $# -gt 0 ]; do
    case "$1" in
        --force) FORCE=1 ;;
        --only) ONLY="$2"; shift ;;
        --figures) FIGURES=1 ;;
        -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

PY="$ROOT/venv/bin/python"
PY_TORCH="$ROOT/venv-torch/bin/python"
CONFIG_BUILD="attempt1/configs/default.json"
CONFIG_TRAIN="attempt1/configs/task9.json"
CONFIG_SUBMIT="attempt1/configs/task10_submit.json"

log() { printf '\n\033[1m=== %s ===\033[0m\n' "$*"; }

# should_run STAGE MARKER_FILE...: true if the stage is selected and (forced or a marker is missing)
should_run() {
    local stage="$1"; shift
    if [ -n "$ONLY" ] && [ "$ONLY" != "$stage" ]; then return 1; fi
    if [ "$FORCE" -eq 1 ] || [ -n "$ONLY" ]; then return 0; fi
    local f
    for f in "$@"; do
        [ -e "$f" ] || return 0
    done
    echo "[$stage] outputs present, skipping (use --force or --only $stage to rebuild)"
    return 1
}

require_data() {
    local missing=0 f
    for f in \
        data/raw/train.parquet \
        data/raw/test.parquet \
        data/raw/sample_submission.csv \
        data/competition_data/coconut_pubchem_candidates/coconut_candidates.parquet; do
        if [ ! -f "$f" ]; then
            echo "MISSING: $f" >&2
            missing=1
        fi
    done
    if [ "$missing" -eq 1 ]; then
        echo "Download the competition data first (see README.md, 'Required data')." >&2
        exit 1
    fi
}

# ---------------------------------------------------------------- env
if should_run env venv/bin/python venv-torch/bin/python; then
    log "env: Python environments"
    if [ ! -x "$PY" ] || [ "$FORCE" -eq 1 ]; then
        "${PYTHON_MAIN:-python3}" -m venv venv
        "$PY" -m pip install --upgrade pip
        "$PY" -m pip install -r requirements.txt
    fi
    if [ ! -x "$PY_TORCH" ] || [ "$FORCE" -eq 1 ]; then
        torch_py="${PYTHON_TORCH:-$(command -v python3.12 || command -v python3)}"
        "$torch_py" -m venv venv-torch
        "$PY_TORCH" -m ensurepip --upgrade >/dev/null 2>&1 || true
        "$PY_TORCH" -m pip install -r requirements-torch.txt
    fi
fi

[ "$ONLY" = "env" ] && exit 0
[ -x "$PY" ] || { echo "venv/ missing; run ./build.sh --only env" >&2; exit 1; }
require_data

# ---------------------------------------------------------------- caches
if should_run caches \
    data/processed/spectrum_summaries.parquet \
    data/processed/structure_aggregates.parquet \
    data/processed/structure_props.parquet; then
    log "caches: data/processed"
    PYTHON="$PY" output/scripts/run_all.sh --caches-only
fi

if [ "$FIGURES" -eq 1 ]; then
    log "figures: output/figures"
    PYTHON="$PY" output/scripts/run_all.sh
fi

# ---------------------------------------------------------------- attempt1 artifacts
if should_run spectra attempt1/artifacts/spectra/meta.parquet; then
    log "spectra: 01_build_spectra.py"
    "$PY" attempt1/scripts/01_build_spectra.py
fi

if should_run catalogs attempt1/artifacts/catalogs/candidates.parquet attempt1/artifacts/indices/mass.npy; then
    log "catalogs: 02_build_catalogs.py (train + COCONUT; PubChem not included)"
    "$PY" attempt1/scripts/02_build_catalogs.py
fi

if should_run fps attempt1/artifacts/fingerprints/catalog_fp.npy; then
    log "fps: 03_build_fingerprints.py"
    "$PY" attempt1/scripts/03_build_fingerprints.py --config "$CONFIG_BUILD"
fi

# ---------------------------------------------------------------- fp-MLP training
if should_run train attempt1/artifacts/fp_mlp_full/model.npz; then
    log "train: 08_train_fp_mlp.py (final submission model, no hold-out exclusion)"
    [ -x "$PY_TORCH" ] || { echo "venv-torch/ missing; run ./build.sh --only env" >&2; exit 1; }
    device_args=()
    [ -n "${TRAIN_DEVICE:-}" ] && device_args=(--device "$TRAIN_DEVICE")
    "$PY_TORCH" attempt1/scripts/08_train_fp_mlp.py \
        --config "$CONFIG_TRAIN" \
        --no-exclude \
        --out-dir attempt1/artifacts/fp_mlp_full \
        ${device_args[@]+"${device_args[@]}"}
fi

# ---------------------------------------------------------------- tests
if [ -z "$ONLY" ] || [ "$ONLY" = "test" ]; then
    log "test: unit tests"
    "$PY" -m unittest discover -s attempt1/tests -p "test_*.py"
fi

# ---------------------------------------------------------------- local prediction
if should_run predict output/submission.csv; then
    log "predict: 05_predict.py on data/raw/test.parquet"
    "$PY" attempt1/scripts/05_predict.py \
        --config "$CONFIG_SUBMIT" \
        --test data/raw/test.parquet \
        --sample-submission data/raw/sample_submission.csv \
        --artifact-root attempt1/artifacts \
        --output output/submission.csv
fi

# ---------------------------------------------------------------- Kaggle package
if [ -z "$ONLY" ] || [ "$ONLY" = "package" ]; then
    log "package: Kaggle code + artifact datasets"
    "$PY" attempt1/scripts/package_submission.py --build
    "$PY" attempt1/scripts/package_submission.py --verify
fi

log "done"
echo "Local submission:   output/submission.csv"
echo "Kaggle datasets:    attempt1/kaggle_submission/code_dataset.zip"
echo "                    attempt1/kaggle_submission/artifacts_dataset.zip"
echo "Kaggle notebook:    attempt1/kaggle_submission/main.ipynb (see AGENT.md, 'Assemble the Kaggle submission')"
