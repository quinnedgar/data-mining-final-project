# AGENT.md — Repository Guide

## What this repository is

This repository contains the source, tests, configuration, and a ready-to-submit
Kaggle package for the Enveda CASMI 2026 molecule-identification task: predict a
2D chemical structure (SMILES) from LC-MS/MS spectra.

The implemented system is a bounded retrieval and re-ranking pipeline:

- **Tier 1** ranks training-library structures by binned spectral similarity.
- **Tier 2a** ranks external natural-product candidates (COCONUT) by fingerprint
  transfer from the nearest spectral analogues.
- **M5 fusion** combines tentative Tier 1/Tier 2 evidence with a prior-free
  mass-compatibility ranking. It confidence-gates each tier instead of trusting
  every tier hit.

Tier 2b (learned fingerprint prediction), PubChem expansion, and Tier 3
(generative proposals) are present only as optional or disabled paths and are
not part of the current submission.

## What is tracked

Tracked content is limited to source code, JSON configs, tests, the Kaggle
submission package, two restore archives, and one required helper:

| Path | Contents |
|---|---|
| `data.zip` | Competition data and prepared intermediates needed to rerun or rebuild locally |
| `attempt1/artifacts.zip` | Catalog, mass/reference indices, encoded spectra, and fingerprints |
| `output/scripts/schema.py` | Adduct/neutral-mass helper imported by the inference pipeline |

Raw competition data (`data/`), generated artifacts (`attempt1/artifacts/`), the
root `artifacts/` tree, local environments, and analysis outputs are intentionally
not tracked. A fresh checkout must restore `data/` and `attempt1/artifacts/` from
the zips before running the pipeline. The archives are large (about 6.1 GB and
1.6 GB) and are stored uncompressed internally so restoration is fast.

## Repository layout

```
data.zip                   Restore archive -> data/ (not committed)
attempt1/
  __init__.py
  configs/                 JSON inference and experiment configs
  scripts/                 Numbered CLI pipeline, diagnostics, package tooling
  src/casmi/               Core Python package
  tests/                   unittest suite
  artifacts.zip            Restore archive -> attempt1/artifacts/ (not committed)
  kaggle_submission/       Ready-to-submit Kaggle package
output/
  scripts/schema.py        Tracked adduct/neutral-mass helper
AGENT.md                   This guide
.gitignore
```

After restore, `data/` and `attempt1/artifacts/` appear alongside the tracked
files. Do not commit those extracted trees.

### `attempt1/src/casmi/`

| Module area | Responsibility |
|---|---|
| `config.py`, `contracts.py`, `identity.py` | Config loading, data contracts, SMILES/InChIKey14 identity |
| `corpus/` | Spectrum encoding, catalog construction, mass index |
| `candidates/` | Mass-gated candidate generation |
| `features/` | Spectrum encoding, Morgan fingerprints, learned feature hashing |
| `models/` | Optional learned fingerprint predictor |
| `tiers/` | Tier 1 spectral retrieval and Tier 2 external scoring |
| `ranking/` | Spectral scoring, fusion, deduplication, top-25 selection |
| `pipeline/` | Mass hypotheses, inference orchestration, submission writer |
| `eval/` | Grouped splits, metrics, evaluation harness, calibration |

### `attempt1/scripts/`

| Script | Purpose |
|---|---|
| `01_build_spectra.py` | Build the binned spectrum corpus and reference map |
| `02_build_catalogs.py` | Build the unified catalog and mass index |
| `03_build_fingerprints.py` | Build packed Morgan fingerprints for catalog rows |
| `04_validate.py` | Run grouped validation modes and write metrics |
| `05_predict.py` | Run inference and write `submission.csv` |
| `06_train_fp.py` | Train the optional learned fingerprint channel |
| `07_calibrate.py` | Search fusion weights and confidence gates |
| `diagnose_m5.py` | Diagnose M5 tier coverage and ranking behavior |
| `verify_adducts.py` | Verify adduct/neutral-mass offsets |
| `package_submission.py` | Check, restore, build, and verify submission archives |

### `attempt1/configs/`

- `m5.json` is the canonical submission configuration: hybrid fusion,
  prior-free mass channel, decisive Tier 1 gating, Tier 2a enabled.
- `default.json` is the older baseline configuration.
- `m5_mass_t1.json` and `m5_tier2.json` are experiment/calibration configs.

### `attempt1/tests/`

The unittest suite covers identity, metrics, spectral scoring, mass index,
catalog building, fingerprints, Tier 1/Tier 2 behavior, fusion, and the
submission writer.

### `attempt1/kaggle_submission/`

This is the complete submission package:

| File | Purpose |
|---|---|
| `main.ipynb` | Thin Kaggle notebook: discovers inputs, writes a runtime config, runs inference, validates output |
| `code_dataset.zip` | Kaggle code dataset: inference source, `m5.json`, prediction CLI, and the bundled adduct/mass helper |
| `artifacts_dataset.zip` | Kaggle artifact dataset: catalog, mass/reference indices, encoded spectra, fingerprints |
| `USER_GUIDE.txt` | Human-facing package instructions |
| `submission.csv` | Local dry-run example; do not upload as the leaderboard answer |
| `submission.stats.json` | Sidecar statistics for the local dry-run |

## Restore local data and artifacts

From the repository root:

```bash
unzip -q data.zip
unzip -q attempt1/artifacts.zip
```

Both archives extract into the repository root and recreate `data/` and
`attempt1/artifacts/`. Do not commit the extracted trees.

Preflight checks:

```bash
test -f data/raw/train.parquet
test -f data/raw/test.parquet
test -f data/raw/sample_submission.csv
test -f data/processed/spectrum_summaries.parquet
test -f data/competition_data/coconut_pubchem_candidates/coconut_candidates.parquet
test -f attempt1/artifacts/catalogs/candidates.parquet
test -f attempt1/artifacts/indices/mass.npy
test -f attempt1/artifacts/spectra/meta.parquet
test -f attempt1/artifacts/fingerprints/catalog_fp.npy
```

Or run:

```bash
python attempt1/scripts/package_submission.py --restore
python attempt1/scripts/package_submission.py --check
```

`--restore` skips non-empty target trees unless `--force` is passed. `--check`
verifies the restore archives, the tracked helper, the canonical config, and both
Kaggle dataset zips.

If an archive is empty or incomplete, stop and ask the human to regenerate it.
Do not treat a 100–200 byte zip as valid: those contain only directory entries.

To regenerate the restore archives from local trees:

```bash
rm -f data.zip attempt1/artifacts.zip
zip -r -0 -X data.zip data -x '*.DS_Store' '*__pycache__*' '*.pyc'
zip -r -0 -X attempt1/artifacts.zip attempt1/artifacts \
  -x '*.DS_Store' '*__pycache__*' '*.pyc'
```

`-0` stores files without compression: the archives are large but restore
quickly, and the payload is mostly already-compressed Parquet/NPY data.

## Environment

Use Python 3.13 or newer with the standard scientific stack:

```
numpy
pandas
pyarrow
scipy
scikit-learn
rdkit
joblib
tqdm
```

No GPU, Torch, network access, dynamic package installation, or remote API is
required for inference. Restoring the archives requires the standard `zip` and
`unzip` command-line tools.

## Validate the source

From the repository root:

```bash
python -m unittest discover -s attempt1/tests -p "test_*.py"
```

Expected: **87 tests pass**.

## Run inference locally

After restoring data and artifacts:

```bash
python attempt1/scripts/05_predict.py \
  --config attempt1/configs/m5.json \
  --test data/raw/test.parquet \
  --sample-submission data/raw/sample_submission.csv \
  --artifact-root attempt1/artifacts \
  --output /tmp/submission.csv
```

For a quick smoke test, add `--limit-molecules 2`. A partial run is not a valid
full submission.

To test the exact Kaggle package instead, extract both package zips:

```bash
rm -rf /tmp/casmi_pkg
mkdir -p /tmp/casmi_pkg/code /tmp/casmi_pkg/art
unzip -q attempt1/kaggle_submission/code_dataset.zip -d /tmp/casmi_pkg/code
unzip -q attempt1/kaggle_submission/artifacts_dataset.zip -d /tmp/casmi_pkg/art

python /tmp/casmi_pkg/code/attempt1/scripts/05_predict.py \
  --config /tmp/casmi_pkg/code/attempt1/configs/m5.json \
  --test data/raw/test.parquet \
  --sample-submission data/raw/sample_submission.csv \
  --artifact-root /tmp/casmi_pkg/art/artifacts \
  --output /tmp/submission.csv
```

Expected full local behavior on a machine of this class:

- About 9–10 minutes for all 400 molecules.
- 400 rows in `sample_submission.csv` order.
- 1–25 ranked SMILES per row; 388 rows reach 25 on the local test, 12 stop
  earlier only because the validated candidate pool is exhausted.
- No invalid SMILES and no duplicate InChIKey14 within a row.
- No row falls back to a placeholder.

The local test spectra are real but unlabeled and overlap training data. They are
a format check, not a hidden-test score estimate.

## Rebuild the submission package

### Code dataset

`code_dataset.zip` must contain this root layout:

```
attempt1/__init__.py
attempt1/src/...
attempt1/configs/m5.json
attempt1/scripts/05_predict.py
output/scripts/schema.py
```

`output/scripts/schema.py` is tracked and required: the inference pipeline imports
it for adduct/neutral-mass handling. Rebuild the code zip from scratch with:

```bash
python attempt1/scripts/package_submission.py --build-code
python attempt1/scripts/package_submission.py --verify
```

For a dry run outside the submission package:

```bash
python attempt1/scripts/package_submission.py \
  --build-code --output-dir /tmp/casmi_pkg
```

`--build-code` includes the required helper and refuses to run if it is missing.
Code-only changes do not require rebuilding the artifact dataset.

### Artifact dataset

`artifacts_dataset.zip` contains:

```
artifacts/catalogs/
artifacts/indices/
artifacts/spectra/
artifacts/fingerprints/
```

Rebuild the artifact zip only when the catalog, indices, spectra, or fingerprints
change:

```bash
python attempt1/scripts/package_submission.py --build-artifacts
python attempt1/scripts/package_submission.py --verify
```

The script stages the four directories under an `artifacts/` root without copying
them. Regenerate the underlying artifacts only if the catalog, spectra, or
fingerprints change:

```bash
python attempt1/scripts/01_build_spectra.py
python attempt1/scripts/02_build_catalogs.py
python attempt1/scripts/03_build_fingerprints.py
```

These scripts read and write the paths declared in the JSON configs. The raw
competition data and candidate databases required by these scripts are restored
from `data.zip`. After regenerating, refresh the restore archive:

```bash
rm -f attempt1/artifacts.zip
zip -r -0 -X attempt1/artifacts.zip attempt1/artifacts \
  -x '*.DS_Store' '*__pycache__*' '*.pyc'
```

M5 changes only fusion ranking, so the current artifact zip remains valid for
the current submission.

### Notebook

`main.ipynb` is intentionally thin. It:

1. discovers the competition, code, and artifact inputs under `/kaggle/input`;
2. asserts every required file exists;
3. loads `attempt1/configs/m5.json` and writes a runtime config with explicit
   Kaggle paths;
4. asserts `fusion.mode == "hybrid"` and forces
   `tier1=true`, `tier2_analog=true`, `tier2_learned=false`, `tier3=false`;
5. runs the bundled prediction CLI;
6. validates IDs, order, 1–25 entries, SMILES validity, and unique InChIKey14;
7. prints `READY` when the output is valid.

If paths or the config filename change, update the notebook assertions as well.

## Assemble the Kaggle submission

1. Upload or refresh `code_dataset.zip` as one Kaggle Dataset.
2. Upload or refresh `artifacts_dataset.zip` as a second Kaggle Dataset. It can
   be reused unchanged for the current M5 submission.
3. Create a notebook from the competition (so the competition data is mounted
   automatically), or add the competition data as an input.
4. Import `attempt1/kaggle_submission/main.ipynb`.
5. Attach the code dataset, artifact dataset, and competition dataset.
6. Set Internet **OFF**. Use a CPU accelerator; no GPU is needed.
7. Run all cells. Wait for the final cell to print `READY`.
8. Commit the notebook version and submit it to the competition.

Do not submit the local `submission.csv`; Kaggle re-runs the notebook on the
hidden test set.

## Skill: PACKAGE-SUBMISSION

Trigger: the human types `PACKAGE-SUBMISSION`, or asks to rebuild, refresh, or
validate the Kaggle submission package.

Preconditions:

- `data.zip` and `attempt1/artifacts.zip` exist and contain real files.
- `output/scripts/schema.py` exists.
- `attempt1/configs/m5.json` has `fusion.mode == "hybrid"`.

Procedure:

1. Run the package check.
2. Run the test suite.
3. Rebuild only what changed:
   - code only: `--build-code`
   - artifacts only: `--build-artifacts`
   - both: `--build`
4. Verify both Kaggle dataset zips.
5. Restore local inputs if needed, then run a full local inference.
6. Validate the output file and its statistics.
7. Report archive paths, sizes, SHA-256 values, test result, output stats, and the
   Kaggle handoff.
8. Stop and let the human submit. Never submit to Kaggle on the human's behalf.

```bash
python attempt1/scripts/package_submission.py --check
python -m unittest discover -s attempt1/tests -p "test_*.py"

# Choose the rebuild scope that matches the change.
python attempt1/scripts/package_submission.py --build-code
python attempt1/scripts/package_submission.py --build-artifacts
python attempt1/scripts/package_submission.py --build

python attempt1/scripts/package_submission.py --verify

python attempt1/scripts/05_predict.py \
  --config attempt1/configs/m5.json \
  --test data/raw/test.parquet \
  --sample-submission data/raw/sample_submission.csv \
  --artifact-root attempt1/artifacts \
  --output /tmp/submission.csv
```

Validation requirements:

- `code_dataset.zip` contains `attempt1/__init__.py`, the `attempt1/src` tree,
  `attempt1/configs/m5.json`, `attempt1/scripts/05_predict.py`, and
  `output/scripts/schema.py`.
- `artifacts_dataset.zip` contains `artifacts/catalogs`, `artifacts/indices`,
  `artifacts/spectra`, and `artifacts/fingerprints`.
- Full local output has 400 rows in sample-submission order, 1–25 valid unique
  SMILES per row, no placeholder fallback, and no duplicate InChIKey14 within a
  row.
- Expected tests: 87 pass.

Stop immediately if an archive is empty or incomplete, the helper is missing,
tests fail, `--check` or `--verify` fails, or the output is invalid. Do not
"repair" a package by deleting validation checks.

## Validation and hidden-test results

Local validation with 5-fold GroupKFold by InChIKey14, 50 molecules per fold:

| Metric | M2 baseline | M5 local | Mass-only baseline |
|---|---:|---:|---:|
| closed-world MRR@25 | 0.9539 | **1.0000** | 0.2079 |
| novel_db MRR@25 | 0.0326 | **0.2111** | 0.1576 |
| novel_db enveda-180 MRR@25 | 0.0003 | **0.1125** | 0.0694 |
| novel_db recall@25 | 0.256 | **0.536** | 0.464 |
| candidate-recall@500 | 1.000 | **1.000** | 1.000 |

Hidden-test submissions:

| Attempt | Date | Configuration | Hidden MRR@25 | Build time |
|---|---|---|---:|---:|
| 1 | 2026-11-16 | M2 rank fusion | 0.075 | 41m 44s |
| 2 | 2026-11-25 | M5 hybrid fusion | **0.108** | **62 min** |

Attempt 2 improved by **+0.033 absolute / +44% relative** over attempt 1. It
fell below the pre-submission 0.12–0.18 projection and below the local
`novel_db` score of 0.2111. The local mass-only score of 0.1576 was not
submitted, so it is not a direct hidden comparison. The local novel proxy is
therefore still optimistic for the hidden distribution.

Known limitations:

- Retrieval-only coverage: a structure absent from both training and COCONUT
  cannot be retrieved and will score zero.
- The learned Tier 2b channel was trained on only 5,000 structures and is not
  used.
- PubChem is not indexed, and Tier 3 is not implemented.
- Neutral mass is a filter, not a solution; dozens of mass competitors remain.
- Validation uses 50 molecules per fold, so fold variance is substantial.
- Kaggle builds took 41m44s for attempt 1 and 62 minutes for attempt 2, well
  below the 9-hour limit. Local dry-run inference is about 9–10 minutes.

## Agent rules

- Treat `attempt1/configs/m5.json` as the canonical submission configuration.
- Restore `data/` and `attempt1/artifacts/` from the committed zips before running
  the pipeline. Do not commit either extracted tree.
- Keep `output/scripts/schema.py` tracked; it is part of the code dataset.
- Use `attempt1/scripts/package_submission.py` for package checks, restores, and
  rebuilds. Do not build the Kaggle zips with ad hoc commands that omit the helper
  or the `artifacts/` root.
- If `data/` or `attempt1/artifacts/` changes, refresh the corresponding restore
  archive and re-run `--check`.
- Do not tune on the local test file.
- Keep fixed seeds and deterministic ordering.
- Do not change Tier 1/Tier 2 invariants without re-running validation: Tier 2
  scores external-only candidates and is suppressed by a decisive Tier 1 hit.
- Do not add additional Markdown documents.
- Do not submit to Kaggle on behalf of the human; build and validate the package
  and let the human perform the final submission.
