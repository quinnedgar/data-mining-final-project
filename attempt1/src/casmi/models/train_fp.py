"""
Training pipeline for fingerprint predictor (M3 Tier 2b).

Builds training table from corpus fingerprints and spectrum features,
trains per-fold Ridge models with GroupKFold, and saves artifacts.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import sparse

from ..config import Config, FPConfig
from ..tiers.tier1_train import Tier1Artifacts
from ..eval.splits import assign_folds
from ..features.learned import (
    SpectrumFeatureConfig,
    MoleculeFeatureConfig,
    encode_molecule,
    get_feature_dim,
)
from ..features.fingerprints import unpack_bits
from ..models.fp_predictor import FPPredictor, FPModelConfig, config_hash
from ..pipeline.infer import Artifacts, load_artifacts
from ..tiers.tier2_external import Tier2Artifacts


def _compute_key_set_hash(keys: list[str]) -> str:
    """Deterministic hash of a set of keys."""
    sorted_keys = sorted(str(k) for k in keys)
    return hashlib.sha256("|".join(sorted_keys).encode()).hexdigest()


def _library_versions() -> dict:
    """Get library versions for manifest."""
    import sys
    import sklearn
    import scipy
    import numpy as np_pkg
    import pandas as pd_pkg
    import rdkit

    return {
        "python": sys.version.split()[0],
        "numpy": np_pkg.__version__,
        "pandas": pd_pkg.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "rdkit": rdkit.__version__,
    }


def build_training_table(
    artifacts: Artifacts,
    fp_config: FPConfig,
    spec_config: SpectrumFeatureConfig,
    mol_config: MoleculeFeatureConfig,
    max_structures: Optional[int] = None,
) -> tuple[sparse.csr_array, np.ndarray, list[str], dict]:
    """
    Build training table (X, Y, keys, metadata).

    X: sparse feature matrix (n_structures, feature_dim)
    Y: binary fingerprint matrix (n_structures, 2048)
    keys: list of InChIKey14 strings
    metadata: dict with library info, etc.
    """
    catalog = artifacts.catalog
    tier2 = artifacts.tier2
    tier1 = artifacts.tier1

    # Candidate IDs that are in_train and have valid fingerprints
    train_mask = catalog["in_train"].to_numpy(dtype=bool)
    fp_mask = tier2.mask
    valid = train_mask & fp_mask

    # Also filter by min set bits in fingerprint
    candidate_ids = catalog.index.to_numpy(dtype=np.int64)[valid]
    inchikeys = catalog.loc[valid, "inchikey14"].to_numpy(dtype=object)

    # Get reference spectrum indices for each structure
    ref_idx = tier1.ref_index
    struct_keys = list(ref_idx.keys)

    # Intersect with valid candidates
    key_to_cid = {str(k): int(cid) for k, cid in zip(inchikeys, candidate_ids)}

    # Build library labels from catalog flags
    def get_library(row):
        if row["in_train"]:
            return "train"
        elif row["in_coconut"]:
            return "coconut"
        elif row["in_pubchem"]:
            return "pubchem"
        return "unknown"

    library_map = {int(cid): get_library(catalog.loc[cid]) for cid in candidate_ids}

    # Build lists
    X_rows = []
    Y_rows = []
    used_keys = []
    lib_counts = {}

    for key in struct_keys:
        if key not in key_to_cid:
            continue

        cid = key_to_cid[key]
        qidx, _ = ref_idx.get(key)
        if len(qidx) == 0:
            continue

        # Check fingerprint has enough bits
        fp_packed = tier2.packed[cid:cid+1]
        fp_unpacked = unpack_bits(fp_packed)[0]
        if fp_unpacked.sum() < fp_config.min_set_bits:
            continue

        # Build query from corpus spectra
        query = build_query_from_corpus(key, qidx, tier1)

        # Encode molecule features
        vec = encode_molecule(query, spec_config, mol_config, fp_config)
        X_rows.append(vec)

        # Target fingerprint
        Y_rows.append(fp_unpacked.astype(np.uint8))

        used_keys.append(key)
        lib = library_map.get(cid, "unknown")
        lib_counts[lib] = lib_counts.get(lib, 0) + 1

        if max_structures and len(used_keys) >= max_structures:
            break

    if not X_rows:
        raise ValueError("No valid training structures found")

    X = sparse.vstack(X_rows, format="csr")
    Y = np.vstack(Y_rows)

    metadata = {
        "n_structures": len(used_keys),
        "feature_dim": X.shape[1],
        "library_counts": lib_counts,
    }

    return X, Y, used_keys, metadata


def build_query_from_corpus(molecule_id: str, spectrum_indices: list[int],
                            tier1: Tier1Artifacts):
    """Build MoleculeQuery from corpus spectra (copied from pipeline/infer.py)."""
    from ..contracts import MoleculeQuery, EncodedSpectrum

    spectra = []
    adducts = []
    modes = []
    ces = []

    for idx in spectrum_indices:
        pb, pi, lb, li = tier1.get_ref_arrays(int(idx))
        ce = tier1.collision_energy[int(idx)]
        ce = float(ce) if np.isfinite(ce) else None
        adduct = str(tier1.adduct[int(idx)])
        mode = str(tier1.ionization_mode[int(idx)])
        spectra.append(
            EncodedSpectrum(
                spectrum_id=f"corpus_{int(idx)}",
                peak_bins=pb.astype(np.uint32, copy=False),
                peak_intens=pi.astype(np.float32, copy=False),
                loss_bins=lb.astype(np.uint32, copy=False),
                loss_intens=li.astype(np.float32, copy=False),
                precursor_mz=float(tier1.precursor_mz[int(idx)]),
                adduct=adduct,
                ion_mode=mode,
                collision_energy=ce,
            )
        )
        adducts.append(adduct)
        modes.append(mode)
        ces.append(ce)

    return MoleculeQuery(
        molecule_id=str(molecule_id),
        spectra=tuple(spectra),
        adducts=tuple(adducts),
        ion_modes=tuple(modes),
        collision_energies=tuple(ces),
        num_spectra=len(spectra),
    )


def train_fold_models(
    X: sparse.csr_array,
    Y: np.ndarray,
    keys: list[str],
    fp_config: FPConfig,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[list[FPPredictor], np.ndarray]:
    """
    Train per-fold models using GroupKFold.

    Returns:
        List of fitted FPPredictor (one per fold)
        OOF predictions matrix (n_samples, 2048) - probabilities for held-out
    """
    folds = assign_folds(keys, n_splits=n_splits, seed=seed)
    fold_indices = {}
    for i, key in enumerate(keys):
        f = folds[key]
        fold_indices.setdefault(f, []).append(i)

    n_samples = X.shape[0]
    oof_preds = np.zeros((n_samples, 2048), dtype=np.float32)
    fold_models = []

    for fold in range(n_splits):
        val_idx = fold_indices.get(fold, [])
        train_idx = [i for f in range(n_splits) if f != fold for i in fold_indices.get(f, [])]

        if not train_idx or not val_idx:
            continue

        X_train = X[train_idx]
        Y_train = Y[train_idx]
        X_val = X[val_idx]

        # Train model
        model_config = FPModelConfig(
            alpha=fp_config.alpha,
            train_bits=fp_config.train_bits,
            min_bit_freq=fp_config.min_bit_freq,
            max_bit_freq=fp_config.max_bit_freq,
            min_precision=fp_config.min_precision,
        )

        predictor = FPPredictor(model_config)
        predictor.fit(X_train, Y_train)

        # Predict on validation
        val_preds = predictor.predict(X_val)
        oof_preds[val_idx] = val_preds

        fold_models.append(predictor)

    return fold_models, oof_preds


def train_final_model(
    X: sparse.csr_array,
    Y: np.ndarray,
    fp_config: FPConfig,
) -> FPPredictor:
    """Train final model on all data."""
    model_config = FPModelConfig(
        alpha=fp_config.alpha,
        train_bits=fp_config.train_bits,
        min_bit_freq=fp_config.min_bit_freq,
        max_bit_freq=fp_config.max_bit_freq,
        min_precision=fp_config.min_precision,
    )

    predictor = FPPredictor(model_config)
    predictor.fit(X, Y)
    return predictor


def train_enveda_holdout_model(
    X: sparse.csr_array,
    Y: np.ndarray,
    keys: list[str],
    fp_config: FPConfig,
    enveda_keys: set[str],
) -> FPPredictor:
    """Train model excluding enveda-np-examples keys."""
    mask = np.array([k not in enveda_keys for k in keys])
    X_train = X[mask]
    Y_train = Y[mask]

    model_config = FPModelConfig(
        alpha=fp_config.alpha,
        train_bits=fp_config.train_bits,
        min_bit_freq=fp_config.min_bit_freq,
        max_bit_freq=fp_config.max_bit_freq,
        min_precision=fp_config.min_precision,
    )

    predictor = FPPredictor(model_config)
    predictor.fit(X_train, Y_train)
    return predictor


def run_training(
    config: Config,
    artifact_root: str,
    max_structures: Optional[int] = None,
    output_dir: Optional[str] = None,
) -> dict:
    """
    Run complete training pipeline.

    Returns manifest dict with paths and metadata.
    """
    # Load artifacts
    artifacts = load_artifacts(config)

    # Feature configs
    spec_config = SpectrumFeatureConfig(hash_dim=config.fp.hash_dim)
    mol_config = MoleculeFeatureConfig(max_spectra=config.fp.max_spectra_per_structure)

    # Build training table
    X, Y, keys, meta = build_training_table(
        artifacts, config.fp, spec_config, mol_config, max_structures
    )

    print(f"Training table: {X.shape[0]} structures, {X.shape[1]} features, {Y.shape[1]} bits")
    print(f"Library distribution: {meta['library_counts']}")

    # Train per-fold models
    fold_models, oof_preds = train_fold_models(
        X, Y, keys, config.fp, n_splits=5, seed=config.runtime.seed
    )

    # Train final model
    final_model = train_final_model(X, Y, config.fp)

    # Train Enveda holdout model
    from ..eval.splits import enveda_np_keys
    enveda_keys = enveda_np_keys(config)
    enveda_model = train_enveda_holdout_model(X, Y, keys, config.fp, enveda_keys)

    # Output directory
    if output_dir is None:
        output_dir = os.path.join(artifact_root, "models")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Save per-fold models
    fold_paths = []
    for i, model in enumerate(fold_models):
        path = os.path.join(output_dir, f"fp_model_fold{i}.joblib")
        model.save(path, metadata={
            "fold": i,
            "n_train_samples": len([k for k in keys if assign_folds([k], seed=config.runtime.seed)[k] != i]),
            "key_set_hash": _compute_key_set_hash([k for k in keys if assign_folds([k], seed=config.runtime.seed)[k] != i]),
            "config_hash": config_hash(config),
            "library_versions": _library_versions(),
        })
        fold_paths.append(path)

    # Save final model
    final_path = os.path.join(output_dir, "fp_model.joblib")
    final_model.save(final_path, metadata={
        "n_train_samples": len(keys),
        "key_set_hash": _compute_key_set_hash(keys),
        "config_hash": config_hash(config),
        "library_versions": _library_versions(),
    })

    # Save Enveda holdout model
    enveda_path = os.path.join(output_dir, "fp_model_enveda_holdout.joblib")
    enveda_keys_list = [k for k in keys if k not in enveda_keys]
    enveda_model.save(enveda_path, metadata={
        "n_train_samples": len(enveda_keys_list),
        "key_set_hash": _compute_key_set_hash(enveda_keys_list),
        "config_hash": config_hash(config),
        "library_versions": _library_versions(),
    })

    # Save OOF predictions
    oof_path = os.path.join(output_dir, "oof_fp.npz")
    np.savez_compressed(oof_path, predictions=oof_preds, keys=np.array(keys))

    # Save training manifest
    manifest = {
        "n_structures": len(keys),
        "feature_dim": X.shape[1],
        "n_bits": Y.shape[1],
        "train_bits": config.fp.train_bits,
        "library_counts": meta["library_counts"],
        "key_set_hash": _compute_key_set_hash(keys),
        "config_hash": config_hash(config),
        "library_versions": _library_versions(),
        "fold_model_paths": fold_paths,
        "final_model_path": final_path,
        "enveda_model_path": enveda_path,
        "oof_path": oof_path,
        "fp_config": asdict(config.fp),
    }

    manifest_path = os.path.join(output_dir, "fp_training_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    print(f"Saved models to {output_dir}")
    print(f"Manifest: {manifest_path}")

    return manifest


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Train fingerprint predictor (M3 Tier 2b)")
    parser.add_argument("--config", default="attempt1/configs/default.json")
    parser.add_argument("--max-structures", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--artifact-root", default=None)
    args = parser.parse_args()

    config = Config.load(args.config)
    if args.artifact_root:
        config.paths.artifact_root = args.artifact_root

    run_training(config, config.paths.artifact_root, args.max_structures, args.output_dir)


if __name__ == "__main__":
    main()