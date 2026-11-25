"""
Build binned spectrum corpus from raw train.parquet.
Streaming, sharded, memory-efficient.
"""
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rdkit
from tqdm import tqdm

from ..config import Config
from ..io import write_parquet, write_manifest
from ..features.spectrum import SpectrumEncoder


def _config_hash(config: Config) -> str:
    """Stable content hash of the config (unlike Python's salted ``hash``)."""
    payload = json.dumps(config.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_collision_energy(value) -> Optional[float]:
    """Parse ``collision_energy_orig`` (e.g. '40', '20,40,60') to one float."""
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        value = value[0] if len(value) else None
        if value is None:
            return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    token = str(value).strip().split(",")[0].strip()
    if not token:
        return None
    try:
        return float(token)
    except ValueError:
        return None


def _input_provenance(config: Config) -> dict:
    """Capture input identity for the run manifest."""
    raw = Path(config.paths.raw_train)
    info = {
        "raw_train_path": str(raw),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "rdkit_version": rdkit.__version__,
        "builder_command": " ".join(sys.argv),
    }
    if raw.exists():
        stat = raw.stat()
        info["raw_train_bytes"] = int(stat.st_size)
        info["raw_train_mtime"] = float(stat.st_mtime)
    return info


def artifact_checksums(spectra_dir: str) -> dict:
    """SHA-256 checksums of corpus artifacts (used to verify deterministic re-runs)."""
    spectra_dir = Path(spectra_dir)
    names = [
        "peaks_bin.npy", "peaks_inten.npy", "peaks_offsets.npy",
        "loss_bin.npy", "loss_inten.npy", "loss_offsets.npy", "meta.parquet",
    ]
    out = {}
    for name in names:
        path = spectra_dir / name
        if not path.exists():
            continue
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        out[name] = h.hexdigest()
    return out


def build_spectrum_corpus(
    config: Config,
    sample_fraction: float = 1.0,
    shard_size: int = 200000,
    output_dir: Optional[str] = None,
) -> dict:
    """Build binned spectrum corpus from train.parquet.
    
    Returns manifest with statistics.
    """
    feature_config = config.features
    encoder = SpectrumEncoder(feature_config)
    
    if output_dir is None:
        output_dir = Path(config.paths.artifact_root) / "spectra"
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Output paths
    peaks_bin_path = output_dir / "peaks_bin.npy"
    peaks_inten_path = output_dir / "peaks_inten.npy"
    peaks_offsets_path = output_dir / "peaks_offsets.npy"
    loss_bin_path = output_dir / "loss_bin.npy"
    loss_inten_path = output_dir / "loss_inten.npy"
    loss_offsets_path = output_dir / "loss_offsets.npy"
    meta_path = output_dir / "meta.parquet"
    
    # Columns needed from train.parquet
    columns = [
        "inchikey14", "normalized_smiles", "ingest_lib", "ionization_mode",
        "adduct", "adduct_orig", "precursor_mz", "precursor_error_ppm",
        "num_peaks", "base_peak_intensity", "collision_energy_orig",
        "ms2_mzs", "ms2_normalized_intensities", "molecular_formula",
        "instrument_type",
    ]
    
    # Accumulators
    all_peak_bins = []
    all_peak_intens = []
    all_peak_offsets = [0]
    all_loss_bins = []
    all_loss_intens = []
    all_loss_offsets = [0]
    meta_rows = []
    
    total_spectra = 0
    total_peaks = 0
    total_losses = 0
    
    # For sampling
    import random
    random.seed(config.runtime.seed)
    np.random.seed(config.runtime.seed)
    
    pf = pq.ParquetFile(config.paths.raw_train)
    num_row_groups = pf.num_row_groups
    row_group_start = 0
    
    for rg_idx in range(num_row_groups):
        batch = pf.read_row_group(rg_idx, columns=columns).to_pandas()
        rg_len = len(batch)
        
        if sample_fraction < 1.0:
            batch = batch.sample(frac=sample_fraction, random_state=config.runtime.seed)
        
        for local_idx, row in tqdm(batch.iterrows(), total=len(batch), desc=f"Row group {rg_idx+1}/{num_row_groups}"):
            # Global raw-row index, aligned with spectrum_summaries.parquet.
            source_idx = row_group_start + int(local_idx)
            ce = _parse_collision_energy(row["collision_energy_orig"])

            # Encode spectrum
            enc = encoder.encode_spectrum(
                mz=np.array(row["ms2_mzs"]),
                intensity=np.array(row["ms2_normalized_intensities"]),
                precursor_mz=row["precursor_mz"],
                adduct=row["adduct"],
                ion_mode=row["ionization_mode"],
                collision_energy=ce,
                spectrum_id=f"{rg_idx}_{total_spectra}",
            )
            
            # Accumulate peak bins
            all_peak_bins.append(enc.peak_bins)
            all_peak_intens.append(enc.peak_intens)
            all_peak_offsets.append(all_peak_offsets[-1] + len(enc.peak_bins))
            
            # Accumulate loss bins
            all_loss_bins.append(enc.loss_bins)
            all_loss_intens.append(enc.loss_intens)
            all_loss_offsets.append(all_loss_offsets[-1] + len(enc.loss_bins))
            
            # Meta row
            meta_rows.append({
                "spectrum_idx": total_spectra,
                "source_idx": source_idx,
                "inchikey14": row["inchikey14"],
                "normalized_smiles": row["normalized_smiles"],
                "ingest_lib": row["ingest_lib"],
                "ionization_mode": row["ionization_mode"],
                "adduct": row["adduct"],
                "adduct_orig": row["adduct_orig"],
                "precursor_mz": row["precursor_mz"],
                "precursor_error_ppm": row["precursor_error_ppm"],
                "num_peaks": row["num_peaks"],
                "base_peak_intensity": row["base_peak_intensity"],
                "collision_energy_orig": row["collision_energy_orig"],
                "collision_energy": ce,
                "molecular_formula": row["molecular_formula"],
                "instrument_type": row["instrument_type"],
            })
            
            total_spectra += 1
            total_peaks += len(enc.peak_bins)
            total_losses += len(enc.loss_bins)
        
        row_group_start += rg_len
    
    # Concatenate and save
    print(f"Concatenating {total_spectra} spectra...")
    peaks_bin = np.concatenate(all_peak_bins) if all_peak_bins else np.array([], dtype=np.uint32)
    peaks_inten = np.concatenate(all_peak_intens) if all_peak_intens else np.array([], dtype=np.float16)
    peaks_offsets = np.array(all_peak_offsets, dtype=np.uint64)
    loss_bin = np.concatenate(all_loss_bins) if all_loss_bins else np.array([], dtype=np.uint32)
    loss_inten = np.concatenate(all_loss_intens) if all_loss_intens else np.array([], dtype=np.float16)
    loss_offsets = np.array(all_loss_offsets, dtype=np.uint64)
    
    np.save(peaks_bin_path, peaks_bin)
    np.save(peaks_inten_path, peaks_inten)
    np.save(peaks_offsets_path, peaks_offsets)
    np.save(loss_bin_path, loss_bin)
    np.save(loss_inten_path, loss_inten)
    np.save(loss_offsets_path, loss_offsets)
    
    meta_df = pd.DataFrame(meta_rows)
    write_parquet(meta_df, str(meta_path))
    
    # Verify against spectrum_summaries
    summaries = pq.read_table(config.paths.spectrum_summaries, columns=["inchikey14"]).to_pandas()
    if sample_fraction == 1.0:
        assert len(meta_df) == len(summaries), f"Row count mismatch: {len(meta_df)} vs {len(summaries)}"
        # Check inchikey14 alignment (should be same order)
        assert (meta_df["inchikey14"].values == summaries["inchikey14"].values).all(), "InChIKey14 order mismatch"
        # Check source-index alignment with the summaries row order
        assert np.array_equal(
            meta_df["source_idx"].to_numpy(), np.arange(len(summaries))
        ), "source_idx does not align with spectrum_summaries row order"
    
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": config.runtime.seed,
        "config_hash": _config_hash(config),
        "total_spectra": total_spectra,
        "total_peaks": int(total_peaks),
        "total_losses": int(total_losses),
        "peak_bin_width_da": feature_config.bin_width_da,
        "loss_bin_width_da": feature_config.loss_bin_width_da,
        "max_peaks": feature_config.max_peaks,
        "min_relative_intensity": feature_config.min_relative_intensity,
        "sqrt_intensity": feature_config.sqrt_intensity,
        "peaks_bin_path": str(peaks_bin_path),
        "peaks_inten_path": str(peaks_inten_path),
        "peaks_offsets_path": str(peaks_offsets_path),
        "loss_bin_path": str(loss_bin_path),
        "loss_inten_path": str(loss_inten_path),
        "loss_offsets_path": str(loss_offsets_path),
        "meta_path": str(meta_path),
        "sample_fraction": sample_fraction,
        "shard_size": shard_size,
    }
    manifest.update(_input_provenance(config))
    
    write_manifest(manifest, str(output_dir.parent / "manifests" / "build_spectra_manifest.json"))
    return manifest


def build_reference_map(
    config: Config,
    spectra_dir: Optional[str] = None,
    output_path: Optional[str] = None,
) -> dict:
    """Build train_spectra_by_struct.npz reference map for Tier 1.
    
    Maps inchikey14 -> (offsets, spectrum_indices) for fast lookup.
    """
    if spectra_dir is None:
        spectra_dir = Path(config.paths.artifact_root) / "spectra"
    else:
        spectra_dir = Path(spectra_dir)
    
    if output_path is None:
        output_path = Path(config.paths.artifact_root) / "indices" / "train_spectra_by_struct.npz"
    else:
        output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Load meta (row order == corpus/spectrum position)
    meta = pd.read_parquet(spectra_dir / "meta.parquet")
    
    # Load spectrum_summaries for neutral_mass_reliable
    summaries = pd.read_parquet(config.paths.spectrum_summaries, columns=["neutral_mass_reliable"])
    reliable_all = summaries["neutral_mass_reliable"].to_numpy()
    
    # Map meta rows -> summaries rows using source_idx (legacy artifacts fall back
    # to positional alignment only when the counts match; otherwise assume reliable).
    if "source_idx" in meta.columns:
        src = meta["source_idx"].to_numpy(dtype=np.int64)
        assert src.min() >= 0 and src.max() < len(reliable_all), "source_idx out of range"
        reliable = reliable_all[src]
    elif len(meta) == len(reliable_all):
        reliable = reliable_all
    else:
        reliable = np.ones(len(meta), dtype=bool)
    meta = meta.assign(_reliable=reliable)
    
    # Group by inchikey14
    groups = meta.groupby("inchikey14", sort=False)
    
    keys = []
    offsets = []
    spectrum_indices = []
    reliable_flags = []
    
    for inchikey14, group in groups:
        keys.append(inchikey14)
        offsets.append(len(spectrum_indices))
        spectrum_indices.extend(group.index.tolist())
        reliable_flags.extend(group["_reliable"].astype(bool).tolist())
    
    offsets.append(len(spectrum_indices))
    
    np.savez_compressed(
        output_path,
        keys=np.array(keys, dtype=object),
        offsets=np.array(offsets, dtype=np.uint64),
        spectrum_idx=np.array(spectrum_indices, dtype=np.uint32),
        reliable=np.array(reliable_flags, dtype=bool),
    )
    
    manifest = {
        "num_structures": len(keys),
        "total_spectra": len(spectrum_indices),
        "num_reliable_spectra": int(np.count_nonzero(reliable_flags)),
        "output_path": str(output_path),
    }
    return manifest


def load_spectrum(
    spectrum_idx: int,
    spectra_dir: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a single spectrum from memmaps by index."""
    peaks_bin = np.load(Path(spectra_dir) / "peaks_bin.npy", mmap_mode="r")
    peaks_inten = np.load(Path(spectra_dir) / "peaks_inten.npy", mmap_mode="r")
    peaks_offsets = np.load(Path(spectra_dir) / "peaks_offsets.npy", mmap_mode="r")
    loss_bin = np.load(Path(spectra_dir) / "loss_bin.npy", mmap_mode="r")
    loss_inten = np.load(Path(spectra_dir) / "loss_inten.npy", mmap_mode="r")
    loss_offsets = np.load(Path(spectra_dir) / "loss_offsets.npy", mmap_mode="r")
    
    p_start, p_end = peaks_offsets[spectrum_idx], peaks_offsets[spectrum_idx + 1]
    l_start, l_end = loss_offsets[spectrum_idx], loss_offsets[spectrum_idx + 1]
    
    return (
        peaks_bin[p_start:p_end],
        peaks_inten[p_start:p_end],
        loss_bin[l_start:l_end],
        loss_inten[l_start:l_end],
    )


def self_match_test(spectra_dir: str, num_tests: int = 100, seed: int = 42) -> float:
    """Run self-match cosine test on random spectra."""
    import random
    random.seed(seed)
    
    meta = pd.read_parquet(Path(spectra_dir) / "meta.parquet")
    total = len(meta)
    indices = random.sample(range(total), min(num_tests, total))
    
    from ..features.spectrum import cosine_similarity
    
    cosines = []
    for idx in indices:
        pb, pi, lb, li = load_spectrum(idx, spectra_dir)
        cos = cosine_similarity(pb, pi, pb, pi, tolerance=0)
        cosines.append(cos)
    
    return float(np.mean(cosines))