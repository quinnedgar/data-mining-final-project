#!/usr/bin/env python3
"""
Build per-structure aggregates from spectrum_summaries.parquet.
Output: data/processed/structure_aggregates.parquet
"""
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # repo root (final-proj/)
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
from pathlib import Path

def main():
    print("=" * 60)
    print("PHASE 2.3: Build structure aggregates cache")
    print("=" * 60)
    
    pf = pq.ParquetFile(str(PROJECT_ROOT / 'data/processed/spectrum_summaries.parquet'))
    total_rows = pf.metadata.num_rows
    print(f"Total spectrum rows: {total_rows:,}")
    
    df = pf.read().to_pandas()
    print(f"Loaded {len(df):,} spectra")
    
    # Compute neutral_mass_reliable (vectorized: agreement with structure median <= 10 ppm)
    print("Computing neutral mass reliability...")
    med = df.groupby('inchikey14')['neutral_mass'].transform('median')
    valid = np.isfinite(df['neutral_mass']) & np.isfinite(med) & (med > 0)
    ppm_diff = np.where(valid, (df['neutral_mass'] - med).abs() / med * 1e6, np.inf)
    reliable_mask = valid & (ppm_diff <= 10)
    
    df['neutral_mass_reliable'] = reliable_mask
    print(f"Reliable spectra: {reliable_mask.sum():,} / {len(df):,}")
    
    # Aggregate per structure
    print("Aggregating per structure...")
    
    # Custom aggregations
    struct_agg = df.groupby('inchikey14').agg(
        smiles=('smiles', 'first'),
        libraries=('ingest_lib', lambda x: list(x.unique())),
        ionization_modes=('ionization_mode', lambda x: list(x.unique())),
        adducts=('adduct', lambda x: list(x.unique())),
        median_neutral_mass=('neutral_mass', 'median'),
        neutral_mass_std=('neutral_mass', 'std'),
        ce_values=('collision_energy', lambda x: list(x.dropna().unique())),
        median_num_peaks=('num_peaks', 'median'),
        median_precursor_mz=('precursor_mz', 'median'),
        n_spectra=('spectrum_idx', 'count'),
    ).reset_index()
    
    # Neutral mass std ppm
    struct_agg['neutral_mass_std_ppm'] = np.where(
        struct_agg['median_neutral_mass'] > 0,
        struct_agg['neutral_mass_std'] / struct_agg['median_neutral_mass'] * 1e6,
        np.nan
    )
    
    # Reliable spectra count
    reliable_counts = df[df['neutral_mass_reliable']].groupby('inchikey14').size()
    struct_agg['n_reliable_spectra'] = struct_agg['inchikey14'].map(reliable_counts).fillna(0).astype(int)
    
    # Reorder
    cols_order = [
        'inchikey14', 'smiles', 'n_spectra', 'n_reliable_spectra',
        'libraries', 'adducts', 'ionization_modes',
        'median_neutral_mass', 'neutral_mass_std_ppm',
        'median_precursor_mz', 'median_num_peaks',
        'ce_values'
    ]
    struct_agg = struct_agg[cols_order]
    
    print(f"Unique structures: {len(struct_agg):,}")
    
    # Save
    proc_dir = Path(str(PROJECT_ROOT / 'data/processed'))
    output_path = proc_dir / 'structure_aggregates.parquet'
    
    table = pa.Table.from_pandas(struct_agg)
    pq.write_table(table, output_path, compression='zstd')
    
    print(f"Saved to {output_path}")
    print(f"Columns: {struct_agg.columns.tolist()}")
    
    # Quick stats
    print(f"\nMedian spectra per structure: {struct_agg['n_spectra'].median()}")
    print(f"Max spectra per structure: {struct_agg['n_spectra'].max()}")
    print(f"Structures with >1 adduct: {(struct_agg['adducts'].apply(len) > 1).sum():,}")
    print(f"Structures with >1 library: {(struct_agg['libraries'].apply(len) > 1).sum():,}")


if __name__ == '__main__':
    main()
