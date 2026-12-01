#!/usr/bin/env python3
"""
Build per-spectrum summaries cache from raw train.parquet.
Output: data/processed/spectrum_summaries.parquet (~500MB, float32, dict-encoded, zstd)
"""
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # repo root (final-proj/)
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from schema import compute_neutral_mass, SPECTRUM_SUMMARY_COLUMNS, RANDOM_SEED

np.random.seed(RANDOM_SEED)

def parse_collision_energy(ce_orig):
    if pd.isna(ce_orig) or ce_orig is None:
        return np.nan
    try:
        parts = str(ce_orig).split(',')
        return float(parts[0])
    except:
        return np.nan

def compute_top5_frac(mzs, intensities):
    if mzs is None or intensities is None:
        return np.nan
    mzs_arr = np.asarray(mzs)
    int_arr = np.asarray(intensities)
    if mzs_arr.size == 0 or int_arr.size == 0 or mzs_arr.size != int_arr.size:
        return np.nan
    if int_arr.size <= 5:
        return 1.0
    top5 = np.sort(int_arr)[-5:].sum()
    total = int_arr.sum()
    return top5 / total if total > 0 else np.nan

def check_precursor_peak(mzs, intensities, precursor_mz, tol=0.5):
    if mzs is None or intensities is None:
        return False
    mzs_arr = np.asarray(mzs)
    if mzs_arr.size == 0:
        return False
    return np.any(np.abs(mzs_arr - precursor_mz) <= tol)

def finalize_reliability(output_path, ppm_tol=10.0):
    """Second pass over the small cache: a spectrum is reliable when its neutral
    mass agrees within ppm_tol of the median neutral mass of its structure."""
    print("Refining neutral_mass_reliable from per-structure consensus...")
    cat = ['inchikey14', 'smiles', 'ingest_lib', 'ionization_mode', 'adduct',
           'instrument_type', 'molecular_formula']
    tbl = pq.read_table(output_path, read_dictionary=cat)
    key = tbl.column('inchikey14').to_pandas()
    nm = tbl.column('neutral_mass').to_pandas()
    med = nm.groupby(key).transform('median')
    reliable = (np.isfinite(nm) & np.isfinite(med) & (med > 0) &
                ((nm - med).abs() / med * 1e6 <= ppm_tol)).to_numpy(dtype=bool)
    idx = tbl.schema.get_field_index('neutral_mass_reliable')
    tbl = tbl.set_column(idx, 'neutral_mass_reliable', pa.array(reliable))
    pq.write_table(tbl, output_path, compression='zstd')
    print(f"  reliable spectra: {int(reliable.sum()):,} / {len(reliable):,}")

def main():
    print("=" * 60)
    print("PHASE 2.2: Build spectrum summaries cache")
    print("=" * 60)
    
    pf = pq.ParquetFile(str(PROJECT_ROOT / 'data/raw/train.parquet'))
    total_rows = pf.metadata.num_rows
    print(f"Total rows: {total_rows:,}")
    
    proc_dir = Path(str(PROJECT_ROOT / 'data/processed'))
    proc_dir.mkdir(parents=True, exist_ok=True)
    output_path = proc_dir / 'spectrum_summaries.parquet'
    
    batch_size = 100000
    writer = None
    processed = 0
    
    for batch in pf.iter_batches(columns=SPECTRUM_SUMMARY_COLUMNS, batch_size=batch_size):
        df = batch.to_pandas()
        n = len(df)
        processed += n
        
        if processed % 500000 == 0:
            print(f"  Processed {processed:,} rows...")
        
        # Compute neutral masses
        neutral_masses = np.zeros(n, dtype=np.float32)
        for i in range(n):
            nm = compute_neutral_mass(df['precursor_mz'].iloc[i], df['adduct'].iloc[i])
            neutral_masses[i] = nm if nm is not None else np.nan
        
        # Parse collision energy
        collision_energy = df['collision_energy_orig'].apply(parse_collision_energy).values.astype(np.float32)
        
        # Compute top5 and precursor peak
        top5_frac = np.zeros(n, dtype=np.float32)
        precursor_present = np.zeros(n, dtype=bool)
        
        for i in range(n):
            mzs = df['ms2_mzs'].iloc[i]
            intens = df['ms2_normalized_intensities'].iloc[i]
            pmz = df['precursor_mz'].iloc[i]
            
            top5_frac[i] = compute_top5_frac(mzs, intens)
            precursor_present[i] = check_precursor_peak(mzs, intens, pmz)
        
        # Create output DataFrame
        results = pd.DataFrame({
            'spectrum_idx': np.arange(processed - n, processed, dtype=np.int32),
            'inchikey14': df['inchikey14'].values,
            'smiles': df['normalized_smiles'].values,
            'ingest_lib': df['ingest_lib'].values,
            'ionization_mode': df['ionization_mode'].values,
            'adduct': df['adduct'].values,
            'precursor_mz': df['precursor_mz'].values.astype(np.float32),
            'neutral_mass': neutral_masses,
            'neutral_mass_reliable': (np.isfinite(neutral_masses) &
                                      (neutral_masses > 50) & (neutral_masses < 5000)),
            'num_peaks': df['num_peaks'].values.astype(np.int32),
            'base_peak_intensity': df['base_peak_intensity'].values.astype(np.float32),
            'collision_energy': collision_energy,
            'top5_intensity_frac': top5_frac,
            'precursor_peak_present': precursor_present,
            'instrument_type': df['instrument_type'].values,
            'molecular_formula': df['molecular_formula'].values,
        })
        
        # Convert to PyArrow table
        table = pa.Table.from_pandas(results)
        
        # Dict encode categorical columns
        for col in ['inchikey14', 'smiles', 'ingest_lib', 'ionization_mode', 'adduct', 'instrument_type', 'molecular_formula']:
            if col in table.column_names:
                table = table.set_column(
                    table.schema.get_field_index(col),
                    col,
                    pa.chunked_array([table.column(col).chunk(0).dictionary_encode()])
                )
        
        # Write
        if writer is None:
            writer = pq.ParquetWriter(output_path, table.schema, compression='zstd')
        writer.write_table(table)
    
    if writer:
        writer.close()

    finalize_reliability(output_path)

    print(f"\nCompleted! Processed {processed:,} spectra")
    print(f"Saved to {output_path}")
    
    # Verify
    verify_pf = pq.ParquetFile(output_path)
    print(f"Output: {verify_pf.metadata.num_rows:,} rows, {verify_pf.metadata.num_row_groups} row groups")
    print(f"Columns: {verify_pf.schema_arrow.names}")


if __name__ == '__main__':
    main()
