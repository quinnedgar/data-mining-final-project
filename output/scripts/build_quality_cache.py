#!/usr/bin/env python3
"""
Build quality profile cache from raw train.parquet.
Outputs: data/processed/quality_profile.parquet, output/figures/quality_summary.csv
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from schema import TRAIN_COLUMNS, compute_neutral_mass

def main():
    print("=" * 60)
    print("PHASE 2.1: Build quality cache")
    print("=" * 60)
    
    pf = pq.ParquetFile('/Users/quinnedgar/ntu-courses/data_mining/final-proj/data/raw/train.parquet')
    total_rows = pf.metadata.num_rows
    print(f"Total rows: {total_rows:,}")
    
    # Columns to analyze
    all_cols = list(TRAIN_COLUMNS.values()) + ['ms2_mzs', 'ms2_normalized_intensities']
    
    # Accumulators
    missing_counts = {col: 0 for col in all_cols}
    non_finite_counts = {col: 0 for col in all_cols if col not in ['ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev', 'collision_energy_orig', 'instrument_type', 'adduct_orig', 'ingest_lib', 'normalized_smiles', 'inchikey', 'inchikey14', 'molecular_formula', 'ionization_mode', 'adduct']}
    min_vals = {col: np.inf for col in ['precursor_mz', 'precursor_error_ppm', 'num_peaks', 'base_peak_intensity']}
    max_vals = {col: -np.inf for col in ['precursor_mz', 'precursor_error_ppm', 'num_peaks', 'base_peak_intensity']}
    
    # For structure-spectrum mapping
    struct_spectra = {}
    struct_adducts = {}
    struct_libs = {}
    
    # Row hashes for duplicate detection
    row_hashes = set()
    duplicate_count = 0
    
    batch_size = 100000
    processed = 0
    
    for batch in pf.iter_batches(columns=all_cols, batch_size=batch_size):
        df = batch.to_pandas()
        processed += len(df)
        
        if processed % 500000 == 0:
            print(f"  Processed {processed:,} rows...")
        
        # Missing counts
        for col in all_cols:
            if col in df.columns:
                missing_counts[col] += df[col].isna().sum()
        
        # Non-finite for numeric columns
        for col in ['precursor_mz', 'precursor_error_ppm', 'num_peaks', 'base_peak_intensity']:
            if col in df.columns:
                vals = df[col].dropna()
                non_finite_counts[col] += (~np.isfinite(vals)).sum()
                if len(vals) > 0:
                    min_vals[col] = min(min_vals[col], vals.min())
                    max_vals[col] = max(max_vals[col], vals.max())
        
        # Structure-spectrum mapping
        for _, row in df.iterrows():
            ik14 = row['inchikey14']
            adduct = row['adduct']
            lib = row['ingest_lib']
            
            struct_spectra[ik14] = struct_spectra.get(ik14, 0) + 1
            
            if ik14 not in struct_adducts:
                struct_adducts[ik14] = set()
            struct_adducts[ik14].add(adduct)
            
            if ik14 not in struct_libs:
                struct_libs[ik14] = set()
            struct_libs[ik14].add(lib)
        
        # Duplicate detection (hash on key columns)
        key_cols = ['inchikey14', 'precursor_mz', 'adduct', 'ionization_mode']
        for _, row in df[key_cols].iterrows():
            h = hash(tuple(row))
            if h in row_hashes:
                duplicate_count += 1
            else:
                row_hashes.add(h)
    
    print(f"\nProcessed {processed:,} rows")
    print(f"Duplicate rows (exact key match): {duplicate_count}")
    
    # Intensity analysis (sample)
    print("\nAnalyzing peak intensities (sample)...")
    intensity_stats = {'min': np.inf, 'max': -np.inf, 'mean': 0, 'count': 0}
    intensity_samples = 0
    for batch in pf.iter_batches(columns=['ms2_normalized_intensities'], batch_size=batch_size):
        df = batch.to_pandas()
        for intens in df['ms2_normalized_intensities'].dropna():
            if isinstance(intens, list) and len(intens) > 0:
                arr = np.array(intens)
                intensity_stats['min'] = min(intensity_stats['min'], arr.min())
                intensity_stats['max'] = max(intensity_stats['max'], arr.max())
                intensity_stats['mean'] += arr.sum()
                intensity_stats['count'] += len(arr)
                intensity_samples += 1
                if intensity_samples >= 10000:
                    break
        if intensity_samples >= 10000:
            break
    
    if intensity_stats['count'] > 0:
        intensity_stats['mean'] /= intensity_stats['count']
    
    # Peak list emptiness
    empty_peaks = 0
    for batch in pf.iter_batches(columns=['num_peaks'], batch_size=batch_size):
        df = batch.to_pandas()
        empty_peaks += (df['num_peaks'] == 0).sum()
    
    # Build quality summary DataFrame
    quality_rows = []
    for col in all_cols:
        missing = missing_counts.get(col, 0)
        pct = missing / total_rows * 100
        quality_rows.append({
            'column': col,
            'missing_count': missing,
            'missing_pct': round(pct, 2),
            'dtype': str(pf.schema_arrow.field(col).type) if col in pf.schema_arrow.names else 'N/A'
        })
    
    quality_df = pd.DataFrame(quality_rows)
    
    # Add summary rows
    summary_rows = [
        {'column': 'TOTAL_ROWS', 'missing_count': total_rows, 'missing_pct': 100.0, 'dtype': 'int'},
        {'column': 'DUPLICATE_ROWS', 'missing_count': duplicate_count, 'missing_pct': round(duplicate_count/total_rows*100, 2), 'dtype': 'int'},
        {'column': 'UNIQUE_STRUCTURES', 'missing_count': len(struct_spectra), 'missing_pct': 0, 'dtype': 'int'},
        {'column': 'EMPTY_PEAK_LISTS', 'missing_count': empty_peaks, 'missing_pct': round(empty_peaks/total_rows*100, 2), 'dtype': 'int'},
        {'column': 'INTENSITY_MIN', 'missing_count': round(intensity_stats['min'], 6), 'missing_pct': 0, 'dtype': 'float'},
        {'column': 'INTENSITY_MAX', 'missing_count': round(intensity_stats['max'], 6), 'missing_pct': 0, 'dtype': 'float'},
        {'column': 'INTENSITY_MEAN', 'missing_count': round(intensity_stats['mean'], 6), 'missing_pct': 0, 'dtype': 'float'},
    ]
    
    for col in ['precursor_mz', 'precursor_error_ppm', 'num_peaks', 'base_peak_intensity']:
        if col in min_vals and min_vals[col] != np.inf:
            summary_rows.append({
                'column': f'{col}_MIN', 'missing_count': round(min_vals[col], 4), 'missing_pct': 0, 'dtype': 'float'
            })
            summary_rows.append({
                'column': f'{col}_MAX', 'missing_count': round(max_vals[col], 4), 'missing_pct': 0, 'dtype': 'float'
            })
    
    # Spectra per structure stats
    spec_per_struct = list(struct_spectra.values())
    summary_rows.append({
        'column': 'SPECTRA_PER_STRUCT_MEAN', 'missing_count': round(np.mean(spec_per_struct), 2), 'missing_pct': 0, 'dtype': 'float'
    })
    summary_rows.append({
        'column': 'SPECTRA_PER_STRUCT_MEDIAN', 'missing_count': np.median(spec_per_struct), 'missing_pct': 0, 'dtype': 'float'
    })
    summary_rows.append({
        'column': 'SPECTRA_PER_STRUCT_MAX', 'missing_count': np.max(spec_per_struct), 'missing_pct': 0, 'dtype': 'float'
    })
    
    # Adducts per structure
    adducts_per_struct = [len(v) for v in struct_adducts.values()]
    summary_rows.append({
        'column': 'ADDUCTS_PER_STRUCT_MEAN', 'missing_count': round(np.mean(adducts_per_struct), 2), 'missing_pct': 0, 'dtype': 'float'
    })
    summary_rows.append({
        'column': 'STRUCTS_MULTI_ADDUCT', 'missing_count': sum(1 for v in adducts_per_struct if v > 1), 'missing_pct': 0, 'dtype': 'int'
    })
    
    # Libraries per structure
    libs_per_struct = [len(v) for v in struct_libs.values()]
    summary_rows.append({
        'column': 'LIBS_PER_STRUCT_MEAN', 'missing_count': round(np.mean(libs_per_struct), 2), 'missing_pct': 0, 'dtype': 'float'
    })
    summary_rows.append({
        'column': 'STRUCTS_MULTI_LIB', 'missing_count': sum(1 for v in libs_per_struct if v > 1), 'missing_pct': 0, 'dtype': 'int'
    })
    
    summary_df = pd.DataFrame(summary_rows)
    quality_df = pd.concat([quality_df, summary_df], ignore_index=True)
    
    # Save
    output_dir = Path('/Users/quinnedgar/ntu-courses/data_mining/final-proj/output/figures')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    csv_path = output_dir / 'quality_summary.csv'
    quality_df.to_csv(csv_path, index=False)
    print(f"\nSaved quality summary to {csv_path}")
    
    # Also save as parquet for downstream use
    proc_dir = Path('/Users/quinnedgar/ntu-courses/data_mining/final-proj/data/processed')
    proc_dir.mkdir(parents=True, exist_ok=True)
    
    parquet_path = proc_dir / 'quality_profile.parquet'
    table = pa.Table.from_pandas(quality_df)
    pq.write_table(table, parquet_path, compression='zstd')
    print(f"Saved quality profile to {parquet_path}")
    
    # Log problems
    prob_path = Path('/Users/quinnedgar/ntu-courses/data_mining/final-proj/agent/problems.md')
    prob_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(prob_path, 'a') as f:
        f.write(f"\n## Quality Profile Issues ({pd.Timestamp.now()})\n")
        for _, row in quality_df.iterrows():
            if row['missing_pct'] > 0 and row['column'] not in ['TOTAL_ROWS', 'DUPLICATE_ROWS', 'UNIQUE_STRUCTURES']:
                f.write(f"- {row['column']}: {row['missing_pct']:.2f}% missing\n")
        f.write(f"- Duplicate rows: {duplicate_count}\n")
        f.write(f"- Empty peak lists: {empty_peaks}\n")
        f.write(f"- Intensity range: [{intensity_stats['min']:.4f}, {intensity_stats['max']:.4f}], mean: {intensity_stats['mean']:.4f}\n")
        f.write(f"- Structures with multiple adducts: {sum(1 for v in adducts_per_struct if v > 1)}\n")
        f.write(f"- Structures in multiple libraries: {sum(1 for v in libs_per_struct if v > 1)}\n")
    
    print("\nQuality cache complete!")
    print(f"Unique structures: {len(struct_spectra):,}")
    print(f"Max spectra per structure: {np.max(spec_per_struct)}")
    print(f"Structures with >1 adduct: {sum(1 for v in adducts_per_struct if v > 1):,}")
    print(f"Structures in >1 library: {sum(1 for v in libs_per_struct if v > 1):,}")


if __name__ == '__main__':
    main()