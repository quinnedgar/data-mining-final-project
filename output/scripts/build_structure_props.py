#!/usr/bin/env python3
"""
Build RDKit structure properties for all unique SMILES.
Output: data/processed/structure_props.parquet
"""
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # repo root (final-proj/)
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors
from joblib import Parallel, delayed
import sys

def compute_props(smiles):
    """Compute RDKit properties for a single SMILES."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        props = {
            'smiles': smiles,
            'mol_weight': Descriptors.ExactMolWt(mol),
            'heavy_atoms': Descriptors.HeavyAtomCount(mol),
            'ring_count': Descriptors.RingCount(mol),
            'stereo_centers': len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)),
            'sp3_fraction': Descriptors.FractionCSP3(mol),
            'qed': Descriptors.qed(mol),
            'bertz_ct': Descriptors.BertzCT(mol),
            'n_lipinski_hbd': Descriptors.NumHDonors(mol),
            'n_lipinski_hba': Descriptors.NumHAcceptors(mol),
        }
        
        # Compute InChIKey14
        inchi = Chem.inchi.MolToInchiKey(mol)
        props['inchikey14_computed'] = inchi[:14] if inchi else None
        
        return props
    except Exception as e:
        return {'smiles': smiles, 'error': str(e)}

def main():
    print("=" * 60)
    print("PHASE 2.4: Build structure properties cache (RDKit)")
    print("=" * 60)
    
    # Load unique SMILES from structure_aggregates
    pf = pq.ParquetFile(str(PROJECT_ROOT / 'data/processed/structure_aggregates.parquet'))
    df = pf.read().to_pandas()
    
    unique_smiles = df['smiles'].unique()
    print(f"Unique SMILES to process: {len(unique_smiles):,}")
    
    # Process in parallel
    print("Computing properties in parallel...")
    n_jobs = -1  # Use all cores
    batch_size = 1000
    
    results = Parallel(n_jobs=n_jobs, batch_size=batch_size, verbose=10)(
        delayed(compute_props)(smiles) for smiles in unique_smiles
    )
    
    # Filter successful
    valid_results = [r for r in results if r is not None and 'error' not in r]
    errors = [r for r in results if r is not None and 'error' in r]
    
    print(f"Successful: {len(valid_results):,}")
    print(f"Failed: {len(errors):,}")
    
    if errors:
        print("Sample errors:", errors[:5])
    
    # Create DataFrame
    props_df = pd.DataFrame(valid_results)
    
    # Verify inchikey14 matches
    if 'inchikey14_computed' in props_df.columns:
        # Merge with original to check
        merged = props_df.merge(df[['smiles', 'inchikey14']], on='smiles', how='left')
        mismatches = merged[merged['inchikey14'] != merged['inchikey14_computed']]
        print(f"InChIKey14 mismatches: {len(mismatches):,}")
        if len(mismatches) > 0:
            print("Sample mismatches:")
            print(mismatches[['smiles', 'inchikey14', 'inchikey14_computed']].head(10))
    
    # Save
    proc_dir = Path(str(PROJECT_ROOT / 'data/processed'))
    output_path = proc_dir / 'structure_props.parquet'
    
    table = pa.Table.from_pandas(props_df)
    pq.write_table(table, output_path, compression='zstd')
    
    print(f"\nSaved to {output_path}")
    print(f"Columns: {props_df.columns.tolist()}")
    print(f"Rows: {len(props_df):,}")


if __name__ == '__main__':
    main()