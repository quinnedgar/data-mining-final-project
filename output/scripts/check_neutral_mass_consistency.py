#!/usr/bin/env python3
"""
Consistency check: for structures with spectra in multiple adducts,
computed neutral masses should agree within a few ppm.
"""
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # repo root (final-proj/)
import pyarrow.parquet as pq
import numpy as np
import sys
sys.path.insert(0, str(PROJECT_ROOT / 'output/scripts'))
from schema import compute_neutral_mass, is_multimer_adduct

def main():
    pf = pq.ParquetFile(str(PROJECT_ROOT / 'data/raw/train.parquet'))
    
    # Collect neutral masses per structure per adduct
    struct_adduct_masses = {}
    
    for batch in pf.iter_batches(columns=['inchikey14', 'adduct', 'precursor_mz'], batch_size=100000):
        df = batch.to_pandas()
        for _, row in df.iterrows():
            inchikey14 = row['inchikey14']
            adduct = row['adduct']
            precursor_mz = row['precursor_mz']
            
            nm = compute_neutral_mass(precursor_mz, adduct)
            if nm is not None and nm > 0:
                key = (inchikey14, adduct)
                if key not in struct_adduct_masses:
                    struct_adduct_masses[key] = []
                struct_adduct_masses[key].append(nm)
    
    # For each structure, compute median neutral mass per adduct
    struct_medians = {}
    for (inchikey14, adduct), masses in struct_adduct_masses.items():
        if inchikey14 not in struct_medians:
            struct_medians[inchikey14] = {}
        struct_medians[inchikey14][adduct] = np.median(masses)
    
    # Check consistency for structures with multiple adducts
    inconsistencies = []
    for inchikey14, adduct_masses in struct_medians.items():
        if len(adduct_masses) > 1:
            masses = list(adduct_masses.values())
            median_mass = np.median(masses)
            for adduct, mass in adduct_masses.items():
                ppm_diff = abs(mass - median_mass) / median_mass * 1e6
                if ppm_diff > 10:  # More than 10 ppm from median
                    inconsistencies.append({
                        'inchikey14': inchikey14,
                        'adduct': adduct,
                        'mass': mass,
                        'median_mass': median_mass,
                        'ppm_diff': ppm_diff,
                        'n_adducts': len(adduct_masses)
                    })
    
    print(f"Structures with multiple adducts: {sum(1 for v in struct_medians.values() if len(v) > 1)}")
    print(f"Inconsistencies (>10 ppm from median): {len(inconsistencies)}")
    
    if inconsistencies:
        # Show top 20
        inconsistencies.sort(key=lambda x: -x['ppm_diff'])
        print("\nTop 20 inconsistencies:")
        for inc in inconsistencies[:20]:
            print(f"  {inc['inchikey14']} {inc['adduct']}: mass={inc['mass']:.4f}, median={inc['median_mass']:.4f}, ppm_diff={inc['ppm_diff']:.1f}")
        
        # Save to file
        import pandas as pd
        df_inc = pd.DataFrame(inconsistencies)
        df_inc.to_csv(str(PROJECT_ROOT / 'agent/neutral_mass_inconsistencies.csv'), index=False)
        print(f"\nSaved {len(inconsistencies)} inconsistencies to agent/neutral_mass_inconsistencies.csv")
    else:
        print("All consistent within 10 ppm!")
    
    # Also check multimer handling
    print("\n=== Multimer adduct check ===")
    multimer_count = 0
    for (inchikey14, adduct), masses in struct_adduct_masses.items():
        if is_multimer_adduct(adduct):
            multimer_count += 1
            median_mass = np.median(masses)
            print(f"  {inchikey14} {adduct}: median monomer mass = {median_mass:.4f}")
            if multimer_count > 10:
                print("  ...")
                break
    
    return len(inconsistencies) == 0

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
