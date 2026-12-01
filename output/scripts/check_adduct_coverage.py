#!/usr/bin/env python3
"""
Check adduct coverage against the mass offset table.
Logs any adducts in the data that aren't in the table.
"""
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # repo root (final-proj/)
import pyarrow.parquet as pq
import sys
sys.path.insert(0, str(PROJECT_ROOT / 'output/scripts'))
from schema import ADDUCT_MASS_OFFSETS, ADDUCT_POLARITY, get_adduct_offset, get_adduct_polarity

def main():
    pf = pq.ParquetFile(str(PROJECT_ROOT / 'data/raw/train.parquet'))
    
    # Collect all unique adducts
    adducts = set()
    adduct_origs = set()
    
    for batch in pf.iter_batches(columns=['adduct', 'adduct_orig'], batch_size=100000):
        df = batch.to_pandas()
        adducts.update(df['adduct'].dropna().unique())
        adduct_origs.update(df['adduct_orig'].dropna().unique())
    
    print(f"Unique adduct values: {len(adducts)}")
    print(f"Unique adduct_orig values: {len(adduct_origs)}")
    
    # Check coverage
    missing_adduct = []
    missing_polarity = []
    
    for adduct in sorted(adducts):
        offset = get_adduct_offset(adduct)
        polarity = get_adduct_polarity(adduct)
        if offset is None:
            missing_adduct.append(adduct)
        if polarity is None:
            missing_polarity.append(adduct)
    
    print(f"\nAdducts missing from mass offset table: {len(missing_adduct)}")
    for a in missing_adduct:
        print(f"  {a}")
    
    print(f"\nAdducts missing from polarity table: {len(missing_polarity)}")
    for a in missing_polarity:
        print(f"  {a}")
    
    # Also check adduct_orig
    missing_orig = []
    for adduct in sorted(adduct_origs):
        offset = get_adduct_offset(adduct)
        if offset is None:
            missing_orig.append(adduct)
    
    print(f"\nadduct_orig values missing from mass offset table: {len(missing_orig)}")
    for a in missing_orig:
        print(f"  {a}")
    
    # Show all adducts with their offsets for verification
    print("\n=== All adducts with offsets ===")
    for adduct in sorted(adducts):
        offset = get_adduct_offset(adduct)
        polarity = get_adduct_polarity(adduct)
        status = "OK" if offset is not None else "MISSING"
        print(f"  {adduct}: offset={offset}, polarity={polarity} [{status}]")
    
    # Write missing to file for reference
    with open(str(PROJECT_ROOT / 'agent/missing_adducts.txt'), 'w') as f:
        f.write("Missing from mass offset table:\n")
        for a in missing_adduct:
            f.write(f"  {a}\n")
        f.write("\nMissing from polarity table:\n")
        for a in missing_polarity:
            f.write(f"  {a}\n")
        f.write("\nadduct_orig missing:\n")
        for a in missing_orig:
            f.write(f"  {a}\n")
    
    return len(missing_adduct) == 0 and len(missing_polarity) == 0

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
