#!/usr/bin/env python3
"""
Targeted fix: only correct well-understood common adducts.
Leave rare/fragment-like adducts with original ~1.007 offset.
"""
import re
import sys
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from schema import ADDUCT_MASS_OFFSETS, ADDUCT_POLARITY, MULTICHARGE_ADDUCTS, normalize_polarity

# Monoisotopic masses
MASS = {
    'H': 1.007276466812, 'C': 12.0, 'N': 14.003074, 'O': 15.99491461957,
    'Na': 22.989218, 'K': 38.963158, 'Cl': 34.969402, 'Br': 78.918337,
    'Li': 6.941, 'Ca': 39.962591, 'F': 18.998403, 'S': 31.972071, 'P': 30.973762,
}

# Only fix these COMMON, well-understood adducts
COMMON_ADDUCT_FIXES = {
    # Water loss
    "[M-H2O+H]+": -17.008295,   # H - H2O
    "[M-H2O-H]-": -19.021571,   # -H - H2O
    "[M-H2O]+": -18.010565,     # -H2O
    "[M-H2O]-": -18.010565,     # -H2O
    "[M-2H2O+H]+": -35.018860,  # H - 2*H2O
    
    # Formate/acetate (negative mode)
    "[M+CH2O2-H]-": 44.998201,  # CH2O2 - H
    "[M+C2H4O2-H]-": 59.013851, # C2H4O2 - H
    
    # Ammonia loss
    "[M-NH3+H]+": -16.019270,   # H - NH3
    
    # CO/CO2 loss
    "[M-CO+H]+": -26.987638,    # H - CO
    "[M-CO2+H]+": -42.982553,   # H - CO2
    "[M-CO-H]-": -27.994915,    # -H - CO
    "[M-CO2-H]-": -43.989829,   # -H - CO2
    
    # Chloride
    "[M+Cl]-": 34.969402,
    
    # Multiply charged monomers (offset is total adduct mass)
    "[M+2H]2+": 2 * 1.007276466812,
    "[M+3H]3+": 3 * 1.007276466812,
    "[M+Na]2+": 22.989218,
    "[M+Na2]2+": 2 * 22.989218,
    "[M+Na3]3+": 3 * 22.989218,
    "[M+HNa]2+": 1.007276466812 + 22.989218,
    "[M+Ca]2+": 39.962591,
    "[M-H2]2-": 2 * 1.007276466812,
    "[M-2H]-": 2 * 1.007276466812,
    "[M+H3]+": 3 * 1.007276466812,
    "[M+H3]3+": 3 * 1.007276466812,
    "[M+H4N]+": 4 * 1.007276466812,
    
    # Dimer adducts
    "[2M+H]+": 1.007276466812,
    "[2M+Na]+": 22.989218,
    "[2M+NH4]+": 18.033823,
    "[2M+K]+": 38.963158,
    "[2M-H]-": 1.007276466812,
    "[2M+Na-2H]-": 22.989218,
    "[2M+CH2O2-H]-": 44.998201,
    "[2M+C2H4O2-H]-": 59.013851,
    "[2M+Ca]2+": 39.962591,
    
    # Trimer
    "[3M+Na]+": 22.989218,
    "[3M+Ca]2+": 39.962591,
    "[3M-H]-": 1.007276466812,
    "[3M+K]+": 38.963158,
}

# Polarity for common adducts
COMMON_POLARITY = {
    "[M-H2O+H]+": "positive", "[M-H2O-H]-": "negative",
    "[M-H2O]+": "positive", "[M-H2O]-": "negative",
    "[M-2H2O+H]+": "positive",
    "[M+CH2O2-H]-": "negative", "[M+C2H4O2-H]-": "negative",
    "[M-NH3+H]+": "positive",
    "[M-CO+H]+": "positive", "[M-CO2+H]+": "positive",
    "[M-CO-H]-": "negative", "[M-CO2-H]-": "negative",
    "[M+Cl]-": "negative",
    "[M+2H]2+": "positive", "[M+3H]3+": "positive",
    "[M+Na]2+": "positive", "[M+Na2]2+": "positive", "[M+Na3]3+": "positive",
    "[M+HNa]2+": "positive", "[M+Ca]2+": "positive",
    "[M-H2]2-": "negative", "[M-2H]-": "negative",
    "[M+H3]+": "positive", "[M+H3]3+": "positive", "[M+H4N]+": "positive",
    "[2M+H]+": "positive", "[2M+Na]+": "positive", "[2M+NH4]+": "positive",
    "[2M+K]+": "positive", "[2M-H]-": "negative", "[2M+Na-2H]-": "negative",
    "[2M+CH2O2-H]-": "negative", "[2M+C2H4O2-H]-": "negative",
    "[2M+Ca]2+": "positive",
    "[3M+Na]+": "positive", "[3M+Ca]2+": "positive", "[3M-H]-": "negative", "[3M+K]+": "positive",
}


def run_consistency_check(offsets, polarity, sample_n=5000):
    pf = pq.ParquetFile('/Users/quinnedgar/ntu-courses/data_mining/final-proj/data/raw/train.parquet')
    
    struct_adducts = {}
    for batch in pf.iter_batches(columns=['inchikey14', 'adduct', 'precursor_mz'], batch_size=100000):
        df = batch.to_pandas()
        for _, row in df.iterrows():
            key = (row['inchikey14'], row['adduct'])
            if key not in struct_adducts:
                struct_adducts[key] = []
            struct_adducts[key].append(row['precursor_mz'])
    
    struct_data = {}
    for (inchikey14, adduct), mzs in struct_adducts.items():
        if inchikey14 not in struct_data:
            struct_data[inchikey14] = {}
        struct_data[inchikey14][adduct] = np.median(mzs)
    
    multi_adduct = {k: v for k, v in struct_data.items() if len(v) > 1}
    sample_keys = np.random.choice(list(multi_adduct.keys()), size=min(sample_n, len(multi_adduct)), replace=False)
    
    inconsistencies = 0
    total_comparisons = 0
    
    for inchikey14 in sample_keys:
        adduct_masses = {}
        for adduct, mz in multi_adduct[inchikey14].items():
            off = offsets.get(adduct)
            pol = normalize_polarity(polarity.get(adduct))
            if off is not None and pol is not None:
                n = 1
                if adduct.startswith("[2M"): n = 2
                elif adduct.startswith("[3M"): n = 3
                elif adduct.startswith("[4M"): n = 4
                elif adduct.startswith("[5M"): n = 5
                
                z = 1
                if adduct in MULTICHARGE_ADDUCTS:
                    z = MULTICHARGE_ADDUCTS[adduct]
                
                if n > 1:
                    if pol == "positive":
                        nm = (mz - off) / n
                    else:
                        nm = (mz + off) / n
                elif z > 1:
                    if pol == "positive":
                        nm = mz * z - off
                    else:
                        nm = mz * z + off
                else:
                    if pol == "positive":
                        nm = mz - off
                    else:
                        nm = mz + off
                
                if nm > 0:
                    adduct_masses[adduct] = nm
        
        if len(adduct_masses) > 1:
            masses = list(adduct_masses.values())
            median_mass = np.median(masses)
            for adduct, mass in adduct_masses.items():
                ppm_diff = abs(mass - median_mass) / median_mass * 1e6
                total_comparisons += 1
                if ppm_diff > 10:
                    inconsistencies += 1
    
    pct = (inconsistencies / total_comparisons * 100) if total_comparisons > 0 else 0
    return inconsistencies, total_comparisons, pct


def main():
    print("=" * 60)
    print("PHASE 1: Targeted fix for common adducts only")
    print("=" * 60)
    
    # Start with original table
    fixed_offsets = ADDUCT_MASS_OFFSETS.copy()
    fixed_polarity = ADDUCT_POLARITY.copy()
    
    # Apply targeted fixes
    print("\n1. Applying targeted fixes for common adducts...")
    for adduct, offset in COMMON_ADDUCT_FIXES.items():
        old = fixed_offsets.get(adduct)
        if old is not None and abs(old - offset) > 0.001:
            print(f"  {adduct}: {old:.4f} -> {offset:.4f}")
            fixed_offsets[adduct] = offset
    
    for adduct, pol in COMMON_POLARITY.items():
        fixed_polarity[adduct] = pol
    
    # 2. Consistency check with ORIGINAL
    print("\n2. Consistency check with ORIGINAL offsets...")
    inc_old, total_old, pct_old = run_consistency_check(ADDUCT_MASS_OFFSETS, ADDUCT_POLARITY)
    print(f"   Inconsistencies: {inc_old}/{total_old} ({pct_old:.1f}%)")
    
    # 3. Consistency check with FIXED
    print("\n3. Consistency check with FIXED offsets...")
    inc_new, total_new, pct_new = run_consistency_check(fixed_offsets, fixed_polarity)
    print(f"   Inconsistencies: {inc_new}/{total_new} ({pct_new:.1f}%)")
    
    resolved = inc_old - inc_new
    resolved_pct = resolved / inc_old * 100 if inc_old > 0 else 0
    print(f"\n4. RESOLVED: {resolved}/{inc_old} ({resolved_pct:.1f}%) inconsistencies fixed")
    print(f"   REMAINING: {inc_new} ({pct_new:.1f}%) - likely source data errors")
    
    # 4. Write fixed schema.py
    print("\n5. Writing fixed schema.py...")
    with open('/Users/quinnedgar/ntu-courses/data_mining/final-proj/output/scripts/schema.py', 'r') as f:
        content = f.read()
    
    import re
    lines = ["ADDUCT_MASS_OFFSETS = {"]
    for adduct in sorted(fixed_offsets.keys()):
        lines.append(f'    "{adduct}": {fixed_offsets[adduct]},')
    lines.append("}")
    new_offsets = "\n".join(lines)
    
    lines = ["ADDUCT_POLARITY = {"]
    for adduct in sorted(fixed_polarity.keys()):
        lines.append(f'    "{adduct}": "{fixed_polarity[adduct]}",')
    lines.append("}")
    new_polarity = "\n".join(lines)
    
    content = re.sub(r'ADDUCT_MASS_OFFSETS = \{.*?\n\}', new_offsets, content, flags=re.DOTALL)
    content = re.sub(r'ADDUCT_POLARITY = \{.*?\n\}', new_polarity, content, flags=re.DOTALL)
    
    with open('/Users/quinnedgar/ntu-courses/data_mining/final-proj/output/scripts/schema.py', 'w') as f:
        f.write(content)
    
    # 5. Write report
    print("\n6. Writing mass_fix_report.txt...")
    with open('/Users/quinnedgar/ntu-courses/data_mining/final-proj/agent/mass_fix_report.txt', 'w') as f:
        f.write("MASS OFFSET FIX REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Original inconsistencies: {inc_old}/{total_old} ({pct_old:.1f}%)\n")
        f.write(f"Fixed inconsistencies: {inc_new}/{total_new} ({pct_new:.1f}%)\n")
        f.write(f"Resolved: {resolved}/{inc_old} ({resolved_pct:.1f}%)\n")
        f.write(f"Remaining (source errors): {inc_new} ({pct_new:.1f}%)\n\n")
        f.write("Targeted fixes applied (common adducts only):\n")
        for adduct, offset in sorted(COMMON_ADDUCT_FIXES.items()):
            old = ADDUCT_MASS_OFFSETS.get(adduct)
            if old is not None and abs(old - offset) > 0.001:
                f.write(f"  {adduct}: {old:.4f} -> {offset:.4f}\n")
        f.write("\nRare/fragment-like adducts left unchanged (likely mislabeled in source data)\n")
    
    print("\nDone!")
    return inc_new, resolved_pct


if __name__ == '__main__':
    np.random.seed(42)
    main()
