"""
Schema definitions for Enveda CASMI 2026 data.
Maps column roles to actual column names in train/test parquet files.
"""

# Train columns
TRAIN_COLUMNS = {
    "structure_id": "inchikey14",
    "smiles": "normalized_smiles",
    "inchikey_full": "inchikey",
    "molecular_formula": "molecular_formula",
    "ionization_mode": "ionization_mode",
    "instrument_type": "instrument_type",
    "adduct": "adduct",
    "adduct_orig": "adduct_orig",
    "precursor_mz": "precursor_mz",
    "precursor_error_ppm": "precursor_error_ppm",
    "peak_mzs": "ms2_mzs",
    "peak_intensities": "ms2_normalized_intensities",
    "num_peaks": "num_peaks",
    "base_peak_intensity": "base_peak_intensity",
    "collision_energy_ev": "collision_energy_ev",
    "collision_energy_orig": "collision_energy_orig",
    "collision_energy_orig_units": "collision_energy_orig_units",
    "source_library": "ingest_lib",
}

# Test columns
TEST_COLUMNS = {
    "molecule_id": "molecule_id",
    "spectrum_id": "spectrum_id",
    "peak_mzs": "ms2_mzs",
    "peak_intensities": "ms2_normalized_intensities",
    "base_peak_intensity": "base_peak_intensity",
    "adduct": "adduct",
    "ionization_mode": "ionization_mode",
    "instrument_type": "instrument_type",
    "precursor_mz": "precursor_mz",
    "collision_energy_orig": "collision_energy_orig",
    "collision_energy_ev": "collision_energy_ev",
    "collision_energy_orig_units": "collision_energy_orig_units",
}

# Derived columns (computed during processing)
DERIVED_COLUMNS = {
    "neutral_mass": "neutral_mass",
    "inchikey14_computed": "inchikey14_computed",
}

# Adduct mass offsets (monoisotopic, accounting for electron mass)
# For monomer adducts (singly charged): neutral_mass = precursor_mz - offset (positive) or precursor_mz + offset (negative)
# For multimers (dimer, trimer): neutral_mass = (precursor_mz - offset) / n (positive) or (precursor_mz + offset) / n (negative)
# For multiply charged monomers: neutral_mass = precursor_mz * z - offset (positive) or precursor_mz * z + offset (negative)
# Values are the mass of the adduct group itself (total for the ion)
ADDUCT_MASS_OFFSETS = {
    "[2M+C2H4N]+": 42.032179867248,
    "[2M+C2H4O2-H]-": 59.013851,
    "[2M+CH2O2-H]-": 44.998201,
    "[2M+Ca-H]+": 39.962591,
    "[2M+Ca]2+": 39.962591,
    "[2M+H-O2]+": 1.007276466812,
    "[2M+H]+": 1.007276466812,
    "[2M+K]+": 38.963158,
    "[2M+NH4]+": 18.033823,
    "[2M+Na-2H]-": 22.989218,
    "[2M+Na-H2O]+": 4.979750446806001,
    "[2M+Na-H5N]-": 22.989218,
    "[2M+Na-O2]+": 22.989218,
    "[2M+Na-O3]+": 22.989218,
    "[2M+Na2-H3]+": 45.978436,
    "[2M+Na2-H]+": 45.978436,
    "[2M+Na3-H4]-": 68.96765400000001,
    "[2M+Na]+": 22.989218,
    "[2M-H3O2]+": 0.0,
    "[2M-H3]-": 0.0,
    "[2M-H5O3]+": 0.0,
    "[2M-HO]+": 0.0,
    "[2M-H]+": 0.0,
    "[2M-H]-": 1.007276466812,
    "[3M+Ca-H]+": 39.962591,
    "[3M+Ca]2+": 39.962591,
    "[3M+H4N]+": 0.0,
    "[3M+K]+": 38.963158,
    "[3M+Na-H4O2]+": 22.989218,
    "[3M+Na]+": 22.989218,
    "[3M-H]-": 1.007276466812,
    "[4M+Ca]2+": 39.962591,
    "[5M+Ca]2+": 39.962591,
    "[Cat]2+": 0,
    "[M+2H]2+": 2.014552933624,
    "[M+2Na-H]+": 0.0,
    "[M+3H]3+": 3.0218294004360002,
    "[M+Br]-": 78.918337,
    "[M+C2F3O2]-": 112.98503823914001,
    "[M+C2H2NaO2]-": 80.99360017276399,
    "[M+C2H3NNa]+": 64.01412140043601,
    "[M+C2H4N]+": 42.032179867248,
    "[M+C2H4O2-H]-": 59.013851,
    "[M+C2H5N]2+": 43.03945633406,
    "[M+C2H7N2]+": 59.057083267684,
    "[M+C2H7OS]+": 79.01792088725401,
    "[M+C2HO]-": 41.002191086382,
    "[M+C4H8N2]+": 84.064359734496,
    "[M+C6H11N3]+": 125.089263134932,
    "[M+CH2O2-H]-": 44.998201,
    "[M+CH3O2]+": 47.011658639576,
    "[M+CH3]+": 15.021829400436001,
    "[M+CH5O]+": 33.031296953630005,
    "[M+Ca-H]+": 39.962591,
    "[M+Ca]2+": 39.962591,
    "[M+Cl]-": 34.969402,
    "[M+H-CO2]+": -42.982552772328,
    "[M+H-CO]+": -26.987638152758,
    "[M+H-O3S]+": 1.007276466812,
    "[M+H-O]+": -14.987638152758,
    "[M+H3O]+": 19.016744020006,
    "[M+H3]+": 3.0218294004360002,
    "[M+HNa]2+": 23.996494466812003,
    "[M+HO]+": 17.002191086382002,
    "[M+HO]-": 17.002191086382002,
    "[M+H]+": 1.007276466812,
    "[M+K-H2]-": 38.963158,
    "[M+K]+": 38.963158,
    "[M+Li-H]+": 6.941,
    "[M+Li]+": 6.941,
    "[M+N-O2]+": 14.003074,
    "[M+NH4]+": 18.032179867248,
    "[M+Na-H2O]+": 4.979750446806001,
    "[M+Na-H2]-": 22.989218,
    "[M+Na-H]+": 22.989218,
    "[M+Na2]2+": 45.978436,
    "[M+Na3]3+": 68.96765400000001,
    "[M+Na]+": 22.989218,
    "[M-2H2O+H]+": -35.01886,
    "[M-2H]-": 2.014552933624,
    "[M-C12H19O9]+": -307.09248444555806,
    "[M-C18H29O14]+": -469.139822211528,
    "[M-C2H3O]-": 0.0,
    "[M-C3H5]+": 0.0,
    "[M-C3H6NO2]-": -88.036562040012,
    "[M-C3H7O2]-": -75.04076450682399,
    "[M-C4H11O2]+": -91.069870374072,
    "[M-C4H7]+": -55.050935267684,
    "[M-C5H7O3]+": -115.035679126394,
    "[M-C5H9N2O]+": -113.06655082087799,
    "[M-C6H11O5]-": -163.054614232782,
    "[M-C6H11O6]+": -179.049528852352,
    "[M-C6H13O2]+": -117.084423307696,
    "[M-C6H9O4]+": -145.04514667958802,
    "[M-C6H9O5]+": -161.040061299158,
    "[M-C6H9O8S]+": -240.996876157868,
    "[M-C7H11O6]+": -191.049528852352,
    "[M-C7H5O]+": -105.03129695362999,
    "[M-C8H9O]+": -121.060402820878,
    "[M-C9H9O5]+": -197.040061299158,
    "[M-CH3F2O2]-": -85.008464639576,
    "[M-CH3O]+": 0.0,
    "[M-CH3]-": -15.021829400436001,
    "[M-CH4]-": 0.0,
    "[M-CO2-H]-": -43.98982923914,
    "[M-H21]-": 0.0,
    "[M-H2N]+": 0.0,
    "[M-H2O+H]+": -17.008295,
    "[M-H2O-H]-": -19.021571,
    "[M-H2O2]2+": -34.004382172764004,
    "[M-H2O]+": -18.010565,
    "[M-H2]2-": 2.014552933624,
    "[M-H4O3]2+": 0.0,
    "[M-H5O3]+": 0.0,
    "[M-H7O4]+": 0.0,
    "[M-H9O5]+": 0.0,
    "[M-H]-": 0.0,
    "[M-O3P]+": 0.0,
    "[M-O]+": -15.99491461957,
    "[M]+": 0,
    "[M]-": 0,
}

# Corrected offsets for adducts whose base-table values were wrong (sign, missing
# proton, or H-vs-proton convention). Values are derived from monoisotopic masses
# and cross-checked against molecular_formula exact masses (see
# attempt1/derived_offsets_preview.csv and attempt1/scripts/verify_adducts.py).
# This update runs at import time so it also survives fix_and_diagnose_mass.py
# rewriting the base literal above.
ADDUCT_MASS_OFFSETS.update({
    # Negative-mode ADDITION adducts: offset must be negative (neutral = precursor + offset).
    "[M+CH2O2-H]-": -44.998201,
    "[2M+CH2O2-H]-": -44.998201,
    "[M+C2H4O2-H]-": -59.013851,
    "[2M+C2H4O2-H]-": -59.013851,
    "[M+Cl]-": -34.969401,
    "[M+Br]-": -78.918886,
    "[M+C2F3O2]-": -112.985038,
    # H-loss / neutral-loss adducts (previous values had wrong sign or size).
    "[M-H]-": 1.007276466812,
    "[M-2H]-": 2.015650064,
    "[M-H2O+H]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M-H2O-H]-": 19.017841,
    "[M-CO2-H]-": 44.997106,
    "[M-H2N]+": -16.018724,
    "[M+H-O3S]+": -78.948991,
    "[M-C6H11O5]-": 163.060648,
    "[M+K-H2]-": -36.948056,
    # Ammonium / metal / multimer / charge-state corrections.
    "[M+NH4]+": 18.033825553,
    "[2M+NH4]+": 18.033825553,
    "[M+C2H4N]+": 42.033825553,
    "[M+2Na-H]+": 44.97116495,
    "[2M+Na-2H]-": -20.974668,
    "[M+Na-H2]-": -20.974668,
    "[M+Ca]2+": 39.96149382,
    "[M+Ca-H]+": 38.954766,
    "[2M+Ca-H]+": 38.954766,
    "[3M+Ca-H]+": 38.954766,
    "[M+Li-H]+": 6.008179,
    # Small empirical calibration corrections from formula-based derivation.
    "[M-H5O3]+": -54.442626,
    "[M+CH5O]+": 33.033491,
    "[M+CH3O2]+": 47.012756,
    "[M+C2H3NNa]+": 64.015770,
})

# Adduct polarity (for neutral mass calculation)
ADDUCT_POLARITY = {
    "[2M+C2H4N]+": "+",
    "[2M+C2H4O2-H]-": "negative",
    "[2M+CH2O2-H]-": "negative",
    "[2M+Ca-H]+": "+",
    "[2M+Ca]2+": "positive",
    "[2M+H-O2]+": "+",
    "[2M+H]+": "positive",
    "[2M+K]+": "positive",
    "[2M+NH4]+": "positive",
    "[2M+Na-2H]-": "negative",
    "[2M+Na-H2O]+": "+",
    "[2M+Na-H5N]-": "-",
    "[2M+Na-O2]+": "+",
    "[2M+Na-O3]+": "+",
    "[2M+Na2-H3]+": "+",
    "[2M+Na2-H]+": "+",
    "[2M+Na3-H4]-": "-",
    "[2M+Na]+": "positive",
    "[2M-H3O2]+": "+",
    "[2M-H3]-": "-",
    "[2M-H5O3]+": "+",
    "[2M-HO]+": "+",
    "[2M-H]+": "+",
    "[2M-H]-": "negative",
    "[3M+Ca-H]+": "+",
    "[3M+Ca]2+": "positive",
    "[3M+H4N]+": "+",
    "[3M+K]+": "positive",
    "[3M+Na-H4O2]+": "+",
    "[3M+Na]+": "positive",
    "[3M-H]-": "negative",
    "[4M+Ca]2+": "+",
    "[5M+Ca]2+": "+",
    "[Cat]2+": "+",
    "[M+2H]2+": "positive",
    "[M+2Na-H]+": "+",
    "[M+3H]3+": "positive",
    "[M+Br]-": "-",
    "[M+C2F3O2]-": "-",
    "[M+C2H2NaO2]-": "-",
    "[M+C2H3NNa]+": "+",
    "[M+C2H4N]+": "+",
    "[M+C2H4O2-H]-": "negative",
    "[M+C2H5N]2+": "+",
    "[M+C2H7N2]+": "+",
    "[M+C2H7OS]+": "+",
    "[M+C2HO]-": "-",
    "[M+C4H8N2]+": "+",
    "[M+C6H11N3]+": "+",
    "[M+CH2O2-H]-": "negative",
    "[M+CH3O2]+": "+",
    "[M+CH3]+": "+",
    "[M+CH5O]+": "+",
    "[M+Ca-H]+": "+",
    "[M+Ca]2+": "positive",
    "[M+Cl]-": "negative",
    "[M+H-CO2]+": "+",
    "[M+H-CO]+": "+",
    "[M+H-O3S]+": "+",
    "[M+H-O]+": "+",
    "[M+H3O]+": "+",
    "[M+H3]+": "positive",
    "[M+H3]3+": "positive",
    "[M+H4N]+": "positive",
    "[M+HNa]2+": "positive",
    "[M+HO]+": "+",
    "[M+HO]-": "-",
    "[M+H]+": "+",
    "[M+K-H2]-": "-",
    "[M+K]+": "+",
    "[M+Li-H]+": "+",
    "[M+Li]+": "+",
    "[M+N-O2]+": "+",
    "[M+NH4]+": "+",
    "[M+Na-H2O]+": "+",
    "[M+Na-H2]-": "-",
    "[M+Na-H]+": "+",
    "[M+Na2]2+": "positive",
    "[M+Na3]3+": "positive",
    "[M+Na]+": "+",
    "[M+Na]2+": "positive",
    "[M-2H2O+H]+": "positive",
    "[M-2H]-": "negative",
    "[M-C12H19O9]+": "+",
    "[M-C18H29O14]+": "+",
    "[M-C2H3O]-": "-",
    "[M-C3H5]+": "+",
    "[M-C3H6NO2]-": "-",
    "[M-C3H7O2]-": "-",
    "[M-C4H11O2]+": "+",
    "[M-C4H7]+": "+",
    "[M-C5H7O3]+": "+",
    "[M-C5H9N2O]+": "+",
    "[M-C6H11O5]-": "-",
    "[M-C6H11O6]+": "+",
    "[M-C6H13O2]+": "+",
    "[M-C6H9O4]+": "+",
    "[M-C6H9O5]+": "+",
    "[M-C6H9O8S]+": "+",
    "[M-C7H11O6]+": "+",
    "[M-C7H5O]+": "+",
    "[M-C8H9O]+": "+",
    "[M-C9H9O5]+": "+",
    "[M-CH3F2O2]-": "-",
    "[M-CH3O]+": "+",
    "[M-CH3]-": "-",
    "[M-CH4]-": "-",
    "[M-CO+H]+": "positive",
    "[M-CO-H]-": "negative",
    "[M-CO2+H]+": "positive",
    "[M-CO2-H]-": "negative",
    "[M-H21]-": "-",
    "[M-H2N]+": "+",
    "[M-H2O+H]+": "positive",
    "[M-H2O-H]-": "negative",
    "[M-H2O2]2+": "+",
    "[M-H2O]+": "positive",
    "[M-H2O]-": "negative",
    "[M-H2]2-": "negative",
    "[M-H4O3]2+": "+",
    "[M-H5O3]+": "+",
    "[M-H7O4]+": "+",
    "[M-H9O5]+": "+",
    "[M-H]-": "-",
    "[M-NH3+H]+": "positive",
    "[M-O3P]+": "+",
    "[M-O]+": "+",
    "[M]+": "+",
    "[M]-": "-",
}

# Aliases: adduct_orig-style spellings -> canonical adduct key.
# Each mapping was verified against the training data (every row pairs the
# adduct_orig spelling with the listed canonical `adduct`). Aliasing lets the
# offsets, polarity and multimer/charge logic inherit from the canonical entry.
ADDUCT_ALIASES = {
    "[2M+C2H3O2]-": "[2M+C2H4O2-H]-",
    "[2M+CHO2]-": "[2M+CH2O2-H]-",
    "[2M+H4N]+": "[2M+NH4]+",
    "[2M+Na-H2]-": "[2M+Na-2H]-",
    "[Anion]-": "[M]-",
    "[Cat]+": "[M]+",
    "[M+C2H3O2]-": "[M+C2H4O2-H]-",
    "[M+CH2O2]-": "[M+CH2O2-H]-",
    "[M+CHO2]-": "[M+CH2O2-H]-",
    "[M+H2]2+": "[M+2H]2+",
    "[M+H3]3+": "[M+3H]3+",
    "[M+H4N]+": "[M+NH4]+",
    "[M+Na2-H]+": "[M+2Na-H]+",
    "[M-CHO2]-": "[M-CO2-H]-",
    "[M-H2]-": "[M-2H]-",
    "[M-H3O2]+": "[M-2H2O+H]+",
    "[M-H3O]-": "[M-H2O-H]-",
    "[M-HO]+": "[M-H2O+H]+",
}

_POLARITY_MAP = {"+": "positive", "positive": "positive", "-": "negative", "negative": "negative"}


def canonical_adduct(adduct: str) -> str:
    """Resolve an adduct_orig alias to its canonical adduct key."""
    return ADDUCT_ALIASES.get(adduct, adduct)


def normalize_polarity(polarity):
    """Return 'positive'/'negative' regardless of whether the table used symbols or words."""
    return _POLARITY_MAP.get(polarity, polarity)


# Adducts that are multimers (dimer, trimer, etc.) - need special handling
MULTIMER_ADDUCTS = {
    "[2M+H]+", "[2M+Na]+", "[2M+NH4]+", "[2M+K]+", "[2M-H]-", 
    "[2M+Na-2H]-", "[2M+CH2O2-H]-", "[2M+C2H4O2-H]-", "[2M+Ca]2+",
    "[2M-HO]+", "[2M-H3O2]+", "[2M+Na2-H]+", "[2M+Na2-H3]+",
    "[2M+Na-O3]+", "[2M+Na-H5N]-", "[2M+Na-O2]+", "[2M+Na-H2O]+",
    "[2M-H]+", "[2M-H3]-", "[2M+Ca-H]+", "[2M+C2H4N]+",
    "[2M+H-O2]+", "[2M+Na3-H4]-", "[2M-H5O3]+",
    "[3M+Na]+", "[3M+Ca]2+", "[3M+Ca-H]+", "[3M-H]-",
    "[3M+Na-H4O2]+", "[3M+K]+", "[3M+H4N]+",
    "[4M+Ca]2+", "[5M+Ca]2+",
}

# Multiply charged monomer adducts (charge > 1) with their charge states
MULTICHARGE_ADDUCTS = {
    "[M+2H]2+": 2, "[M+3H]3+": 3, "[M+Na]2+": 2, "[M+Na2]2+": 2, "[M+Na3]3+": 3,
    "[M+HNa]2+": 2, "[M+Ca]2+": 2, "[M+Ca-H]+": 2, "[M-H2]2-": 2, "[M-2H]-": 2,
    "[M-H2O2]2+": 2, "[M+2Na-H]+": 2, "[M+K-H2]-": 2, "[M+Li-H]+": 2,
    "[M+C2H5N]2+": 2, "[M+H4N]+": 2, "[M+Na2-H]+": 2, "[Cat]2+": 2,
    "[M+H3]+": 3, "[M+H3]3+": 3,
}

# These were incorrectly listed as multiply charged; all are singly charged.
for _adduct in (
    "[M+2Na-H]+", "[M+H4N]+", "[M+Na2-H]+", "[M+Ca-H]+",
    "[M+K-H2]-", "[M+Li-H]+", "[M-2H]-",
):
    MULTICHARGE_ADDUCTS.pop(_adduct, None)


def is_multimer_adduct(adduct: str) -> bool:
    """Check if adduct represents a multimer (dimer, trimer, etc.)."""
    return canonical_adduct(adduct) in MULTIMER_ADDUCTS


def is_multicharge_adduct(adduct: str) -> bool:
    """Check if adduct represents a multiply charged monomer."""
    return canonical_adduct(adduct) in MULTICHARGE_ADDUCTS


def get_multimer_n(adduct: str) -> int:
    """Get the multimer n (2 for dimer, 3 for trimer, etc.). Returns 1 for monomer."""
    adduct = canonical_adduct(adduct)
    if adduct.startswith("[2M"):
        return 2
    elif adduct.startswith("[3M"):
        return 3
    elif adduct.startswith("[4M"):
        return 4
    elif adduct.startswith("[5M"):
        return 5
    return 1


def get_charge_state(adduct: str) -> int:
    """Get the charge state for multiply charged monomer adducts."""
    return MULTICHARGE_ADDUCTS.get(canonical_adduct(adduct), 1)


def get_adduct_offset(adduct: str) -> float:
    """Get the mass offset for an adduct string (resolves adduct_orig aliases)."""
    adduct = canonical_adduct(adduct)
    if adduct in ADDUCT_MASS_OFFSETS:
        return ADDUCT_MASS_OFFSETS[adduct]
    # Try adduct_orig style (without brackets)
    clean = adduct.strip("[]")
    if clean in ADDUCT_MASS_OFFSETS:
        return ADDUCT_MASS_OFFSETS[clean]
    # Try with brackets
    bracketed = f"[{clean}]"
    if bracketed in ADDUCT_MASS_OFFSETS:
        return ADDUCT_MASS_OFFSETS[bracketed]
    return None


def get_adduct_polarity(adduct: str) -> str:
    """Get the polarity for an adduct string, normalized to positive/negative."""
    adduct = canonical_adduct(adduct)
    if adduct in ADDUCT_POLARITY:
        return normalize_polarity(ADDUCT_POLARITY[adduct])
    clean = adduct.strip("[]")
    if clean in ADDUCT_POLARITY:
        return normalize_polarity(ADDUCT_POLARITY[clean])
    bracketed = f"[{clean}]"
    if bracketed in ADDUCT_POLARITY:
        return normalize_polarity(ADDUCT_POLARITY[bracketed])
    return None


def compute_neutral_mass(precursor_mz: float, adduct: str) -> float:
    """Compute neutral mass from precursor m/z and adduct.
    
    For monomers (singly charged): neutral_mass = precursor_mz - offset (positive) or precursor_mz + offset (negative)
    For multimers (dimer, trimer): neutral_mass = (precursor_mz - offset) / n (positive) or (precursor_mz + offset) / n (negative)
    For multiply charged monomers: neutral_mass = precursor_mz * z - offset (positive) or precursor_mz * z + offset (negative)
    """
    offset = get_adduct_offset(adduct)
    polarity = normalize_polarity(get_adduct_polarity(adduct))
    if offset is None or polarity is None:
        return None
    
    # Check for multimer first
    n = get_multimer_n(adduct)
    if n > 1:
        if polarity == "positive":
            return (precursor_mz - offset) / n
        else:
            return (precursor_mz + offset) / n
    
    # Check for multiply charged monomer
    z = get_charge_state(adduct)
    if z > 1:
        if polarity == "positive":
            return precursor_mz * z - offset
        else:
            return precursor_mz * z + offset
    
    # Regular monomer (singly charged)
    if polarity == "positive":
        return precursor_mz - offset
    else:
        return precursor_mz + offset


# Columns needed for each processing step
SPECTRUM_SUMMARY_COLUMNS = [
    "inchikey14", "normalized_smiles", "ingest_lib", "ionization_mode",
    "adduct", "adduct_orig", "precursor_mz", "precursor_error_ppm",
    "num_peaks", "base_peak_intensity", "collision_energy_orig",
    "ms2_mzs", "ms2_normalized_intensities", "molecular_formula",
    "instrument_type",
]

STRUCTURE_AGG_COLUMNS = [
    "inchikey14", "normalized_smiles", "ingest_lib", "ionization_mode",
    "adduct", "precursor_mz", "molecular_formula",
]

# Random seed for reproducibility
RANDOM_SEED = 42
