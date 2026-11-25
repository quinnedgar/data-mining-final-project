#!/usr/bin/env python3
"""Verify adduct coverage and neutral-mass correctness after the schema fixes.

Checks:
  1. Every canonical adduct and every adduct_orig variant resolves to an offset + polarity.
  2. Alias round-trip: adduct_orig resolves to the same offset/polarity as its canonical target.
  3. Formula check: neutral_mass agrees with molecular_formula exact mass per adduct.
  4. Paired pos/neg: same structure measured in positive and negative mode gives ~same neutral mass.
  5. Reliability flag is no longer degenerate.

Run from final-proj/:  ./venv/bin/python attempt1/scripts/verify_adducts.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "output" / "scripts"))
from schema import (  # noqa: E402
    ADDUCT_ALIASES, get_adduct_offset, get_adduct_polarity,
)

CACHE = ROOT / "data" / "processed" / "spectrum_summaries.parquet"
TRAIN = ROOT / "data" / "raw" / "train.parquet"

MASS = {
    "C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.9949146196,
    "S": 31.972071, "P": 30.97376163, "F": 18.99840322, "Cl": 34.96885268,
    "Br": 78.9183371, "Na": 22.98976928, "K": 38.96370649, "Si": 27.97692653,
    "B": 11.0093054, "Se": 79.9165213, "I": 126.904473,
}


def formula_mass(f):
    if not isinstance(f, str) or not f:
        return None
    total = 0.0
    for el, ct in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        if el not in MASS:
            return None
        total += MASS[el] * (int(ct) if ct else 1)
    return total if total > 0 else None


def main():
    failures = []

    print("=" * 70)
    print("1. COVERAGE (canonical adducts + adduct_orig variants)")
    print("=" * 70)
    canon, orig = set(), set()
    for batch in pq.ParquetFile(TRAIN).iter_batches(columns=["adduct", "adduct_orig"], batch_size=200_000):
        d = batch.to_pandas()
        canon.update(d["adduct"].dropna().unique())
        orig.update(d["adduct_orig"].dropna().unique())
    miss_c = [a for a in sorted(canon) if get_adduct_offset(a) is None or get_adduct_polarity(a) is None]
    miss_o = [a for a in sorted(orig) if get_adduct_offset(a) is None]
    print(f"  canonical adducts: {len(canon)}  missing: {len(miss_c)}")
    print(f"  adduct_orig values: {len(orig)}  missing after aliases: {len(miss_o)}")
    if miss_c or miss_o:
        failures.append(f"coverage: canonical missing={miss_c}, orig missing={miss_o}")

    print("\n" + "=" * 70)
    print("2. ALIAS ROUND-TRIP")
    print("=" * 70)
    bad_alias = []
    for a, t in ADDUCT_ALIASES.items():
        ok = (get_adduct_offset(a) == get_adduct_offset(t)) and (get_adduct_polarity(a) == get_adduct_polarity(t))
        if not ok:
            bad_alias.append(a)
    print(f"  aliases checked: {len(ADDUCT_ALIASES)}  mismatches: {len(bad_alias)}")
    if bad_alias:
        failures.append(f"alias mismatch: {bad_alias}")

    print("\n" + "=" * 70)
    print("3. FORMULA CHECK (neutral_mass vs exact mass from molecular_formula)")
    print("=" * 70)
    df = pq.read_table(CACHE, columns=["adduct", "neutral_mass", "molecular_formula"]).to_pandas()
    df["fm"] = df["molecular_formula"].map(formula_mass)
    df = df[df["fm"].notna() & df["neutral_mass"].notna() & (df["fm"] > 50) & (df["fm"] < 2000)]
    rows = []
    for ad, g in df.groupby("adduct", observed=True):
        ppm = (g["neutral_mass"] - g["fm"]) / g["fm"] * 1e6
        rows.append((ad, len(g), float(np.median(ppm)), float((ppm.abs() <= 10).mean())))
    rep = pd.DataFrame(rows, columns=["adduct", "n", "med_ppm", "frac_10ppm"]).sort_values("n", ascending=False)
    pd.set_option("display.width", 200)
    print(rep[rep.n >= 50].to_string(index=False, formatters={"med_ppm": "{:+.1f}".format, "frac_10ppm": "{:.3f}".format}))
    # These have internally inconsistent source labels (formula disagrees under any
    # single offset); documented as known-bad rather than fixed with a fake offset.
    KNOWN_BAD = {"[M-CH3]-", "[M-C3H6NO2]-"}
    big = rep[(rep.n >= 100) & (rep.med_ppm.abs() > 10)]
    print(f"\n  adducts with n>=100 and |median ppm|>10: {len(big)}")
    if len(big):
        print(big.to_string(index=False))
    unexplained = big[~big.adduct.isin(KNOWN_BAD)]
    if len(unexplained):
        failures.append(f"formula check: {unexplained['adduct'].tolist()}")

    print("\n" + "=" * 70)
    print("4. PAIRED POS/NEG NEUTRAL MASS")
    print("=" * 70)
    d2 = pq.read_table(CACHE, columns=["inchikey14", "adduct", "neutral_mass", "neutral_mass_reliable"]).to_pandas()
    d2 = d2[d2["neutral_mass_reliable"]]
    pos = d2[d2["adduct"].isin(["[M+H]+", "[M+Na]+", "[M+NH4]+"])].groupby("inchikey14")["neutral_mass"].median()
    neg = d2[d2["adduct"].isin(["[M-H]-", "[M+Cl]-", "[M+CH2O2-H]-"])].groupby("inchikey14")["neutral_mass"].median()
    m = pd.concat([pos.rename("p"), neg.rename("n")], axis=1).dropna()
    m = m[(m.p > 50) & (m.p < 1500)]
    diff = (m.p - m.n)
    print(f"  paired structures: {len(m)}")
    print(f"  median (pos-neg) Da: {diff.median():+.4f}   median ppm: {(diff/m.p*1e6).median():+.1f}")
    print(f"  share |diff| <= 0.01 Da: {(diff.abs() <= 0.01).mean():.3f}")
    if len(m) and abs(diff.median()) > 0.01:
        failures.append(f"paired pos/neg median diff {diff.median():.4f} Da")

    print("\n" + "=" * 70)
    print("5. RELIABILITY FLAG")
    print("=" * 70)
    rel = pq.read_table(CACHE, columns=["neutral_mass_reliable"]).to_pandas()["neutral_mass_reliable"]
    print(f"  reliable: {int(rel.sum()):,} / {len(rel):,} ({rel.mean():.1%})")
    if rel.mean() < 0.5 or rel.mean() > 0.999:
        failures.append(f"reliability degenerate: {rel.mean():.3f}")

    print("\n" + "=" * 70)
    if failures:
        print("RESULT: FAIL")
        for f in failures:
            print("  -", f)
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
