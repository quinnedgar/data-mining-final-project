#!/usr/bin/env python3
"""
Figure 3: Ion mode and adduct mix - counts of positive/negative and top adducts by library
"""
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # repo root (final-proj/)
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.1)
palette = sns.color_palette("colorblind")

def main():
    print("Generating Figure 3: Ion Mode & Adduct Mix")
    
    # Load spectrum summaries
    pf = pq.ParquetFile(str(PROJECT_ROOT / 'data/processed/spectrum_summaries.parquet'))
    df = pf.read().to_pandas()
    
    # Panel A: Ionization mode by library
    mode_lib = df.groupby(['ingest_lib', 'ionization_mode']).size().unstack(fill_value=0)
    mode_lib = mode_lib.loc[mode_lib.sum(axis=1).sort_values(ascending=False).index]
    
    # Panel B: Top adducts by library (normalized %)
    adduct_lib = df.groupby(['ingest_lib', 'adduct']).size().unstack(fill_value=0)
    # Get top 8 adducts overall
    top_adducts = df['adduct'].value_counts().head(8).index.tolist()
    adduct_lib = adduct_lib[top_adducts].fillna(0)
    # Normalize to %
    adduct_pct = adduct_lib.div(adduct_lib.sum(axis=1), axis=0) * 100
    adduct_pct = adduct_pct.loc[mode_lib.index]  # Same order
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 14))
    
    # Panel A: Stacked bar for ionization mode
    mode_lib.plot(kind='bar', stacked=True, ax=ax1, color=[palette[0], palette[1]], edgecolor='black', linewidth=0.3)
    ax1.set_ylabel('Number of Spectra')
    ax1.set_title('Ionization Mode by Source Library')
    ax1.legend(title='Ionization Mode')
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right')
    ax1.grid(True, axis='y', alpha=0.3)
    
    # Panel B: Top adducts % by library
    adduct_pct.plot(kind='bar', stacked=True, ax=ax2, colormap='tab20', edgecolor='black', linewidth=0.2)
    ax2.set_ylabel('Percentage of Spectra (%)')
    ax2.set_title('Top 8 Adducts by Source Library (normalized)')
    ax2.legend(title='Adduct', bbox_to_anchor=(1.02, 1), loc='upper left')
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
    ax2.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    out_dir = Path(str(PROJECT_ROOT / 'output/figures'))
    for ext in ['png', 'pdf']:
        plt.savefig(out_dir / f'fig03_ionmode_adduct.{ext}', dpi=300, bbox_inches='tight')
    
    plt.close()
    print("Saved fig03_ionmode_adduct.png/pdf")


if __name__ == '__main__':
    main()