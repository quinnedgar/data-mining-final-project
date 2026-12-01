#!/usr/bin/env python3
"""
Figure 2: Spectra per molecule/structure - histogram/ECDF for train and test
with median and max annotated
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
sns.set_context("paper", font_scale=1.2)
palette = sns.color_palette("colorblind")

def main():
    print("Generating Figure 2: Spectra per Structure")
    
    # Train: from structure_aggregates
    pf = pq.ParquetFile(str(PROJECT_ROOT / 'data/processed/structure_aggregates.parquet'))
    train_df = pf.read().to_pandas()
    
    # Test: from test.parquet
    pf_test = pq.ParquetFile(str(PROJECT_ROOT / 'data/raw/test.parquet'))
    test_df = pf_test.read().to_pandas()
    test_counts = test_df.groupby('molecule_id').size().values
    
    train_counts = train_df['n_spectra'].values
    
    # Stats
    train_median = np.median(train_counts)
    train_max = np.max(train_counts)
    train_mean = np.mean(train_counts)
    test_median = np.median(test_counts)
    test_max = np.max(test_counts)
    test_mean = np.mean(test_counts)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Histogram
    max_bin = max(train_max, test_max)
    bins = np.arange(0, min(max_bin, 50) + 1, 1)
    
    ax1.hist(train_counts, bins=bins, alpha=0.6, label=f'Train (n={len(train_counts):,})', 
             color=palette[0], density=True, edgecolor='black', linewidth=0.3)
    ax1.hist(test_counts, bins=bins, alpha=0.6, label=f'Test (n={len(test_counts):,})', 
             color=palette[1], density=True, edgecolor='black', linewidth=0.3)
    
    ax1.axvline(train_median, color=palette[0], linestyle='--', linewidth=2, 
                label=f'Train median={train_median:.0f}')
    ax1.axvline(test_median, color=palette[1], linestyle='--', linewidth=2,
                label=f'Test median={test_median:.0f}')
    
    ax1.set_xlabel('Spectra per Structure / Molecule')
    ax1.set_ylabel('Density')
    ax1.set_title('Histogram: Spectra per Structure (Train) vs Molecule (Test)')
    ax1.legend()
    ax1.set_xlim(0, 50)
    ax1.grid(True, alpha=0.3)
    
    # ECDF
    def ecdf(data):
        x = np.sort(data)
        y = np.arange(1, len(x)+1) / len(x)
        return x, y
    
    x_train, y_train = ecdf(train_counts)
    x_test, y_test = ecdf(test_counts)
    
    ax2.plot(x_train, y_train, color=palette[0], label=f'Train (n={len(train_counts):,})', linewidth=2)
    ax2.plot(x_test, y_test, color=palette[1], label=f'Test (n={len(test_counts):,})', linewidth=2)
    
    ax2.axvline(train_median, color=palette[0], linestyle='--', linewidth=1)
    ax2.axvline(test_median, color=palette[1], linestyle='--', linewidth=1)
    ax2.axhline(0.5, color='gray', linestyle=':', linewidth=1)
    
    ax2.set_xlabel('Spectra per Structure / Molecule')
    ax2.set_ylabel('Cumulative Fraction')
    ax2.set_title('ECDF: Spectra per Structure (Train) vs Molecule (Test)')
    ax2.legend()
    ax2.set_xlim(0, 50)
    ax2.grid(True, alpha=0.3)
    
    # Annotations
    stats_text = (f'Train: median={train_median:.0f}, mean={train_mean:.1f}, max={train_max:,}\n'
                  f'Test:  median={test_median:.0f}, mean={test_mean:.1f}, max={test_max}')
    fig.text(0.5, 0.01, stats_text, ha='center', fontsize=11, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    
    # Save
    out_dir = Path(str(PROJECT_ROOT / 'output/figures'))
    for ext in ['png', 'pdf']:
        plt.savefig(out_dir / f'fig02_spectra_per_structure.{ext}', dpi=300, bbox_inches='tight')
    
    plt.close()
    print("Saved fig02_spectra_per_structure.png/pdf")


if __name__ == '__main__':
    main()