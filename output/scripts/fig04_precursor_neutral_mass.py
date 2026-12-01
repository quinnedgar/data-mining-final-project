#!/usr/bin/env python3
"""
Figure 4: Precursor m/z and neutral mass - train vs test overlays (density-normalized)
and by library
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).parent))

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.1)
palette = sns.color_palette("colorblind")

def main():
    print("Generating Figure 4: Precursor m/z & Neutral Mass")
    
    # Train data
    pf = pq.ParquetFile('/Users/quinnedgar/ntu-courses/data_mining/final-proj/data/processed/spectrum_summaries.parquet')
    train_df = pf.read().to_pandas()
    
    # Test data
    pf_test = pq.ParquetFile('/Users/quinnedgar/ntu-courses/data_mining/final-proj/data/raw/test.parquet')
    test_df = pf_test.read().to_pandas()
    
    # Filter outliers for visualization (precursor_mz > 2000)
    train_precursor = train_df[train_df['precursor_mz'] <= 2000]['precursor_mz'].values
    train_neutral = train_df[(train_df['neutral_mass'] > 0) & (train_df['neutral_mass'] <= 2000)]['neutral_mass'].values
    test_precursor = test_df['precursor_mz'].values
    test_neutral = test_df['precursor_mz'].values  # Test doesn't have neutral_mass computed yet
    
    # Compute neutral mass for test using schema
    sys.path.insert(0, '/Users/quinnedgar/ntu-courses/data_mining/final-proj/output/scripts')
    from schema import compute_neutral_mass
    test_neutral = np.array([compute_neutral_mass(row['precursor_mz'], row['adduct']) for _, row in test_df.iterrows()])
    test_neutral = test_neutral[(test_neutral > 0) & (test_neutral <= 2000)]
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Panel A: Precursor m/z density (train vs test)
    ax = axes[0, 0]
    for data, label, color in [(train_precursor, 'Train', palette[0]), (test_precursor, 'Test', palette[1])]:
        kde = gaussian_kde(data, bw_method=0.1)
        x = np.linspace(data.min(), data.max(), 500)
        ax.plot(x, kde(x), label=label, color=color, linewidth=2)
        ax.fill_between(x, kde(x), alpha=0.2, color=color)
    ax.set_xlabel('Precursor m/z')
    ax.set_ylabel('Density')
    ax.set_title('Precursor m/z Distribution (Train vs Test)')
    ax.legend()
    ax.set_xlim(0, 1500)
    ax.grid(True, alpha=0.3)
    
    # Panel B: Neutral mass density (train vs test)
    ax = axes[0, 1]
    for data, label, color in [(train_neutral, 'Train', palette[0]), (test_neutral, 'Test', palette[1])]:
        kde = gaussian_kde(data, bw_method=0.1)
        x = np.linspace(data.min(), data.max(), 500)
        ax.plot(x, kde(x), label=label, color=color, linewidth=2)
        ax.fill_between(x, kde(x), alpha=0.2, color=color)
    ax.set_xlabel('Neutral Mass (Da)')
    ax.set_ylabel('Density')
    ax.set_title('Neutral Mass Distribution (Train vs Test)')
    ax.legend()
    ax.set_xlim(0, 1500)
    ax.grid(True, alpha=0.3)
    
    # Panel C: Precursor m/z by library (violin)
    ax = axes[1, 0]
    libs = train_df['ingest_lib'].unique()
    libs = sorted(libs, key=lambda x: train_df[train_df['ingest_lib']==x]['precursor_mz'].median())
    data_by_lib = [train_df[train_df['ingest_lib']==lib]['precursor_mz'].values for lib in libs]
    data_by_lib = [d[d <= 2000] for d in data_by_lib]
    
    parts = ax.violinplot(data_by_lib, positions=range(len(libs)), showmeans=True, showmedians=True, widths=0.7)
    for pc in parts['bodies']:
        pc.set_facecolor(palette[0])
        pc.set_alpha(0.6)
    ax.set_xticks(range(len(libs)))
    ax.set_xticklabels(libs, rotation=45, ha='right')
    ax.set_ylabel('Precursor m/z')
    ax.set_title('Precursor m/z by Library (Train)')
    ax.set_ylim(0, 1500)
    ax.grid(True, axis='y', alpha=0.3)
    
    # Panel D: Neutral mass by library (violin)
    ax = axes[1, 1]
    neutral_by_lib = [train_df[(train_df['ingest_lib']==lib) & (train_df['neutral_mass']>0) & (train_df['neutral_mass']<=2000)]['neutral_mass'].values for lib in libs]
    parts = ax.violinplot(neutral_by_lib, positions=range(len(libs)), showmeans=True, showmedians=True, widths=0.7)
    for pc in parts['bodies']:
        pc.set_facecolor(palette[1])
        pc.set_alpha(0.6)
    ax.set_xticks(range(len(libs)))
    ax.set_xticklabels(libs, rotation=45, ha='right')
    ax.set_ylabel('Neutral Mass (Da)')
    ax.set_title('Neutral Mass by Library (Train)')
    ax.set_ylim(0, 1500)
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    out_dir = Path('/Users/quinnedgar/ntu-courses/data_mining/final-proj/output/figures')
    for ext in ['png', 'pdf']:
        plt.savefig(out_dir / f'fig04_precursor_neutral_mass.{ext}', dpi=300, bbox_inches='tight')
    
    plt.close()
    print("Saved fig04_precursor_neutral_mass.png/pdf")


if __name__ == '__main__':
    main()