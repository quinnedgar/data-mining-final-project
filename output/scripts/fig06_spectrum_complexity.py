#!/usr/bin/env python3
"""
Figure 6: Spectrum complexity - peaks per spectrum, top5 intensity fraction, 
precursor peak presence, by library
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
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).parent))

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.1)
palette = sns.color_palette("colorblind")

def main():
    print("Generating Figure 6: Spectrum Complexity")
    
    pf = pq.ParquetFile(str(PROJECT_ROOT / 'data/processed/spectrum_summaries.parquet'))
    train_df = pf.read().to_pandas()
    
    pf_test = pq.ParquetFile(str(PROJECT_ROOT / 'data/raw/test.parquet'))
    test_df = pf_test.read().to_pandas()
    
    # Compute test metrics
    test_metrics = []
    for _, row in test_df.iterrows():
        mzs = np.asarray(row['ms2_mzs'])
        intens = np.asarray(row['ms2_normalized_intensities'])
        pmz = row['precursor_mz']
        
        num_peaks = len(mzs)
        top5_frac = 1.0 if len(intens) <= 5 else np.sort(intens)[-5:].sum() / intens.sum() if intens.sum() > 0 else np.nan
        precursor_present = np.any(np.abs(mzs - pmz) <= 0.5) if len(mzs) > 0 else False
        
        test_metrics.append({
            'num_peaks': num_peaks,
            'top5_intensity_frac': top5_frac,
            'precursor_peak_present': precursor_present
        })
    test_metrics = pd.DataFrame(test_metrics)
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Numeric metrics
    numeric_metrics = [
        ('num_peaks', 'Number of Peaks'),
        ('top5_intensity_frac', 'Top-5 Intensity Fraction'),
    ]
    
    for i, (metric, title) in enumerate(numeric_metrics):
        # Top row: boxplot by library
        ax = axes[0, i]
        libs = sorted(train_df['ingest_lib'].unique(), 
                      key=lambda x: train_df[train_df['ingest_lib']==x][metric].median())
        
        train_data = [train_df[train_df['ingest_lib']==lib][metric].dropna().values for lib in libs]
        
        bp = ax.boxplot(train_data, positions=range(len(libs)), widths=0.6, patch_artist=True,
                        showfliers=False, medianprops=dict(color='black', linewidth=1.5))
        for patch in bp['boxes']:
            patch.set_facecolor(palette[0])
            patch.set_alpha(0.6)
        
        # Test overlay
        test_vals = test_metrics[metric].dropna().values
        if len(test_vals) > 0:
            ax.scatter([len(libs) - 0.5] * len(test_vals), test_vals, 
                       color=palette[3], alpha=0.5, s=10, label='Test', zorder=5)
        
        ax.set_xticks(range(len(libs)))
        ax.set_xticklabels(libs, rotation=45, ha='right')
        ax.set_ylabel(title)
        ax.set_title(f'{title} by Library (Train)')
        ax.grid(True, axis='y', alpha=0.3)
        if i == 0:
            ax.legend()
        
        # Bottom row: density overlay
        ax = axes[1, i]
        train_vals = train_df[metric].dropna().values
        test_vals = test_metrics[metric].dropna().values
        
        for data, label, color in [(train_vals, f'Train (n={len(train_vals):,})', palette[0]), 
                                    (test_vals, f'Test (n={len(test_vals):,})', palette[1])]:
            if len(data) > 1:
                kde = gaussian_kde(data, bw_method=0.2)
                x = np.linspace(data.min(), data.max(), 300)
                ax.plot(x, kde(x), label=label, color=color, linewidth=2)
                ax.fill_between(x, kde(x), alpha=0.2, color=color)
        
        ax.set_xlabel(title)
        ax.set_ylabel('Density')
        ax.set_title(f'{title} Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Boolean metric: precursor_peak_present
    ax_top = axes[0, 2]
    ax_bot = axes[1, 2]
    
    # Top: percentage by library
    libs = sorted(train_df['ingest_lib'].unique(),
                  key=lambda x: train_df[train_df['ingest_lib']==x]['precursor_peak_present'].mean())
    
    train_pcts = [train_df[train_df['ingest_lib']==lib]['precursor_peak_present'].mean() * 100 for lib in libs]
    test_pct = test_metrics['precursor_peak_present'].mean() * 100
    
    bars = ax_top.bar(range(len(libs)), train_pcts, color=palette[0], alpha=0.7, edgecolor='black', linewidth=0.3)
    ax_top.axhline(test_pct, color=palette[1], linestyle='--', linewidth=2, label=f'Test ({test_pct:.1f}%)')
    ax_top.set_xticks(range(len(libs)))
    ax_top.set_xticklabels(libs, rotation=45, ha='right')
    ax_top.set_ylabel('% with Precursor Peak')
    ax_top.set_title('Precursor Peak Presence by Library (Train)')
    ax_top.legend()
    ax_top.grid(True, axis='y', alpha=0.3)
    
    # Bottom: Train vs Test bar
    train_overall = train_df['precursor_peak_present'].mean() * 100
    bars = ax_bot.bar(['Train', 'Test'], [train_overall, test_pct], color=[palette[0], palette[1]], alpha=0.7)
    ax_bot.set_ylabel('% with Precursor Peak')
    ax_bot.set_title('Precursor Peak Presence: Train vs Test')
    ax_bot.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    out_dir = Path(str(PROJECT_ROOT / 'output/figures'))
    for ext in ['png', 'pdf']:
        plt.savefig(out_dir / f'fig06_spectrum_complexity.{ext}', dpi=300, bbox_inches='tight')
    
    plt.close()
    print("Saved fig06_spectrum_complexity.png/pdf")


if __name__ == '__main__':
    main()
