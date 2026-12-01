#!/usr/bin/env python3
"""
Figure 7: Mass-window ambiguity - for ALL unique structures, count competitors 
within +/-8.5 ppm and +/-20 ppm of neutral mass. Plot distribution and cumulative.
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
    print("Generating Figure 7: Mass-Window Ambiguity (ALL structures)")
    
    pf = pq.ParquetFile(str(PROJECT_ROOT / 'data/processed/structure_aggregates.parquet'))
    df = pf.read().to_pandas()
    
    masses = df['median_neutral_mass'].dropna().values
    masses = masses[masses > 0]
    masses = np.sort(masses)
    
    print(f"Structures with valid neutral mass: {len(masses):,}")
    
    ppm_windows = [8.5, 20.0]
    results = {}
    
    for ppm in ppm_windows:
        print(f"  Computing +/-{ppm} ppm neighbors...")
        n_competitors = np.zeros(len(masses), dtype=int)
        
        for i, m in enumerate(masses):
            if i % 50000 == 0:
                print(f"    {i:,}/{len(masses):,}")
            delta = m * ppm / 1e6
            lo = m - delta
            hi = m + delta
            left = np.searchsorted(masses, lo, side='left')
            right = np.searchsorted(masses, hi, side='right')
            n_competitors[i] = right - left - 1
        
        results[ppm] = n_competitors
        print(f"    Done. Max competitors: {n_competitors.max()}, Median: {np.median(n_competitors)}")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    for idx, ppm in enumerate(ppm_windows):
        n_comp = results[ppm]
        max_comp = min(n_comp.max(), 50)
        
        # Panel A: Distribution (log y)
        ax = axes[0, idx]
        bins = np.arange(-0.5, max_comp + 1.5, 1)
        ax.hist(n_comp[n_comp <= max_comp], bins=bins, 
                color=palette[idx], alpha=0.7, edgecolor='black', linewidth=0.3)
        ax.set_yscale('log')
        ax.set_xlabel(f'Number of Competitors within ±{ppm} ppm')
        ax.set_ylabel('Number of Structures (log scale)')
        ax.set_title(f'Competitor Count Distribution (±{ppm} ppm)')
        ax.grid(True, alpha=0.3)
        
        ax.text(0.98, 0.98, f'Median: {np.median(n_comp):.0f}\nMax: {n_comp.max():,}\n>10: {(n_comp>10).sum():,}', 
                transform=ax.transAxes, ha='right', va='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Panel B: Cumulative
        ax = axes[1, idx]
        max_k = min(n_comp.max(), 50)
        ks = np.arange(0, max_k + 1)
        cumfrac = np.array([(n_comp <= k).mean() for k in ks])
        
        ax.plot(ks, cumfrac, color=palette[idx], linewidth=2, marker='o', markersize=3)
        ax.set_xlabel(f'Maximum Competitors (k)')
        ax.set_ylabel('Fraction of Structures with ≤k Competitors')
        ax.set_title(f'Cumulative: Structures with ≤k Competitors (±{ppm} ppm)')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, max_k)
        
        for frac in [0.5, 0.75, 0.9, 0.95]:
            # Find smallest k where cumfrac >= frac
            k_at_frac = ks[cumfrac >= frac][0] if np.any(cumfrac >= frac) else max_k
            ax.axhline(frac, color='gray', linestyle=':', alpha=0.5)
            ax.text(max_k * 0.95, frac, f'{frac:.0%} at k={k_at_frac}', 
                    ha='right', va='bottom', fontsize=8)
    
    fig.text(0.5, 0.01, 'Note: COCONUT candidate pool not available; using all training structures as candidate pool.\nThis likely understates real ambiguity since hidden test may contain novel structures.', 
             ha='center', fontsize=10, style='italic')
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    
    out_dir = Path(str(PROJECT_ROOT / 'output/figures'))
    for ext in ['png', 'pdf']:
        plt.savefig(out_dir / f'fig07_mass_window_ambiguity.{ext}', dpi=300, bbox_inches='tight')
    
    plt.close()
    print("Saved fig07_mass_window_ambiguity.png/pdf")


if __name__ == '__main__':
    main()
