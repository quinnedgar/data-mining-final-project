#!/usr/bin/env python3
"""
Figure 5: Collision energy per library (violin/box) and distinct energies per molecule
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
    print("Generating Figure 5: Collision Energy")
    
    # Train data
    pf = pq.ParquetFile(str(PROJECT_ROOT / 'data/processed/spectrum_summaries.parquet'))
    train_df = pf.read().to_pandas()
    
    # Filter valid collision energies
    ce_df = train_df[train_df['collision_energy'].notna() & (train_df['collision_energy'] >= 0)]
    
    # Panel A: CE by library (violin)
    libs = ce_df['ingest_lib'].unique()
    libs = sorted(libs, key=lambda x: ce_df[ce_df['ingest_lib']==x]['collision_energy'].median())
    ce_by_lib = [ce_df[ce_df['ingest_lib']==lib]['collision_energy'].values for lib in libs]
    
    # Panel B: Distinct CE values per structure
    # Load structure aggregates for ce_values
    pf_struct = pq.ParquetFile(str(PROJECT_ROOT / 'data/processed/structure_aggregates.parquet'))
    struct_df = pf_struct.read().to_pandas()
    
    n_ce_per_struct = struct_df['ce_values'].apply(lambda x: len(x) if isinstance(x, list) else 0)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Panel A
    parts = ax1.violinplot(ce_by_lib, positions=range(len(libs)), showmeans=True, showmedians=True, widths=0.7)
    for pc in parts['bodies']:
        pc.set_facecolor(palette[0])
        pc.set_alpha(0.6)
    ax1.set_xticks(range(len(libs)))
    ax1.set_xticklabels(libs, rotation=45, ha='right')
    ax1.set_ylabel('Collision Energy (eV)')
    ax1.set_title('Collision Energy Distribution by Library (Train)')
    ax1.grid(True, axis='y', alpha=0.3)
    
    # Panel B: Histogram of distinct CE values per structure
    ax2.hist(n_ce_per_struct, bins=range(0, n_ce_per_struct.max()+2), 
             color=palette[1], alpha=0.7, edgecolor='black', linewidth=0.3)
    ax2.axvline(n_ce_per_struct.median(), color='red', linestyle='--', linewidth=2,
                label=f'Median = {n_ce_per_struct.median():.0f}')
    ax2.set_xlabel('Number of Distinct Collision Energies per Structure')
    ax2.set_ylabel('Number of Structures')
    ax2.set_title('Distinct Collision Energies per Structure (Train)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    out_dir = Path(str(PROJECT_ROOT / 'output/figures'))
    for ext in ['png', 'pdf']:
        plt.savefig(out_dir / f'fig05_collision_energy.{ext}', dpi=300, bbox_inches='tight')
    
    plt.close()
    print("Saved fig05_collision_energy.png/pdf")


if __name__ == '__main__':
    main()