#!/usr/bin/env python3
"""
Figure 1: Library Composition - spectra and unique structures per library (log y)
Train vs test counts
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
    print("Generating Figure 1: Library Composition")
    
    # Load structure aggregates
    pf = pq.ParquetFile(str(PROJECT_ROOT / 'data/processed/structure_aggregates.parquet'))
    df = pf.read().to_pandas()
    
    # Explode libraries to count per library
    lib_spectra = {}
    lib_structures = {}
    
    for _, row in df.iterrows():
        for lib in row['libraries']:
            lib_spectra[lib] = lib_spectra.get(lib, 0) + row['n_spectra']
            lib_structures[lib] = lib_structures.get(lib, 0) + 1
    
    libs = sorted(lib_spectra.keys(), key=lambda x: lib_spectra[x], reverse=True)
    
    # Test data
    pf_test = pq.ParquetFile(str(PROJECT_ROOT / 'data/raw/test.parquet'))
    test_df = pf_test.read().to_pandas()
    test_molecules = test_df['molecule_id'].nunique()
    test_spectra = len(test_df)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Spectra count (log y)
    spectra_counts = [lib_spectra[lib] for lib in libs]
    bars1 = ax1.bar(range(len(libs)), spectra_counts, color=palette[0], alpha=0.8, edgecolor='black', linewidth=0.5)
    ax1.set_yscale('log')
    ax1.set_xticks(range(len(libs)))
    ax1.set_xticklabels(libs, rotation=45, ha='right')
    ax1.set_ylabel('Number of Spectra (log scale)')
    ax1.set_title('Training Spectra per Source Library')
    ax1.grid(True, axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, count) in enumerate(zip(bars1, spectra_counts)):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1, 
                f'{count:,}', ha='center', va='bottom', fontsize=9)
    
    # Unique structures
    struct_counts = [lib_structures[lib] for lib in libs]
    bars2 = ax2.bar(range(len(libs)), struct_counts, color=palette[1], alpha=0.8, edgecolor='black', linewidth=0.5)
    ax2.set_yscale('log')
    ax2.set_xticks(range(len(libs)))
    ax2.set_xticklabels(libs, rotation=45, ha='right')
    ax2.set_ylabel('Unique Structures (log scale)')
    ax2.set_title('Unique Structures per Source Library')
    ax2.grid(True, axis='y', alpha=0.3)
    
    for i, (bar, count) in enumerate(zip(bars2, struct_counts)):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1,
                f'{count:,}', ha='center', va='bottom', fontsize=9)
    
    # Add train vs test annotation
    fig.suptitle(f'Train: {sum(spectra_counts):,} spectra, {sum(struct_counts):,} structures  |  Test: {test_spectra} spectra, {test_molecules} molecules', 
                 fontsize=12, y=1.02)
    
    plt.tight_layout()
    
    # Save
    out_dir = Path(str(PROJECT_ROOT / 'output/figures'))
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for ext in ['png', 'pdf']:
        plt.savefig(out_dir / f'fig01_library_composition.{ext}', dpi=300, bbox_inches='tight')
    
    plt.close()
    print("Saved fig01_library_composition.png/pdf")


if __name__ == '__main__':
    main()