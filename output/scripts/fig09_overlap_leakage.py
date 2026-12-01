#!/usr/bin/env python3
"""
Figure 9: Overlap and leakage checks
Panel A: Structure overlap across libraries
Panel B: Test-train spectrum deduplication
Panel C: SMILES vs InChIKey14 collapse count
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

sys.path.insert(0, str(Path(__file__).parent))

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.1)
palette = sns.color_palette("colorblind")

def main():
    print("Generating Figure 9: Overlap & Leakage Checks")
    
    # Load structure aggregates
    pf = pq.ParquetFile('/Users/quinnedgar/ntu-courses/data_mining/final-proj/data/processed/structure_aggregates.parquet')
    struct_df = pf.read().to_pandas()
    
    # Panel A: Structure overlap matrix
    libs = sorted(struct_df.explode('libraries')['libraries'].unique())
    n_libs = len(libs)
    
    lib_to_structs = {}
    for lib in libs:
        lib_structs = set(struct_df[struct_df['libraries'].apply(lambda x: lib in x)]['inchikey14'])
        lib_to_structs[lib] = lib_structs
    
    overlap_matrix = np.zeros((n_libs, n_libs), dtype=int)
    for i, lib1 in enumerate(libs):
        for j, lib2 in enumerate(libs):
            if i == j:
                overlap_matrix[i, j] = len(lib_to_structs[lib1])
            else:
                overlap_matrix[i, j] = len(lib_to_structs[lib1] & lib_to_structs[lib2])
    
    # Panel B: Test-train spectrum deduplication
    pf_spec = pq.ParquetFile('/Users/quinnedgar/ntu-courses/data_mining/final-proj/data/processed/spectrum_summaries.parquet')
    spec_df = pf_spec.read().to_pandas()
    
    train_hashes = set()
    for _, row in spec_df.iterrows():
        h = hash((round(row['precursor_mz'], 2), row['adduct'], row['inchikey14']))
        train_hashes.add(h)
    
    pf_test = pq.ParquetFile('/Users/quinnedgar/ntu-courses/data_mining/final-proj/data/raw/test.parquet')
    test_df = pf_test.read().to_pandas()
    
    test_duplicates = 0
    for _, row in test_df.iterrows():
        mzs = np.asarray(row['ms2_mzs'])
        intens = np.asarray(row['ms2_normalized_intensities'])
        if len(mzs) > 0 and len(intens) > 0:
            top20_idx = np.argsort(intens)[-20:]
            top20_mzs = tuple(np.round(mzs[top20_idx], 2))
            h = hash((round(row['precursor_mz'], 2), row['adduct'], top20_mzs))
        else:
            h = hash((round(row['precursor_mz'], 2), row['adduct']))
        if h in train_hashes:
            test_duplicates += 1
    
    # Panel C: SMILES -> InChIKey14 collapse (count InChIKey14 with >1 SMILES)
    pf_raw = pq.ParquetFile('/Users/quinnedgar/ntu-courses/data_mining/final-proj/data/raw/train.parquet')
    
    ik14_to_smiles = {}
    for batch in pf_raw.iter_batches(columns=['normalized_smiles', 'inchikey14'], batch_size=100000):
        df = batch.to_pandas()
        for _, row in df.iterrows():
            ik14 = row['inchikey14']
            smi = row['normalized_smiles']
            if ik14 not in ik14_to_smiles:
                ik14_to_smiles[ik14] = set()
            ik14_to_smiles[ik14].add(smi)
    
    n_ik14 = len(ik14_to_smiles)
    n_smiles_total = len(set().union(*ik14_to_smiles.values()))
    n_collapsed_ik14 = sum(1 for v in ik14_to_smiles.values() if len(v) > 1)
    n_extra_smiles = sum(len(v) - 1 for v in ik14_to_smiles.values() if len(v) > 1)
    
    print(f"Unique InChIKey14: {n_ik14}, Unique SMILES: {n_smiles_total}")
    print(f"InChIKey14 with >1 SMILES: {n_collapsed_ik14} (extra SMILES: {n_extra_smiles})")
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Panel A
    ax = axes[0]
    im = ax.imshow(overlap_matrix, cmap='Blues', aspect='auto')
    ax.set_xticks(range(n_libs))
    ax.set_xticklabels(libs, rotation=45, ha='right')
    ax.set_yticks(range(n_libs))
    ax.set_yticklabels(libs)
    ax.set_title('Structure Overlap Between Libraries\n(diagonal = total structures in library)')
    
    for i in range(n_libs):
        for j in range(n_libs):
            text_color = 'white' if overlap_matrix[i, j] > overlap_matrix.max() * 0.6 else 'black'
            ax.text(j, i, f'{overlap_matrix[i, j]:,}', ha='center', va='center', 
                    color=text_color, fontsize=8)
    
    plt.colorbar(im, ax=ax, label='Shared Structures')
    
    # Panel B
    ax = axes[1]
    ax.bar(['Unique Test\nSpectra', 'Duplicates\nin Train'], 
           [len(test_df) - test_duplicates, test_duplicates],
           color=[palette[0], palette[3]], alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Number of Spectra')
    ax.set_title(f'Test-Train Spectrum Overlap\n({test_duplicates} test spectra match train)')
    ax.grid(True, axis='y', alpha=0.3)
    
    # Panel C
    ax = axes[2]
    categories = ['Unique\nInChIKey14', 'Unique\nSMILES', 'Collapsed\nInChIKey14', 'Extra\nSMILES']
    values = [n_ik14, n_smiles_total, n_collapsed_ik14, n_extra_smiles]
    colors = [palette[0], palette[1], palette[2], palette[3]]
    
    bars = ax.bar(categories, values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Count')
    ax.set_title('SMILES → InChIKey14 Collapse')
    ax.grid(True, axis='y', alpha=0.3)
    
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500, 
                f'{val:,}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    out_dir = Path('/Users/quinnedgar/ntu-courses/data_mining/final-proj/output/figures')
    for ext in ['png', 'pdf']:
        plt.savefig(out_dir / f'fig09_overlap_leakage.{ext}', dpi=300, bbox_inches='tight')
    
    plt.close()
    print("Saved fig09_overlap_leakage.png/pdf")


if __name__ == '__main__':
    main()
