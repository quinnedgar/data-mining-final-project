#!/usr/bin/env python3
"""
Figure 10: Structure properties (RDKit) - MW, heavy atoms, rings, stereocenters,
sp3 fraction, QED, Bertz complexity by library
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
    print("Generating Figure 10: Structure Properties")
    
    # Load structure aggregates and props
    pf_struct = pq.ParquetFile(str(PROJECT_ROOT / 'data/processed/structure_aggregates.parquet'))
    struct_df = pf_struct.read().to_pandas()
    
    pf_props = pq.ParquetFile(str(PROJECT_ROOT / 'data/processed/structure_props.parquet'))
    props_df = pf_props.read().to_pandas()
    
    # Merge
    merged = struct_df.merge(props_df, on='smiles', how='left')
    
    # Explode libraries for per-library analysis
    exploded = merged.explode('libraries')
    
    # Properties to plot
    props = [
        ('mol_weight', 'Molecular Weight (Da)'),
        ('heavy_atoms', 'Heavy Atoms'),
        ('ring_count', 'Ring Count'),
        ('stereo_centers', 'Stereocenters'),
        ('sp3_fraction', 'sp³ Fraction'),
        ('qed', 'QED'),
        ('bertz_ct', 'Bertz Complexity'),
    ]
    
    # Order libraries by median MW
    lib_order = exploded.groupby('libraries')['mol_weight'].median().sort_values().index.tolist()
    
    # Create figure
    n_props = len(props)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    for idx, (prop, title) in enumerate(props):
        ax = axes[idx]
        
        # Violin plot by library
        data_by_lib = [exploded[exploded['libraries']==lib][prop].dropna().values for lib in lib_order]
        
        parts = ax.violinplot(data_by_lib, positions=range(len(lib_order)), showmeans=True, showmedians=True, widths=0.7)
        for pc in parts['bodies']:
            pc.set_facecolor(palette[idx % len(palette)])
            pc.set_alpha(0.6)
        
        # Highlight enveda-np-examples and enveda-180
        for lib_idx, lib in enumerate(lib_order):
            if lib in ['enveda-np-examples', 'enveda-180']:
                for pc in parts['bodies']:
                    pc.set_edgecolor('red')
                    pc.set_linewidth(1.5)
        
        ax.set_xticks(range(len(lib_order)))
        ax.set_xticklabels(lib_order, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, axis='y', alpha=0.3)
    
    # Hide unused subplot
    axes[-1].axis('off')
    
    # Add legend for highlighted libraries
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='white', edgecolor='red', linewidth=1.5, label='enveda-np-examples / enveda-180'),
        Patch(facecolor=palette[0], alpha=0.6, edgecolor='black', linewidth=0.5, label='Other libraries')
    ]
    axes[-2].legend(handles=legend_elements, loc='upper right', fontsize=8)
    
    plt.tight_layout()
    
    out_dir = Path(str(PROJECT_ROOT / 'output/figures'))
    for ext in ['png', 'pdf']:
        plt.savefig(out_dir / f'fig10_structure_properties.{ext}', dpi=300, bbox_inches='tight')
    
    plt.close()
    print("Saved fig10_structure_properties.png/pdf")


if __name__ == '__main__':
    main()