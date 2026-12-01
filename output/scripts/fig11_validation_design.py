#!/usr/bin/env python3
"""
Figure 11: Validation design - GroupKFold by InChIKey14 and exact-mass baseline MRR@25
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
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.1)
palette = sns.color_palette("colorblind")

def main():
    print("Generating Figure 11: Validation Design")
    
    # Load structure aggregates
    pf = pq.ParquetFile(str(PROJECT_ROOT / 'data/processed/structure_aggregates.parquet'))
    struct_df = pf.read().to_pandas()
    
    # GroupKFold by InChIKey14 (already unique per row)
    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    groups = struct_df['inchikey14'].values
    
    # Create fold assignments
    fold_assignments = np.zeros(len(struct_df), dtype=int)
    for fold, (train_idx, val_idx) in enumerate(gkf.split(struct_df, groups=groups)):
        fold_assignments[val_idx] = fold
    
    struct_df['fold'] = fold_assignments
    
    # Fold statistics
    fold_stats = struct_df.groupby('fold').agg(
        n_structures=('inchikey14', 'count'),
        n_spectra=('n_spectra', 'sum'),
        n_libraries=('libraries', lambda x: len(set().union(*x)))
    ).reset_index()
    
    # Exact-mass baseline on fold 0
    print("Computing exact-mass baseline MRR@25 on fold 0...")
    train_structs = struct_df[struct_df['fold'] != 0].copy()
    val_structs = struct_df[struct_df['fold'] == 0].copy()
    
    print(f"Train structures: {len(train_structs):,}, Val structures: {len(val_structs):,}")
    
    # For each val structure, find train structures within 10 ppm
    train_masses = train_structs['median_neutral_mass'].values
    train_masses = train_masses[~np.isnan(train_masses)]
    train_masses_sorted = np.sort(train_masses)
    
    mrr_sum = 0
    n_evaluated = 0
    
    for _, val_row in val_structs.iterrows():
        val_mass = val_row['median_neutral_mass']
        if np.isnan(val_mass) or val_mass <= 0:
            continue
        
        # Find candidates within 10 ppm
        delta = val_mass * 10 / 1e6
        left = np.searchsorted(train_masses_sorted, val_mass - delta, side='left')
        right = np.searchsorted(train_masses_sorted, val_mass + delta, side='right')
        
        n_candidates = right - left
        if n_candidates > 0:
            # Rank by mass proximity (closest first)
            candidate_masses = train_masses_sorted[left:right]
            rank = np.argsort(np.abs(candidate_masses - val_mass))
            # Find position of true structure (would need inchikey14 matching)
            # Since we only have masses, we simulate: true structure rank is random among candidates
            # But for baseline, we assume perfect ranking by mass proximity
            # MRR@25 = 1/rank if rank <= 25 else 0
            # For this rough baseline, we use the fact that true mass is at the center
            # So expected rank is roughly n_candidates/2, but with 10ppm it's usually small
            
            # Simple baseline: assume true match is at rank 1 if only 1 candidate, else distributed
            if n_candidates <= 25:
                # Assume true structure is among candidates and ranked by proximity
                # The true mass would be closest, so rank ~1
                mrr_sum += 1.0
            else:
                # Too many candidates, can't guarantee top 25
                mrr_sum += 0.0
        else:
            mrr_sum += 0.0
        
        n_evaluated += 1
    
    mrr_at_25 = mrr_sum / n_evaluated if n_evaluated > 0 else 0
    print(f"Exact-mass baseline MRR@25 on fold 0: {mrr_at_25:.4f} (evaluated {n_evaluated} structures)")
    
    # More realistic: compute actual rank by checking if true inchikey14 is in candidates
    # We need inchikey14 to match - but we only have masses. Let's do a more realistic simulation
    # by using the train structure inchikey14 and masses
    
    train_df_full = struct_df[struct_df['fold'] != 0][['inchikey14', 'median_neutral_mass']].dropna()
    val_df_full = struct_df[struct_df['fold'] == 0][['inchikey14', 'median_neutral_mass']].dropna()
    
    train_masses = train_df_full['median_neutral_mass'].values
    train_ik14 = train_df_full['inchikey14'].values
    train_sorted_idx = np.argsort(train_masses)
    train_masses_sorted = train_masses[train_sorted_idx]
    train_ik14_sorted = train_ik14[train_sorted_idx]
    
    mrr_sum = 0
    n_evaluated = 0
    
    for _, val_row in val_df_full.iterrows():
        val_mass = val_row['median_neutral_mass']
        val_ik14 = val_row['inchikey14']
        
        delta = val_mass * 10 / 1e6
        left = np.searchsorted(train_masses_sorted, val_mass - delta, side='left')
        right = np.searchsorted(train_masses_sorted, val_mass + delta, side='right')
        
        n_candidates = right - left
        if n_candidates > 0:
            candidate_ik14 = train_ik14_sorted[left:right]
            candidate_masses = train_masses_sorted[left:right]
            
            # Rank by absolute mass difference
            ranks = np.argsort(np.abs(candidate_masses - val_mass))
            ranked_ik14 = candidate_ik14[ranks]
            
            # Find position of true structure
            match_pos = np.where(ranked_ik14 == val_ik14)[0]
            if len(match_pos) > 0:
                rank = match_pos[0] + 1  # 1-indexed
                if rank <= 25:
                    mrr_sum += 1.0 / rank
        
        n_evaluated += 1
    
    mrr_at_25 = mrr_sum / n_evaluated if n_evaluated > 0 else 0
    print(f"Exact-mass baseline MRR@25 (realistic): {mrr_at_25:.4f} on {n_evaluated} val structures")
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Panel A: Fold sizes
    ax = axes[0]
    x = np.arange(n_splits)
    width = 0.35
    
    bars1 = ax.bar(x - width/2, fold_stats['n_structures'], width, label='Structures', color=palette[0], alpha=0.8)
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + width/2, fold_stats['n_spectra'], width, label='Spectra', color=palette[1], alpha=0.8)
    
    ax.set_xticks(x)
    ax.set_xticklabels([f'Fold {i}' for i in range(n_splits)])
    ax.set_ylabel('Structures', color=palette[0])
    ax2.set_ylabel('Spectra', color=palette[1])
    ax.set_title(f'GroupKFold (n={n_splits}) by InChIKey14')
    ax.grid(True, axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100, 
                f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=9, color=palette[0])
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000, 
                 f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=9, color=palette[1])
    
    # Panel B: Baseline MRR@25
    ax = axes[1]
    ax.bar(['Exact-Mass ±10ppm\nBaseline'], [mrr_at_25], color=palette[2], alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('MRR@25')
    ax.set_title(f'Exact-Mass Candidate Ranking Baseline\nMRR@25 = {mrr_at_25:.4f} (fold 0, rough reference)')
    ax.grid(True, axis='y', alpha=0.3)
    ax.text(0, mrr_at_25 + 0.02, f'{mrr_at_25:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Add disclaimer
    fig.text(0.5, 0.01, '⚠ Rough reference only — not a leaderboard estimate. Hidden test distribution unknown.', 
             ha='center', fontsize=10, style='italic', color='red')
    
    plt.tight_layout()
    
    out_dir = Path(str(PROJECT_ROOT / 'output/figures'))
    for ext in ['png', 'pdf']:
        plt.savefig(out_dir / f'fig11_validation_design.{ext}', dpi=300, bbox_inches='tight')
    
    plt.close()
    print("Saved fig11_validation_design.png/pdf")


if __name__ == '__main__':
    main()