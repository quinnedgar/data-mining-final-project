#!/usr/bin/env python3
"""
Figure 8: Fragment statistics - top 1Da bins, top neutral losses, heatmap vs CE
Sample: 200k spectra (simple random sample from raw data for speed)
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
    print("Generating Figure 8: Fragment Statistics")
    
    pf = pq.ParquetFile(str(PROJECT_ROOT / 'data/raw/train.parquet'))
    total_rows = pf.metadata.num_rows
    
    # Simple random sample: pick 200k random row indices
    np.random.seed(42)
    sample_indices = set(np.random.choice(total_rows, size=200000, replace=False))
    
    # Read and collect sample
    print("Collecting random sample...")
    sample_data = []
    row_idx = 0
    
    for batch in pf.iter_batches(columns=['ingest_lib', 'collision_energy_orig', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz'], batch_size=100000):
        df = batch.to_pandas()
        n = len(df)
        batch_indices = set(range(row_idx, row_idx + n)) & sample_indices
        
        if batch_indices:
            local_indices = [i - row_idx for i in sorted(batch_indices)]
            sub = df.iloc[local_indices]
            
            for _, row in sub.iterrows():
                ce_str = row['collision_energy_orig']
                ce = -1
                if pd.notna(ce_str):
                    try:
                        ce = float(str(ce_str).split(',')[0])
                    except:
                        pass
                
                sample_data.append({
                    'ms2_mzs': row['ms2_mzs'],
                    'ms2_normalized_intensities': row['ms2_normalized_intensities'],
                    'precursor_mz': row['precursor_mz'],
                    'ce': ce
                })
        
        row_idx += n
        if len(sample_data) >= 200000:
            break
    
    sample_df = pd.DataFrame(sample_data)
    print(f"Collected {len(sample_df):,} spectra")
    
    # Extract fragment data
    print("Extracting fragments...")
    all_fragments = []
    all_losses = []
    fragment_ce = []
    
    for _, row in sample_df.iterrows():
        mzs = np.asarray(row['ms2_mzs'])
        intens = np.asarray(row['ms2_normalized_intensities'])
        pmz = row['precursor_mz']
        ce = row['ce']
        
        if len(mzs) == 0 or len(intens) == 0:
            continue
        
        bins = np.floor(mzs).astype(int)
        for b, i in zip(bins, intens):
            all_fragments.append(b)
            fragment_ce.append(ce if ce >= 0 else -1)
        
        losses = pmz - mzs
        for l, i in zip(losses, intens):
            all_losses.append(l)
    
    all_fragments = np.array(all_fragments)
    all_losses = np.array(all_losses)
    fragment_ce = np.array(fragment_ce)
    
    print(f"Total fragments: {len(all_fragments):,}")
    print(f"Total losses: {len(all_losses):,}")
    
    # Top 20 fragment bins
    frag_counts = pd.Series(all_fragments).value_counts().head(20)
    
    # Top 20 neutral losses (round to 0.01)
    loss_rounded = np.round(all_losses, 2)
    loss_counts = pd.Series(loss_rounded).value_counts().head(20)
    
    # Known losses
    known_losses = {
        'H₂O': 18.011, 'NH₃': 17.027, 'CO': 27.995, 'CO₂': 43.990,
        'CH₃': 15.023, 'H': 1.008, 'OH': 17.003, 'HCOOH': 46.005
    }
    
    # Create figure
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.2], hspace=0.3, wspace=0.3)
    
    # Panel A
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.barh(range(len(frag_counts)-1, -1, -1), frag_counts.values[::-1], 
             color=palette[0], alpha=0.8, edgecolor='black', linewidth=0.3)
    ax1.set_yticks(range(len(frag_counts)))
    ax1.set_yticklabels([f'{int(v)} Da' for v in frag_counts.index[::-1]])
    ax1.set_xlabel('Frequency')
    ax1.set_title('Top 20 Most Frequent 1-Da Fragment Bins')
    ax1.invert_yaxis()
    ax1.grid(True, axis='x', alpha=0.3)
    
    # Panel B
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.barh(range(len(loss_counts)-1, -1, -1), loss_counts.values[::-1],
             color=palette[1], alpha=0.8, edgecolor='black', linewidth=0.3)
    ax2.set_yticks(range(len(loss_counts)))
    labels = []
    for v in loss_counts.index[::-1]:
        label = f'{v:.2f} Da'
        for name, mass in known_losses.items():
            if abs(v - mass) < 0.02:
                label += f' ({name})'
                break
        labels.append(label)
    ax2.set_yticklabels(labels)
    ax2.set_xlabel('Frequency')
    ax2.set_title('Top 20 Most Frequent Neutral Losses (Da)')
    ax2.invert_yaxis()
    ax2.grid(True, axis='x', alpha=0.3)
    
    # Panel C: Heatmap
    ax3 = fig.add_subplot(gs[1, :])
    
    frag_df = pd.DataFrame({'bin': all_fragments, 'ce': fragment_ce})
    frag_df = frag_df[frag_df['ce'] >= 0]
    frag_df['ce_bin'] = pd.cut(frag_df['ce'], bins=[-1, 10, 20, 30, 40, 50, 60, 100], 
                                labels=['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60+'])
    
    top30_bins = frag_df['bin'].value_counts().head(30).index.tolist()
    frag_top = frag_df[frag_df['bin'].isin(top30_bins)]
    
    pivot = frag_top.groupby(['bin', 'ce_bin'], observed=False).size().unstack(fill_value=0)
    pivot = pivot.loc[top30_bins[::-1]]
    pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100
    
    im = ax3.imshow(pivot_pct.values, aspect='auto', cmap='viridis', interpolation='nearest')
    ax3.set_yticks(range(len(pivot_pct.index)))
    ax3.set_yticklabels([f'{int(b)} Da' for b in pivot_pct.index])
    ax3.set_xticks(range(len(pivot_pct.columns)))
    ax3.set_xticklabels(pivot_pct.columns)
    ax3.set_xlabel('Collision Energy (eV)')
    ax3.set_title('Fragment Bin Frequency (%) vs Collision Energy (Top 30 Bins)')
    plt.colorbar(im, ax=ax3, label='Frequency (%)')
    
    # Panel D
    ax4 = fig.add_subplot(gs[2, 0])
    mask = (all_losses >= 0) & (all_losses <= 100)
    ax4.hist(all_losses[mask], bins=200, color=palette[2], alpha=0.7, edgecolor='black', linewidth=0.2)
    for name, mass in known_losses.items():
        if mass <= 100:
            ax4.axvline(mass, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax4.text(mass, ax4.get_ylim()[1]*0.9, name, rotation=90, ha='right', va='top', fontsize=8, color='red')
    ax4.set_xlabel('Neutral Loss (Da)')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Neutral Loss Distribution (0-100 Da) with Known Losses')
    ax4.grid(True, alpha=0.3)
    
    # Panel E
    ax5 = fig.add_subplot(gs[2, 1])
    mask = (all_losses > 100) & (all_losses <= 500)
    ax5.hist(all_losses[mask], bins=200, color=palette[3], alpha=0.7, edgecolor='black', linewidth=0.2)
    ax5.set_xlabel('Neutral Loss (Da)')
    ax5.set_ylabel('Frequency')
    ax5.set_title('Neutral Loss Distribution (100-500 Da)')
    ax5.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    out_dir = Path(str(PROJECT_ROOT / 'output/figures'))
    for ext in ['png', 'pdf']:
        plt.savefig(out_dir / f'fig08_fragment_statistics.{ext}', dpi=300, bbox_inches='tight')
    
    plt.close()
    print("Saved fig08_fragment_statistics.png/pdf")


if __name__ == '__main__':
    main()
