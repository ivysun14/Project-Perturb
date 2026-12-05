"""Describe original Wilcoxon ground-truth label changes across p and effect-size cutoffs."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from threshold_common import DATA, ROOT, DATASETS, DEFINITIONS, labels, original_path
sys.path.insert(0, str(ROOT.parent))
from de_config import set_style

P_GRID = [0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]
FC_GRID = np.round(np.arange(0, 1.001, 0.05), 2).tolist()
COLORS = ['#737373', '#D55E00', '#0072B2']
CLASS_NAMES = ['Non-DE', 'Up', 'Down']


def composition(padj, fold_change, alpha, minimum_fc):
    classified = labels(padj, fold_change, alpha, minimum_fc)
    counts = np.bincount(classified, minlength=3)
    total = len(classified)
    de = int(counts[1] + counts[2])
    return dict(alpha=alpha, minimum_abs_log2fc=minimum_fc, n_pairs=total,
                n_non_de=int(counts[0]), n_up=int(counts[1]), n_down=int(counts[2]),
                proportion_non_de=float(counts[0] / total), proportion_up=float(counts[1] / total),
                proportion_down=float(counts[2] / total), proportion_de=de / total,
                up_fraction_among_de=float(counts[1] / de) if de else np.nan,
                down_fraction_among_de=float(counts[2] / de) if de else np.nan)


def analyze_dataset(dataset, data_dir):
    source = original_path(dataset, data_dir)
    frame = pl.scan_csv(source).select('p_value', 'log2FC', 'label').collect()
    p, fc = frame['p_value'].to_numpy(), frame['log2FC'].to_numpy()
    rows = []
    for alpha in P_GRID:
        rows.append(dict(dataset=dataset, sweep='adjusted_p', **composition(p, fc, alpha, 0.0)))
    for cutoff in FC_GRID:
        rows.append(dict(dataset=dataset, sweep='effect_size', **composition(p, fc, 0.05, cutoff)))
    definitions = [dict(dataset=dataset, definition=name, **composition(p, fc, rule.alpha, rule.minimum_fc))
                   for name, rule in DEFINITIONS.items()]
    baseline = labels(p, fc, 0.01, 0.0)
    mismatch = baseline != frame['label'].to_numpy()
    report = dict(source=str(source), n_pairs=len(p), adjusted_p_column='p_value',
                  finite_statistics=True, baseline_label_mismatches=int(mismatch.sum()),
                  mismatches_at_exact_p_0_01=int((mismatch & (p == 0.01)).sum()),
                  preliminary_scope='all original perturbation-gene pairs; no cross evaluation filtering')
    print(f'{DATASETS[dataset]}: {len(p):,} pairs; baseline label mismatches={mismatch.sum()}', flush=True)
    return rows, definitions, report


def plot_composition(frame, destination):
    set_style()
    fig, axes = plt.subplots(2, 4, figsize=(28, 14), sharey=True)
    for column, dataset in enumerate(DATASETS):
        for row, sweep in enumerate(['adjusted_p', 'effect_size']):
            ax = axes[row, column]
            group = frame[(frame.dataset == dataset) & (frame.sweep == sweep)]
            x = group.alpha if row == 0 else group.minimum_abs_log2fc
            for name, color, metric in zip(CLASS_NAMES, COLORS, ['proportion_non_de', 'proportion_up', 'proportion_down']):
                ax.plot(x, group[metric] * 100, label=name, color=color, linewidth=3, marker='o')
            for value in ([0.01, 0.05, 0.10] if row == 0 else [0.25]):
                ax.axvline(value, linestyle=':', color='#555555', linewidth=1.5)
            ax.set_title(f'{DATASETS[dataset]}\n' + ('No effect-size cutoff' if row == 0 else 'Adjusted p < 0.05'))
            ax.set_xlabel('Adjusted-p cutoff (strict <)' if row == 0 else 'Minimum |log2FC| (inclusive ≥)')
            ax.set_xticks([0.01, 0.05, 0.10] if row == 0 else [0, 0.25, 0.50, 0.75, 1.0])
            ax.set_ylim(0, 100)
            ax.grid(alpha=0.25)
            if column == 0:
                ax.set_ylabel('Proportion of all pairs (%)')
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontweight('bold')
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.95))
    fig.suptitle('Wilcoxon ground-truth class composition under alternative DE thresholds', fontsize=24, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    destination.mkdir(parents=True, exist_ok=True)
    for suffix in ['pdf', 'png']:
        fig.savefig(destination / f'step01_label_composition.{suffix}', dpi=400, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    args = parser.parse_args()
    rows, definitions, reports = [], [], {}
    for dataset in DATASETS:
        a, b, report = analyze_dataset(dataset, args.data_dir)
        rows.extend(a)
        definitions.extend(b)
        reports[dataset] = report
    destination = ROOT / 'results'
    destination.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(destination / 'threshold_sweeps.csv', index=False)
    pd.DataFrame(definitions).to_csv(destination / 'definition_summary.csv', index=False)
    (destination / 'input_audit.json').write_text(json.dumps(reports, indent=2) + '\n')
    plot_composition(frame, ROOT / 'figures')


if __name__ == '__main__':
    main()
