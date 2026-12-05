"""Collect completed metric CSVs and compare model rankings with split1 baseline (tau-b).

Reads metric CSVs and cohort records only; never trains, calls DE, or opens predictions.
"""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from threshold_common import DATA, ROOT, DATASETS, NONDL, DL, DEFINITIONS, NEW_DEFINITIONS, result_dir, native_metric_path

CLASS_METRICS = ['accuracy', 'balanced_accuracy', 'precision_macro', 'recall_macro', 'f1_macro'] + [
    f'{metric}_class_{index}' for index in range(3) for metric in ['precision', 'recall', 'f1']]
CURVE_METRICS = [f'{metric}_{comparison}' for comparison in ['up', 'down', 'de', 'dir']
                 for metric in ['pr_auc', 'auroc']] + ['pr_auc_de_macro']
PROBABILITY_METRICS = [f'auroc_ovr_class_{index}' for index in range(3)] + ['auroc_ovr_macro']
OVERLAP_METRICS = ['de_overlap_N', 'de_overlap_50']
RANK_METRICS = CLASS_METRICS + CURVE_METRICS + PROBABILITY_METRICS + OVERLAP_METRICS
ROSTERS = {'within': [*NONDL.values(), 'Scouter'], 'cross': [*NONDL.values(), 'TranScouter', 'STATE_zero_shot']}


def model_tasks():
    return [(model, task) for model in NONDL for task in ['within', 'cross']] + list(DL.items())


def collect(data_dir=DATA):
    rows, cohorts, missing = [], {}, []
    for definition in DEFINITIONS:
        for model, task in model_tasks():
            for dataset in DATASETS:
                directory = result_dir(definition, model, task, data_dir)
                metric_path = native_metric_path(definition, model, task, dataset, data_dir) \
                    if model in NONDL and definition != 'baseline' else directory / f'{dataset}_metrics_combined.csv'
                cohort_path = directory / f'{dataset}_cohort.json'
                if not metric_path.is_file() or not cohort_path.is_file():
                    missing.append(f'{definition}/{model}/{task}/{dataset}: metric CSV or cohort record missing')
                    continue
                frame = pd.read_csv(metric_path)
                if len(frame) != 1:
                    raise ValueError(f'Expected one combined metric row: {metric_path}')
                cohort = json.loads(cohort_path.read_text())
                if not cohort['exact_pair_coverage'] or cohort['definition'] != definition:
                    raise ValueError(f'Invalid cohort record: {cohort_path}')
                cohorts[(definition, model, task, dataset)] = cohort
                rows.append({**frame.iloc[0].to_dict(), 'definition': definition,
                             'model': NONDL.get(model, model), 'task': task, 'dataset': dataset,
                             'source_metric': str(metric_path), 'source_cohort': str(cohort_path)})
    if missing:
        raise ValueError('Wait for all expected runs before collecting:\n' + '\n'.join(missing))
    for definition in NEW_DEFINITIONS:
        for model, task in model_tasks():
            for dataset in DATASETS:
                baseline = cohorts[('baseline', model, task, dataset)]
                alternative = cohorts[(definition, model, task, dataset)]
                for key in ['n_pairs', 'n_genes', 'n_perturbations', 'pair_universe_signature']:
                    if baseline[key] != alternative[key]:
                        raise ValueError(f'Evaluation cohort changed: {definition} {model} {task} {dataset}: {key}')
    return pd.DataFrame(rows)


def rank_metrics(frame):
    rows, ranks = [], []
    for definition in NEW_DEFINITIONS:
        for task, roster in ROSTERS.items():
            for dataset in DATASETS:
                group = frame[(frame.task == task) & (frame.dataset == dataset)]
                for metric in RANK_METRICS:
                    models = list(NONDL.values()) if metric in PROBABILITY_METRICS else \
                        [model for model in roster if model not in NONDL.values()] if metric in OVERLAP_METRICS else roster
                    baseline = group[group.definition == 'baseline'].set_index('model').reindex(models)
                    current = group[group.definition == definition].set_index('model').reindex(models)
                    a = pd.to_numeric(baseline.get(metric, pd.Series(np.nan, index=models)), errors='coerce')
                    b = pd.to_numeric(current.get(metric, pd.Series(np.nan, index=models)), errors='coerce')
                    missing = [model for model in models if not np.isfinite(a.loc[model]) or not np.isfinite(b.loc[model])]
                    key = dict(definition=definition, task=task, dataset=dataset, metric=metric)
                    ar, br = a.rank(ascending=False, method='average'), b.rank(ascending=False, method='average')
                    for model in models:
                        ranks.append({**key, 'model': model, 'baseline_value': a.loc[model], 'alternative_value': b.loc[model],
                                      'baseline_rank': ar.loc[model], 'alternative_rank': br.loc[model]})
                    if missing:
                        tau, pvalue, status = np.nan, np.nan, 'missing_metrics'
                    elif len(models) < 2:
                        tau, pvalue, status = np.nan, np.nan, 'fewer_than_two_models'
                    elif a.nunique() < 2 or b.nunique() < 2:
                        tau, pvalue, status = np.nan, np.nan, 'all_models_tied'
                    else:
                        result = kendalltau(ar.to_numpy(), br.to_numpy(), variant='b')
                        tau, pvalue, status = result.statistic, result.pvalue, 'ok'
                    rows.append({**key, 'n_models': len(models), 'models': '|'.join(models),
                                 'kendall_tau_b': tau, 'p_value': pvalue, 'status': status,
                                 'missing_models': '|'.join(missing)})
    return pd.DataFrame(rows), pd.DataFrame(ranks)


def plot_tau(table, destination):
    for task in ROSTERS:
        fig, axes = plt.subplots(1, 3, figsize=(28, 22), sharey=True)
        for ax, definition in zip(axes, NEW_DEFINITIONS):
            matrix = table[(table.task == task) & (table.definition == definition)].pivot(
                index='metric', columns='dataset', values='kendall_tau_b').reindex(index=RANK_METRICS, columns=DATASETS)
            cmap = plt.get_cmap('RdBu').copy()
            cmap.set_bad('#E6E6E6')
            im = ax.imshow(np.ma.masked_invalid(matrix.to_numpy()), vmin=-1, vmax=1, cmap=cmap, aspect='auto')
            ax.set_xticks(range(4), list(DATASETS.values()), rotation=35, ha='right', fontsize=18, fontweight='bold')
            ax.set_yticks(range(len(RANK_METRICS)), RANK_METRICS, fontsize=18, fontweight='bold')
            ax.set_title(definition, fontsize=20, fontweight='bold')
            ax.set_xlabel('Dataset', fontsize=20, fontweight='bold')
            for y, values in enumerate(matrix.to_numpy()):
                for x, value in enumerate(values):
                    ax.text(x, y, f'{value:.2f}' if np.isfinite(value) else '—', ha='center', va='center',
                            fontsize=18, color='white' if np.isfinite(value) and abs(value) > 0.65 else 'black')
        fig.suptitle(f'{task.capitalize()} cell line: ranking agreement with original Wilcoxon split1', fontsize=24, fontweight='bold')
        fig.subplots_adjust(left=0.20, right=0.88, bottom=0.08, top=0.93, wspace=0.10)
        color_ax = fig.add_axes([0.91, 0.15, 0.015, 0.7])
        bar = fig.colorbar(im, cax=color_ax)
        bar.set_label('Kendall τ-b', fontsize=20, fontweight='bold')
        bar.ax.tick_params(labelsize=18)
        for suffix in ['pdf', 'png']:
            fig.savefig(destination / f'step05_kendall_{task}.{suffix}', dpi=400, bbox_inches='tight')
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    args = parser.parse_args()
    metrics = collect(args.data_dir)
    tau, ranks = rank_metrics(metrics)
    destination = ROOT / 'results'
    destination.mkdir(exist_ok=True)
    metrics.to_csv(destination / 'metrics_de_threshold.csv', index=False)
    tau.to_csv(destination / 'kendall_tau.csv', index=False)
    ranks.to_csv(destination / 'model_ranks.csv', index=False)
    figures = ROOT / 'figures'
    figures.mkdir(exist_ok=True)
    plot_tau(tau, figures)
