"""Re-evaluate saved split1 predictions under Wilcoxon thresholds; never train a DL model.

Non-DL evaluation here is baseline-only, to obtain missing original curve metrics.
Alternative non-DL metrics come directly from step03's retraining workflows.
"""
from pathlib import Path
import argparse
import glob
import json

import numpy as np
import pandas as pd
import polars as pl

from threshold_common import (DATA, REPO, DATASETS, DL, NONDL, DEFINITIONS, truth_table, labels,
                    result_dir, paired_predictions, cohort_signature, LABEL_COLUMNS)
from metrics.curve_metrics import class_and_curve_metrics, curve_metrics, scores_from_de_stats, plot_curves, GRID


def de_source(model, task, dataset, data_dir):
    folders = {'Scouter': 'within_full/Scouter', 'TranScouter': 'cross_full/TranScouter',
               'STATE_zero_shot': 'cross_full/STATE_zero_shot'}
    suffix = 'testcalib' if model == 'TranScouter' else 'combined'
    return data_dir / 'split1_predictions' / folders[model] / f'{dataset}-{suffix}.csv'


def baseline_classifier_source(model, task, dataset, data_dir):
    folder = {'MV': 'MV', 'KNN1': '1NN', 'KNN10': '10NN', 'LogReg': 'LogReg'}[model]
    pattern = str(data_dir / 'split1_predictions' / f'{task}_full' / folder /
                  f'{DATASETS[dataset]}_*predictions_combined.csv')
    matches = glob.glob(pattern)
    if len(matches) != 1:
        raise ValueError(f'Expected one baseline prediction file: {pattern}; found {matches}')
    return Path(matches[0])


def audit_baseline(row, model, task, dataset, data_dir):
    if model in NONDL:
        source = data_dir / 'split1_metrics/metrics_nonDL_split1.csv'
        name = NONDL[model]
    else:
        source = data_dir / 'split1_metrics' / ('metrics_DL_split1_modified.csv' if model == 'STATE_zero_shot' else 'metrics_DL_split1.csv')
        name = 'STATE' if model == 'STATE_zero_shot' else model
    summary = pd.read_csv(source)
    selected = summary[(summary.model == name) & (summary.task == task) &
                       (summary.dataset == dataset) & (summary.split == 'combined')]
    if 'calibration' in selected:
        selected = selected[selected.calibration == 'none']
    if task == 'cross':
        selected = selected[selected.STATE_eval_set.astype(str).str.lower() == 'true']
    if len(selected) != 1:
        raise ValueError(f'Baseline reference row is ambiguous or missing: {source}: {name} {task} {dataset}')
    for metric in ('accuracy', 'balanced_accuracy', 'f1_macro'):
        if not np.isclose(row[metric], selected.iloc[0][metric], rtol=0, atol=1e-8):
            raise ValueError(f'Baseline does not reproduce {source}: {name} {dataset} {metric}')
    return str(source)


def evaluate(definition, model, task, dataset, data_dir=DATA):
    truth = truth_table(definition, dataset, task, data_dir)
    destination = result_dir(definition, model, task, data_dir)
    saved_prediction = None
    if model in NONDL:
        if definition != 'baseline':
            raise ValueError('Alternative non-DL labels require step03 retraining')
        source = baseline_classifier_source(model, task, dataset, data_dir)
        prediction = pl.scan_csv(source).select('pert', 'gene', 'label', 'prediction',
            'prob_class_0', 'prob_class_1', 'prob_class_2').collect()
        aligned = paired_predictions(prediction, truth, allow_extra=True)
        if not (aligned['label_true'] == aligned['label']).all():
            raise ValueError('Baseline classifier truth labels differ from manuscript truth')
        metrics, curves = class_and_curve_metrics(aligned['label_true'].to_numpy(), aligned['prediction'].to_numpy(),
            aligned.select('prob_class_0', 'prob_class_1', 'prob_class_2').to_numpy())
    else:
        from de_sensitivity.step4_dl_edger import load_expression
        from metrics.perturb_metrics import compute_all_metrics_from_dfs
        source = de_source(model, task, dataset, data_dir)
        prediction = pl.read_csv(source)
        if definition != 'baseline':
            rule = DEFINITIONS[definition]
            prediction = prediction.with_columns(pl.Series('label', labels(prediction['p_value'].to_numpy(),
                prediction['log2FC'].to_numpy(), rule.alpha, rule.minimum_fc)))
        aligned = paired_predictions(prediction, truth, allow_extra=True)
        # Persist only the exact evaluation cohort; retain the original statistics and metadata.
        destination.mkdir(parents=True, exist_ok=True)
        saved_prediction = destination / f'{dataset}_predictions_combined.csv'
        aligned.select(prediction.columns).write_csv(saved_prediction)
        pred_de = aligned.select('pert', 'gene', 'label', 'log2FC', 'p_value').to_pandas()
        true_de = truth.to_pandas()
        for column in ('pert', 'gene'):
            dtype = pd.CategoricalDtype(categories=sorted(true_de[column].unique()))
            true_de[column] = true_de[column].astype(dtype)
            pred_de[column] = pred_de[column].astype(dtype)
        # Only reuse the expression-object loader; no edgeR, clipping or copied batches are called.
        pred_ad = load_expression(model, dataset, 'pred', data_dir)
        real_ad = load_expression(model, dataset, 'real', data_dir)
        perts, genes = set(true_de.pert), sorted(true_de.gene.unique())
        def subset(obj):
            if not perts.issubset(set(obj.obs.gene)) or not set(genes).issubset(obj.var_names):
                raise ValueError('Expression object does not cover the required cohort')
            obj = obj[obj.obs.gene.isin(perts | {'ctrl'}), genes].copy()
            if not (obj.obs.gene == 'ctrl').any():
                raise ValueError('Expression object has no controls')
            return obj
        pred_ad, real_ad = subset(pred_ad), subset(real_ad)
        metrics = compute_all_metrics_from_dfs(pred_de, true_de, pred_ad, real_ad)
        extra, curves = curve_metrics(aligned['label_true'].to_numpy(), scores_from_de_stats(
            aligned['log2FC'].to_numpy(), aligned['p_value'].to_numpy()))
        metrics.update(extra)
    row = dict(model=NONDL.get(model, model), task=task, dataset=dataset, definition=definition,
               calibration='none', split='combined', STATE_eval_set=True if task == 'cross' else np.nan, **metrics)
    if definition == 'baseline':
        audit_baseline(row, model, task, dataset, data_dir)
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(destination / f'{dataset}_metrics_combined.csv', index=False)
    pd.concat([pd.DataFrame({'comparison': comparison, 'curve': kind, 'x': GRID, 'y': values})
               for (comparison, kind), values in curves.items()], ignore_index=True).to_csv(
        destination / f'{dataset}_curves_combined.csv', index=False)
    plot_curves(metrics, curves, f'{model}, {dataset}: {definition}, split1 calibration + test',
                str(destination / f'{dataset}_curves_combined'))
    (destination / f'{dataset}_cohort.json').write_text(json.dumps(dict(definition=definition,
        model=model, task=task, dataset=dataset, n_pairs=truth.height, n_genes=truth['gene'].n_unique(),
        n_perturbations=truth['pert'].n_unique(), exact_pair_coverage=True,
        pair_universe_signature=cohort_signature(truth),
        source=str(source), prediction_output=str(saved_prediction) if saved_prediction else None,
        ground_truth_source=str(data_dir / 'csv/split1' / f'DE_DOC_{DATASETS[dataset]}_splitted.csv'),
        ground_truth_label_column=LABEL_COLUMNS[definition],
        retraining=False, ground_truth_filtered_before_overlap=True), indent=2) + '\n')
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--definition', choices=DEFINITIONS, required=True)
    parser.add_argument('--model', choices=[*NONDL, *DL], required=True)
    parser.add_argument('--task', choices=['within', 'cross'], required=True)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    args = parser.parse_args()
    if args.model in DL and DL[args.model] != args.task:
        parser.error('DL model is not benchmarked in this task')
    evaluate(args.definition, args.model, args.task, args.dataset, args.data_dir)
