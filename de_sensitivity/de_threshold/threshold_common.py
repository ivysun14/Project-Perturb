"""Shared definitions for split1 Wilcoxon threshold sensitivity; no edgeR calls."""
from dataclasses import dataclass
from pathlib import Path
import json
import hashlib
import sys

import numpy as np
import pandas as pd
import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
ROOT = Path(__file__).resolve().parent
DATA = Path('/projects/ychen756/project_perturb_data')
DATASETS = {'k562': 'K562', 'rpe1': 'RPE1', 'hepg2': 'HepG2', 'jurkat': 'Jurkat'}
NONDL = {'MV': 'majority_vote', 'KNN1': '1NN_GenePT', 'KNN10': '10NN_GenePT', 'LogReg': 'logistic_reg'}
DL = {'Scouter': 'within', 'TranScouter': 'cross', 'STATE_zero_shot': 'cross'}


@dataclass(frozen=True)
class Definition:
    alpha: float
    minimum_fc: float


DEFINITIONS = {
    'baseline': Definition(0.01, 0.0),
    'padj_0.05': Definition(0.05, 0.0),
    'padj_0.10': Definition(0.10, 0.0),
    'padj_0.05_lfc_0.25': Definition(0.05, 0.25),
}
NEW_DEFINITIONS = tuple(name for name in DEFINITIONS if name != 'baseline')
LABEL_COLUMNS = {'baseline': 'label', 'padj_0.05': 'label_padj_0_05',
                 'padj_0.10': 'label_padj_0_10', 'padj_0.05_lfc_0.25': 'label_padj_0_05_lfc_0_25'}


def labels(padj, log2fc, alpha, minimum_fc):
    padj, log2fc = np.asarray(padj, float), np.asarray(log2fc, float)
    if not np.isfinite(padj).all() or not np.isfinite(log2fc).all() or ((padj < 0) | (padj > 1)).any():
        raise ValueError('Wilcoxon statistics must contain finite adjusted p-values in [0,1] and finite log2FC')
    significant = (padj < alpha) & (np.abs(log2fc) >= minimum_fc)
    # This sign convention matches preprocessing/DE_DOC_stats.py, including exact zero.
    return np.where(significant, np.where(log2fc > 0, 1, 2), 0).astype(np.int8)


def label_expression(definition):
    rule = DEFINITIONS[definition]
    return pl.when((pl.col('p_value') < rule.alpha) & (pl.col('log2FC').abs() >= rule.minimum_fc)).then(
        pl.when(pl.col('log2FC') > 0).then(1).otherwise(2)).otherwise(0).cast(pl.Int8).alias('label')


def original_path(dataset, data_dir=DATA):
    return data_dir / 'csv/split1' / f'DE_DOC_{DATASETS[dataset]}_splitted.csv'


def experiment_data(data_dir=DATA):
    return data_dir / 'de_sensitivity/de_threshold'


def labels_path(definition, dataset, data_dir=DATA):
    LABEL_COLUMNS[definition]
    return original_path(dataset, data_dir)


def result_dir(definition, model, task, data_dir=DATA):
    return experiment_data(data_dir) / 'retrain' / definition / f'{model}_{task}' / 'results'


def truth_table(definition, dataset, task, data_dir=DATA):
    query = pl.scan_csv(original_path(dataset, data_dir)).filter(pl.col('split_calib').is_in(['calibration', 'test']))
    if definition != 'baseline':
        query = query.with_columns(pl.col(LABEL_COLUMNS[definition]).alias('label'))
    if task == 'cross':
        genes = pd.read_csv(data_dir / 'common_gene_universe.csv')['gene_name'].tolist()
        dropped = json.loads((data_dir / 'split1_metrics/dropped_test_perts.json').read_text())[dataset]
        query = query.filter(pl.col('gene').is_in(genes) & ~pl.col('pert').is_in(dropped))
    return query.select('pert', 'gene', 'label', 'log2FC').collect()


def paired_predictions(prediction, truth, allow_extra=False):
    keys = ['pert', 'gene']
    if allow_extra:
        prediction = prediction.join(truth.select(*keys), on=keys, how='semi')
    if prediction.select(pl.struct(*keys).n_unique()).item() != prediction.height:
        raise ValueError('Duplicate predicted evaluation pairs')
    if truth.select(pl.struct(*keys).n_unique()).item() != truth.height:
        raise ValueError('Duplicate reference evaluation pairs')
    aligned = truth.rename({'label': 'label_true', 'log2FC': 'truth_log2FC'}).join(
        prediction, on=keys, how='inner', validate='1:1')
    if aligned.height != truth.height or prediction.height != truth.height:
        raise ValueError(f'Incomplete or mismatched evaluation cohort: {prediction.height} predictions, {truth.height} required')
    return aligned


def cohort_signature(truth):
    universe = dict(n_pairs=truth.height, genes=sorted(truth['gene'].unique().to_list()),
                    perturbations=sorted(truth['pert'].unique().to_list()))
    return hashlib.sha256(json.dumps(universe, sort_keys=True).encode()).hexdigest()


def native_metric_path(definition, model, task, dataset, data_dir=DATA):
    ds = DATASETS[dataset]
    stem = {'MV': f'{ds}_transfer' if task == 'cross' else ds,
            'KNN1': f'{ds}_genept_k1_knn_transfer' if task == 'cross' else f'{ds}_GenePT_k1_knn',
            'KNN10': f'{ds}_genept_k10_knn_transfer' if task == 'cross' else f'{ds}_GenePT_k10_knn',
            'LogReg': f'{ds}_logreg_transfer_logreg' if task == 'cross' else f'{ds}_logreg_logreg'}[model]
    return result_dir(definition, model, task, data_dir) / f'{stem}_metrics_combined.csv'
