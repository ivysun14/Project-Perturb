"""Sparsity calibration of saved split1 zero-shot STATE predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from calibration.calibrate_sparsity import calibrate_zeros
from metrics.curve_metrics import curve_metrics, scores_from_de_stats, plot_curves
from metrics.perturb_metrics import compute_all_metrics_from_dfs
from preprocessing.DE_DOC_stats import compute_de_statistics
from TranScouter.workflow import filter_evaluation

DATASETS = {'k562': 'K562', 'rpe1': 'RPE1', 'hepg2': 'HepG2', 'jurkat': 'Jurkat'}
CONTROL = 'non-targeting'
_DE_DATA = None


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def align_genes(adata, genes):
    names = pd.Index(adata.var.get('gene_name', adata.var_names).astype(str))
    if names.is_unique and set(names) == set(genes):
        adata = adata[:, names.get_indexer(genes)].copy()
    elif list(adata.var_names.astype(str)) != [str(i) for i in range(len(genes))]:
        raise ValueError('Unrecognized STATE gene axis; refusing a positional relabel')
    adata.var_names = genes
    adata.var['gene_name'] = genes
    return adata


def calibrated_prediction(prediction, controls):
    """Apply the existing ratio=1 rule; retain the original held-out controls."""
    if list(prediction.var_names) != list(controls.var_names):
        raise ValueError('Control and prediction gene axes differ')
    pert_mask = ~prediction.obs.gene.isin([CONTROL, 'ctrl'])
    pool = controls.copy()
    if sparse.issparse(pool.X):
        pool.X = pool.X.toarray()
    pool.obs['gene'] = CONTROL
    perturbed = prediction[pert_mask].copy()
    if sparse.issparse(perturbed.X):
        perturbed.X = perturbed.X.toarray()
    combined = ad.concat([pool, perturbed], join='inner', merge='same')
    combined.obs_names_make_unique()
    combined = calibrate_zeros(combined, target_col='gene', control_name=CONTROL, ratio=1.0)
    output = prediction.copy()
    output.X = output.X.toarray() if sparse.issparse(output.X) else np.array(output.X)
    output.X[pert_mask] = combined.X[pool.n_obs:]
    return output


def prepare(args, dataset, folder, genes):
    source = args.source_root / dataset / 'eval_best.ckpt/adata_pred.h5ad'
    train = args.source_root / 'training_data' / f'{dataset}_zeroshot_train_lines.h5ad'
    backed = ad.read_h5ad(train, backed='r')
    try:
        if set(backed.var_names) != set(genes):
            raise ValueError('Saved training data does not match the common gene universe')
        mask = backed.obs.gene.isin([CONTROL, 'ctrl'])
        controls = backed[mask, backed.var_names.get_indexer(genes)].to_memory()
    finally:
        backed.file.close()
    expected_lines = set(DATASETS) - {dataset}
    if set(controls.obs.cell_line.astype(str)) != expected_lines:
        raise ValueError('Calibration must use controls from exactly the three training lines')
    prediction = align_genes(sc.read_h5ad(source), genes)
    before = digest(source)
    calibrated = calibrated_prediction(prediction, controls)
    calibrated.write_h5ad(folder / 'adata_pred_sparsity.h5ad')
    if digest(source) != before:
        raise ValueError('Original prediction file changed')
    report = dict(dataset=dataset, split='split1', ratio=1.0, prediction_source=str(source),
                  prediction_sha256=before, control_source=str(train),
                  control_counts={str(k): int(v) for k, v in controls.obs.cell_line.value_counts().items()},
                  n_controls=controls.n_obs, n_prediction_cells=prediction.n_obs,
                  n_genes=len(genes), heldout_controls_unchanged=True)
    (folder / 'calibration_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def de_part(job):
    perts, destination = job
    subset = _DE_DATA[_DE_DATA.obs.gene.isin([CONTROL, 'ctrl', *perts])].copy()
    subset.obs['gene'] = subset.obs.gene.replace('ctrl', CONTROL)
    compute_de_statistics(subset, control_key=CONTROL, target_col='gene', gene_row='gene_name',
                          alpha=.01, log2fc_threshold=0., save_path=str(destination))
    return destination


def compute_de(folder, workers):
    global _DE_DATA
    _DE_DATA = sc.read_h5ad(folder / 'adata_pred_sparsity.h5ad')
    perts = [p for p in _DE_DATA.obs.gene.unique() if p not in [CONTROL, 'ctrl']]
    parts = folder / 'de_parts'
    parts.mkdir(exist_ok=True)
    jobs = [(list(group), parts / f'part_{i:02d}.csv')
            for i, group in enumerate(np.array_split(perts, min(workers, len(perts))))]
    if workers == 1:
        paths = [de_part(job) for job in jobs]
    else:
        # Each perturbation's rank-sum tests and BH correction are independent.
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
            paths = list(pool.map(de_part, jobs))
    with (folder / 'de_sparsity_pred.csv').open('wb') as output:
        header = None
        for i, path in enumerate(paths):
            with path.open('rb') as handle:
                line = handle.readline()
                if i == 0:
                    header = line
                    output.write(line)
                elif line != header:
                    raise ValueError('DE part headers differ')
                shutil.copyfileobj(handle, output)
    shutil.rmtree(parts)
    _DE_DATA = None


def cohort(frame):
    pairs = frame[['pert', 'gene']]
    if pairs.duplicated().any():
        raise ValueError('Duplicate evaluation pairs')
    hashed = pd.util.hash_pandas_object(pairs, index=False).to_numpy()
    return dict(n_pairs=len(pairs), n_perts=pairs.pert.nunique(), n_genes=pairs.gene.nunique(),
                pair_hash=hashlib.sha256(np.sort(hashed).tobytes()).hexdigest())


def evaluate(args, dataset, folder, genes):
    drops_path = args.data_dir / 'split1_metrics/dropped_test_perts.json'
    drops = json.loads(drops_path.read_text())[dataset]
    truth_path = args.data_dir / f'csv/split1/DE_DOC_{DATASETS[dataset]}_splitted.csv'
    # Repeated per-perturbation masks in the existing overlap metric use these codes.
    key_types = {'pert': 'category', 'gene': 'category'}
    truth = pd.read_csv(truth_path, dtype=key_types)
    truth = truth[truth.split_calib.isin(['calibration', 'test'])]
    pred_de = pd.read_csv(folder / 'de_sparsity_pred.csv', dtype=key_types)
    pred_ad = sc.read_h5ad(folder / 'adata_pred_sparsity.h5ad')
    real_ad = align_genes(sc.read_h5ad(args.source_root / dataset / 'eval_best.ckpt/adata_real.h5ad'), genes)
    for obj in [pred_ad, real_ad]:
        obj.obs['gene'] = obj.obs.gene.replace(CONTROL, 'ctrl')
    pred_de, truth, pred_ad, real_ad = filter_evaluation(pred_de, truth, pred_ad, real_ad, genes, drops)
    expected_perts = set(truth.pert)
    actual_perts = set(pred_de.pert)
    if actual_perts != expected_perts:
        raise ValueError(f'Calibrated predictions do not cover split1 evaluation: {expected_perts ^ actual_perts}')
    for obj in [pred_ad, real_ad]:
        if set(obj.obs.gene.astype(str)) - {'ctrl'} != expected_perts:
            raise ValueError('Expression and DE evaluation perturbations differ')
    baseline = pd.read_csv(args.source_root / dataset / 'de_zeroshot_pred.csv',
                           usecols=['pert', 'gene'], dtype=key_types)
    baseline = baseline[baseline.gene.isin(genes) & ~baseline.pert.isin(drops)]
    actual = cohort(pred_de)
    if actual != cohort(baseline) or actual != cohort(truth):
        raise ValueError('Calibrated, uncalibrated, and truth evaluation pairs differ')
    actual.update(drop_file=str(drops_path), drop_sha256=digest(drops_path),
                  common_gene_sha256=digest(args.data_dir / 'common_gene_universe.csv'),
                  matches_uncalibrated=True, filters_applied_before_all_metrics=True)
    (folder / 'evaluation_cohort.json').write_text(json.dumps(actual, indent=2) + '\n')
    print('Verified evaluation cohort: ' + json.dumps(actual), flush=True)
    values = compute_all_metrics_from_dfs(pred_de, truth, pred_ad, real_ad)
    aligned = truth[['pert', 'gene', 'label']].merge(pred_de[['pert', 'gene', 'log2FC', 'p_value']],
                                                   on=['pert', 'gene'], validate='one_to_one')
    extra, curves = curve_metrics(aligned.label.to_numpy(),
                                 scores_from_de_stats(aligned.log2FC.to_numpy(), aligned.p_value.to_numpy()))
    values.update(extra)
    plot_curves(extra, curves, f'STATE zero-shot sparsity, {dataset} (split1, calib+test)',
                str(folder / f'{dataset}_curves_combined'))
    pd.DataFrame([dict(dataset=dataset, split='combined', **values)]).to_csv(folder / f'{dataset}_metrics.csv', index=False)


def collect(args):
    target = args.data_dir / 'split1_metrics/metrics_DL_split1_modified.csv'
    with target.open(newline='') as handle:
        reader = csv.DictReader(handle)
        fields, before = list(reader.fieldnames), list(reader)
    rows = [dict(row) for row in before]
    for dataset in DATASETS:
        folder = args.output_root / dataset
        record = json.loads((folder / 'evaluation_cohort.json').read_text())
        if not record['matches_uncalibrated'] or not record['filters_applied_before_all_metrics']:
            raise ValueError('Evaluation filtering not verified')
        if record['drop_sha256'] != digest(args.data_dir / 'split1_metrics/dropped_test_perts.json'):
            raise ValueError('Drop list changed after calibrated evaluation')
        if record['common_gene_sha256'] != digest(args.data_dir / 'common_gene_universe.csv'):
            raise ValueError('Common gene universe changed after calibrated evaluation')
        with (folder / f'{dataset}_metrics.csv').open(newline='') as handle:
            source = list(csv.DictReader(handle))
        if len(source) != 1 or source[0]['dataset'] != dataset or source[0]['split'] != 'combined':
            raise ValueError('Wrong calibrated metric row')
        source = source[0]
        for suffix in ['up', 'down', 'de', 'dir']:
            for key in ['pr_auc', 'auroc', 'prevalence']:
                if not math.isfinite(float(source[f'{key}_{suffix}'])):
                    raise ValueError('Missing calibrated curve metric')
        if not math.isfinite(float(source['pr_auc_de_macro'])):
            raise ValueError('Missing calibrated macro PR-AUC')
        metadata = dict(model='STATE', task='cross', dataset=dataset, calibration='sparsity',
                        split='combined', STATE_eval_set='True')
        row = {key: source.get(key, '') for key in fields}
        row.update(metadata)
        rows = [r for r in rows if not all(r.get(k) == v for k, v in metadata.items())]
        rows.append(row)
    retained = [row for row in before if row.get('calibration') != 'sparsity']
    if [row for row in rows if row.get('calibration') != 'sparsity'] != retained:
        raise ValueError('Existing uncalibrated rows changed')
    temporary = target.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.chmod(temporary, target.stat().st_mode & 0o777)
    temporary.replace(target)
    with target.open(newline='') as handle:
        if list(csv.DictReader(handle)) != rows:
            raise ValueError('Written calibrated summary does not match source rows')
    print(f'Copied four calibrated rows including curves to {target}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['prepare', 'de', 'metrics', 'collect'])
    parser.add_argument('--task_id', type=int, default=0, choices=range(4))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--data_dir', type=Path, default=Path('/projects/ychen756/project_perturb_data'))
    parser.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parent / 'result_split1')
    parser.add_argument('--output-root', type=Path, default=Path(__file__).resolve().parent / 'result_split1/sparsity')
    args = parser.parse_args()
    os.chdir(REPO)
    if args.stage == 'collect':
        collect(args)
        return
    dataset = list(DATASETS)[args.task_id]
    folder = args.output_root / dataset
    folder.mkdir(parents=True, exist_ok=True)
    genes = pd.read_csv(args.data_dir / 'common_gene_universe.csv').gene_name.astype(str).tolist()
    if args.stage == 'prepare':
        prepare(args, dataset, folder, genes)
    elif args.stage == 'de':
        compute_de(folder, args.workers)
    else:
        evaluate(args, dataset, folder, genes)


if __name__ == '__main__':
    main()
