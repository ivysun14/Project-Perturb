"""Exploratory edgeR analysis of saved split1 DL expression predictions.

Treat normalized predicted values as counts, clip negatives only for DE, and copy
raw ground-truth gem groups by within-perturbation row order. These are artificial
replicate assignments, not recovered biological replicate identities. Originals
are read-only. Outputs: retrain/edgeR/{Scouter_within,TranScouter_cross,STATE_zero_shot_cross}/.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import subprocess
import sys

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import polars as pl
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
DATA = Path('/projects/ychen756/project_perturb_data')
DATASETS = {'k562': 'K562', 'rpe1': 'RPE1', 'hepg2': 'HepG2', 'jurkat': 'Jurkat'}
MODELS = {'Scouter': 'within', 'TranScouter': 'cross', 'STATE_zero_shot': 'cross'}


def object_paths(model, dataset, kind='pred'):
    if model == 'Scouter':
        return [REPO / 'Scouter/result_split1/prediction' / dataset / f'{dataset}_{subset}_{kind}.h5ad'
                for subset in ('calib', 'test')]
    if model == 'TranScouter':
        return [REPO / 'TranScouter/result_split1/prediction' / dataset / f'{dataset}_testcalib_{kind}.h5ad']
    return [REPO / 'STATE/zero_shot/result_split1' / dataset / 'eval_best.ckpt' / f'adata_{kind}.h5ad']


def perturbations(obs):
    return obs['gene'].astype(str).replace({'non-targeting': 'ctrl'})


def assign_gem_groups(predicted_obs, truth_obs):
    """Copy within each perturbation; never invent or resample cells to fix count mismatches."""
    predicted, truth = perturbations(predicted_obs), perturbations(truth_obs)
    groups = np.empty(len(predicted), dtype=object)
    source_ids = np.empty(len(predicted), dtype=object)
    truth_groups = truth.groupby(truth, sort=False).indices
    for pert, positions in predicted.groupby(predicted, sort=False).indices.items():
        source = truth_groups.get(pert, [])
        if len(source) != len(positions):
            raise ValueError(f'{pert}: {len(positions)} predicted cells but {len(source)} ground-truth cells')
        metadata = truth_obs.iloc[source]
        if metadata['gem_group'].isna().any():
            raise ValueError(f'{pert}: missing ground-truth gem_group')
        groups[positions] = metadata['gem_group'].astype(str).to_numpy()
        source_ids[positions] = metadata.index.astype(str).to_numpy()
    return pd.DataFrame({'pert': predicted.to_numpy(), 'gem_group': groups,
                         'ground_truth_cell_id': source_ids})


def gene_names(adata, model, dataset, data_dir):
    if 'gene_name' in adata.var:
        genes = adata.var['gene_name'].astype(str).to_numpy()
    else:
        genes = adata.var_names.astype(str).to_numpy()
    if model == 'STATE_zero_shot':
        common = pd.read_csv(data_dir / 'common_gene_universe.csv')['gene_name'].astype(str).to_numpy()
        if not np.array_equal(genes, common):
            # STATE's native DE script assigns this exact ordered gene list. Require
            # an independent check against its saved curated input before doing so.
            source = ad.read_h5ad(REPO / 'STATE/zero_shot/result_split1/training_data' /
                                  f'{dataset}_zeroshot_heldout.h5ad', backed='r')
            try:
                if not source.var_names.equals(pd.Index(common)) or source.n_vars != adata.n_vars:
                    raise ValueError('STATE gene axis does not match the curated common-gene order')
            finally:
                source.file.close()
            genes = common
    if len(set(genes)) != len(genes):
        raise ValueError('Duplicate predicted gene names')
    return genes


def input_metadata(model, dataset, data_dir):
    raw = ad.read_h5ad(data_dir / 'h5ad_objects' / f'{DATASETS[dataset]}_raw.h5ad', backed='r')
    try:
        truth_obs = raw.obs[['gene', 'gem_group']].copy()
    finally:
        raw.file.close()
    partition = pl.scan_csv(data_dir / 'csv/split1' / f'DE_DOC_{DATASETS[dataset]}_splitted.csv').filter(
        pl.col('split_calib').is_in(['calibration', 'test'])).select('pert').unique().collect()
    allowed = set(partition['pert'].to_list())
    parts, genes, assignments, seen_perts = [], None, [], set()
    for part_index, path in enumerate(object_paths(model, dataset)):
        obj = ad.read_h5ad(path, backed='r')
        try:
            names = gene_names(obj, model, dataset, data_dir)
            if genes is None:
                genes = names
            elif not np.array_equal(genes, names):
                raise ValueError('Calibration and test gene axes differ')
            labels = perturbations(obj.obs)
            current_perts = set(labels) - {'ctrl'}
            if seen_perts & current_perts:
                raise ValueError('Calibration and test prediction perturbations overlap')
            seen_perts.update(current_perts)
            unknown = set(labels) - allowed - {'ctrl'}
            if unknown:
                raise ValueError(f'Predictions contain perturbations outside split1 calibration/test: {sorted(unknown)}')
            keep = np.flatnonzero((labels != 'ctrl').to_numpy()) if part_index else np.arange(obj.n_obs)
            assignment = assign_gem_groups(obj.obs.iloc[keep], truth_obs)
            assignment['prediction_file'] = str(path)
            assignment['prediction_row'] = keep
            assignments.append(assignment)
            parts.append((path, keep))
        finally:
            obj.file.close()
    assignments = pd.concat(assignments, ignore_index=True)
    if not (assignments.pert == 'ctrl').any():
        raise ValueError('No control cells in prediction objects')
    return parts, genes, assignments


def prepare(model, dataset, data_dir, root, negative_values='clip'):
    from de_sensitivity.pseudobulk import indicator
    parts, genes, assignments = input_metadata(model, dataset, data_dir)
    sample_index = pd.MultiIndex.from_frame(assignments[['pert', 'gem_group']])
    codes, keys = pd.factorize(sample_index, sort=False)
    counts = np.zeros((len(keys), len(genes)), dtype=np.float64)
    negative_count, offset = 0, 0
    for path, keep in parts:
        obj = ad.read_h5ad(path, backed='r')
        try:
            for start in range(0, len(keep), 1024):
                selected = keep[start:start + 1024]
                block = obj.X[selected]
                block = block.toarray() if sp.issparse(block) else np.asarray(block)
                if not np.isfinite(block).all():
                    raise ValueError(f'Nonfinite predicted expression in {path}')
                negatives = int((block < 0).sum())
                negative_count += negatives
                if negatives and negative_values == 'error':
                    raise ValueError(f'Negative predicted expression in {path}; edgeR cannot accept it')
                block = np.maximum(block, 0).astype(np.float64, copy=False)
                local_codes = codes[offset + start:offset + start + len(selected)]
                present, local_inverse = np.unique(local_codes, return_inverse=True)
                counts[present] += indicator(local_inverse, len(present)) @ block
        finally:
            obj.file.close()
        offset += len(keep)
    samples = pd.DataFrame(keys.tolist(), columns=['pert', 'gem_group'])
    samples['pert'] = samples.pert.replace({'ctrl': 'non-targeting'})
    samples['n_cells'] = np.bincount(codes, minlength=len(keys))
    destination = root / 'pseudobulk'
    destination.mkdir(parents=True, exist_ok=True)
    prefix = destination / f'{dataset}_pred'
    with h5py.File(str(prefix) + '.h5', 'w') as handle:
        handle.create_dataset('counts', data=counts, compression='gzip', chunks=(min(128, len(keys)), len(genes)))
    samples.to_csv(str(prefix) + '_samples.csv', index=False)
    pd.DataFrame({'gene': genes}).to_csv(str(prefix) + '_genes.csv', index=False)
    assignments.to_csv(root / f'{dataset}_gem_group_assignments.csv', index=False)
    report = dict(model=model, dataset=dataset, split='split1', evaluation='calibration+test',
                  exploratory=True, input_scale='normalized expression treated as raw counts',
                  negative_values=negative_values, negative_values_clipped=negative_count,
                  value_transform='maximum(X, 0); no rounding, inverse log, or count rescaling',
                  gem_group_assignment='ground-truth gem_group copied by within-perturbation row order; artificial replicate identities',
                  ground_truth_metadata_source=str(data_dir / 'h5ad_objects' / f'{DATASETS[dataset]}_raw.h5ad'),
                  input_sources=[{'path': str(path), 'size': path.stat().st_size,
                                  'mtime_ns': path.stat().st_mtime_ns} for path, _ in parts],
                  n_cells=len(assignments), n_genes=len(genes), n_pseudobulks=len(samples))
    (root / f'{dataset}_input_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    return prefix


def evaluation_truth(model, dataset, data_dir):
    path = data_dir / 'de_sensitivity/splitted/edgeR' / f'DE_edgeR_{DATASETS[dataset]}_splitted.csv'
    query = pl.scan_csv(path).filter(pl.col('split_calib').is_in(['calibration', 'test']))
    if MODELS[model] == 'cross':
        common = pd.read_csv(data_dir / 'common_gene_universe.csv')['gene_name'].tolist()
        dropped = json.loads((data_dir / 'split1_metrics/dropped_test_perts.json').read_text())[dataset]
        query = query.filter(pl.col('gene').is_in(common) & ~pl.col('pert').is_in(dropped))
    return query.select('pert', 'gene', 'label', 'log2FC').collect().to_pandas()


def check_de_cohort(predicted, truth):
    keys = ['pert', 'gene']
    if truth.duplicated(keys).any() or predicted.duplicated(keys).any():
        raise ValueError('Duplicate evaluation perturbation-gene pairs')
    aligned = truth[keys].merge(predicted[keys], on=keys, how='outer', indicator=True, validate='one_to_one')
    if not (aligned['_merge'] == 'both').all():
        raise ValueError(f'Prediction/truth DE cohort mismatch: {aligned._merge.value_counts().to_dict()}')


def load_expression(model, dataset, kind, data_dir):
    objects = []
    for index, path in enumerate(object_paths(model, dataset, kind)):
        obj = ad.read_h5ad(path)
        obj.var_names = gene_names(obj, model, dataset, data_dir)
        obj.obs['gene'] = perturbations(obj.obs).to_numpy()
        if index:
            obj = obj[obj.obs.gene != 'ctrl'].copy()
        objects.append(obj)
    if len(objects) == 1:
        return objects[0]
    result = ad.concat(objects, join='inner')
    result.var = objects[0].var.copy()
    result.obs_names_make_unique()
    return result


def evaluate(model, dataset, data_dir, root):
    from metrics.perturb_metrics import compute_all_metrics_from_dfs
    from metrics.curve_metrics import curve_metrics, scores_from_de_stats, plot_curves, GRID
    truth = evaluation_truth(model, dataset, data_dir)
    prediction = pd.read_csv(root / 'de_label' / f'{dataset}_pred_edgeR.csv')
    prediction = prediction.merge(truth[['pert', 'gene']], on=['pert', 'gene'], how='inner', validate='one_to_one')
    # Overlap metrics repeatedly select each perturbation from millions of rows.
    for column in ('pert', 'gene'):
        dtype = pd.CategoricalDtype(categories=sorted(truth[column].unique()))
        truth[column] = truth[column].astype(dtype)
        prediction[column] = prediction[column].astype(dtype)
    check_de_cohort(prediction, truth)
    pred_ad = load_expression(model, dataset, 'pred', data_dir)
    real_ad = load_expression(model, dataset, 'real', data_dir)
    genes, perts = set(truth.gene), set(truth.pert)
    def subset(obj):
        if not genes.issubset(set(obj.var_names)) or not perts.issubset(set(obj.obs.gene)):
            raise ValueError('Expression object does not cover the required DE evaluation cohort')
        ordered = sorted(genes)
        obj = obj[obj.obs.gene.isin(perts | {'ctrl'}), ordered].copy()
        if not (obj.obs.gene == 'ctrl').any():
            raise ValueError('Expression evaluation has no controls')
        return obj
    pred_ad, real_ad = subset(pred_ad), subset(real_ad)
    # Filter truth as well as predictions before overlap denominators or gene ranks are formed.
    metrics = compute_all_metrics_from_dfs(prediction, truth, pred_ad, real_ad)
    aligned = truth[['pert', 'gene', 'label']].merge(
        prediction[['pert', 'gene', 'log2FC', 'p_value']], on=['pert', 'gene'], validate='one_to_one')
    scores = scores_from_de_stats(aligned.log2FC.fillna(0).to_numpy(), aligned.p_value.fillna(1).to_numpy())
    extra, curves = curve_metrics(aligned.label.to_numpy(), scores)
    metrics.update(extra)
    destination = root / 'results'
    destination.mkdir(parents=True, exist_ok=True)
    row = dict(model=model, task=MODELS[model], dataset=dataset, split='combined', exploratory=True, **metrics)
    pd.DataFrame([row]).to_csv(destination / f'{dataset}_metrics_combined.csv', index=False)
    pd.concat([pd.DataFrame({'comparison': comparison, 'curve': kind, 'x': GRID, 'y': values})
               for (comparison, kind), values in curves.items()], ignore_index=True).to_csv(
        destination / f'{dataset}_curves_combined.csv', index=False)
    plot_curves(extra, curves, f'{model}, {dataset}: exploratory edgeR (split1 calibration + test)',
                str(destination / f'{dataset}_curves_combined'))
    cohort = dict(n_pairs=len(truth), n_genes=len(genes), n_perturbations=len(perts),
                  genes=sorted(genes), perturbations=sorted(perts), exact_pair_coverage=True,
                  truth_filtered_before_all_metrics=True, expression_metrics_use_original_unclipped_predictions=True)
    if MODELS[model] == 'cross':
        for name, path in [('common_genes', data_dir / 'common_gene_universe.csv'),
                           ('dropped_perts', data_dir / 'split1_metrics/dropped_test_perts.json')]:
            cohort[name] = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (destination / f'{dataset}_evaluation_cohort.json').write_text(json.dumps(cohort, indent=2) + '\n')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--stage', choices=['check', 'prepare', 'de', 'metrics', 'all'], default='all')
    parser.add_argument('--negative-values', choices=['clip', 'error'], default='clip')
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--output-root', type=Path, help='Default: data/de_sensitivity/retrain/edgeR')
    args = parser.parse_args()
    root = (args.output_root or args.data_dir / 'de_sensitivity/retrain/edgeR') / f'{args.model}_{MODELS[args.model]}'
    if args.stage == 'check':
        parts, genes, assignments = input_metadata(args.model, args.dataset, args.data_dir)
        truth = evaluation_truth(args.model, args.dataset, args.data_dir)
        if not set(truth.gene).issubset(genes) or not set(truth.pert).issubset(set(assignments.pert)):
            raise ValueError('Saved prediction metadata does not cover the final edgeR evaluation cohort')
        print(f'Checked {args.model} {args.dataset}: {len(assignments)} cells, {len(genes)} genes; exact within-perturbation count alignment')
        return
    if args.stage in ('prepare', 'all'):
        prepare(args.model, args.dataset, args.data_dir, root, args.negative_values)
        gc.collect()
    if args.stage in ('de', 'all'):
        target = root / 'de_label'
        target.mkdir(parents=True, exist_ok=True)
        subprocess.run(['Rscript', str(Path(__file__).with_suffix('.R')), str(root / 'pseudobulk' / f'{args.dataset}_pred'),
                        str(target / f'{args.dataset}_pred_edgeR.csv')], check=True)
    if args.stage in ('metrics', 'all'):
        evaluate(args.model, args.dataset, args.data_dir, root)


if __name__ == '__main__':
    main()
