"""Split1 sparsity-r sensitivity using saved final predictions; original workflows are read only."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import shutil
import sys

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from calibration.calibrate_sparsity import calibrate_zeros
from metrics.perturb_metrics import compute_all_metrics_from_dfs
from metrics.curve_metrics import curve_metrics, scores_from_de_stats
from preprocessing.DE_DOC_stats import compute_de_statistics

OUT = Path(__file__).resolve().parent
DATA = Path('/projects/ychen756/project_perturb_data')
DATASETS = {'k562': 'K562', 'rpe1': 'RPE1', 'hepg2': 'HepG2', 'jurkat': 'Jurkat'}
MODELS = ['Scouter', 'TranScouter', 'STATE']
RATIOS = [.4, .6, .8, 1.2]
CASES = list(itertools.product(MODELS, DATASETS))
JOBS = [(m, d, r) for m, d in CASES for r in RATIOS]
_DE_DATA = None


def task(model):
    return 'within' if model == 'Scouter' else 'cross'


def folder(model, ds, ratio):
    return OUT / f'{model}_{task(model)}' / f'r_{ratio:.1f}' / ds


def stamp(path):
    path = Path(path)
    s = path.stat()
    return dict(path=str(path), size=s.st_size, mtime_ns=s.st_mtime_ns)


def small_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def controls_mask(obj):
    return obj.obs.gene.astype(str).isin(['ctrl', 'non-targeting']).to_numpy()


def names(obj):
    return pd.Index(obj.var.get('gene_name', obj.var_names).astype(str))


def align(obj, genes, model):
    current = names(obj)
    if current.is_unique and set(current) == set(genes):
        positions = current.get_indexer(genes)
        if not np.array_equal(positions, np.arange(len(genes))):
            obj = obj[:, positions].copy()
    elif model == 'STATE' and list(obj.var_names.astype(str)) == list(map(str, range(len(genes)))):
        # STATE's saved prediction uses numeric var names; the curated input is checked separately.
        if obj.n_vars != len(genes):
            raise ValueError('STATE gene axis has wrong length')
    else:
        raise ValueError('Unrecognized or duplicated gene axis')
    obj.var_names = pd.Index(genes)
    obj.var['gene_name'] = list(genes)
    return obj


def source_paths(model, ds, kind='pred'):
    if model == 'Scouter':
        return [ROOT / f'Scouter/result_split1/prediction/{ds}/{ds}_{s}_{kind}.h5ad' for s in ['calib', 'test']]
    if model == 'TranScouter':
        return [ROOT / f'TranScouter/result_split1/prediction/{ds}/{ds}_testcalib_{kind}.h5ad']
    return [ROOT / f'STATE/zero_shot/result_split1/{ds}/eval_best.ckpt/adata_{kind}.h5ad']


def load_expression(model, ds, kind='pred'):
    paths = source_paths(model, ds, kind)
    first = ad.read_h5ad(paths[0])
    if len(paths) == 2:
        second = ad.read_h5ad(paths[1])
        if not np.array_equal(names(first), names(second)):
            raise ValueError('Scouter calibration/test gene order differs')
        result = ad.concat([first, second[~controls_mask(second)]], join='inner', merge='same')
        result.var = first.var.copy()
        result.obs_names_make_unique()
        del first, second
    else:
        result = first
    genes = pd.read_csv(DATA / 'common_gene_universe.csv').gene_name.astype(str).tolist() if task(model) == 'cross' else names(result).tolist()
    if model == 'STATE':
        curated = ROOT / f'STATE/zero_shot/result_split1/training_data/{ds}_zeroshot_heldout.h5ad'
        backed = ad.read_h5ad(curated, backed='r')
        assert list(backed.var_names.astype(str)) == genes
        backed.file.close()
    result = align(result, genes, model)
    return result


def reference_paths(model, ds):
    if model == 'STATE':
        obj = ROOT / f'STATE/zero_shot/result_split1/sparsity/{ds}/adata_pred_sparsity.h5ad'
        group = 'cross_full_calibrated/STATE_zero_shot'
    else:
        obj = ROOT / f'calibration/sparsity_calibrated/{model}/{ds}_testcalib_pred.h5ad'
        group = f'{task(model)}_full_calibrated/{model}'
    return obj, DATA / 'split1_predictions' / group / f'{ds}_testcalib_pred_DE.csv'


def control_sources(model, ds):
    if model == 'Scouter':
        return [source_paths(model, ds)[0]]
    if model == 'TranScouter':
        return [ROOT / f'TranScouter/result_split1/prediction/{ds}/{ds}_{line}_calib_real.h5ad'
                for line in DATASETS if line != ds]
    return [ROOT / f'STATE/zero_shot/result_split1/training_data/{ds}_zeroshot_train_lines.h5ad']


def zero_rates(model, ds, genes):
    zeros = np.zeros(len(genes), dtype=np.int64)
    n_controls, records = 0, []
    for path in control_sources(model, ds):
        backed = ad.read_h5ad(path, backed='r')
        try:
            idx = names(backed).get_indexer(genes)
            if (idx < 0).any():
                raise ValueError('Calibration control gene mismatch')
            mask = controls_mask(backed)
            if model == 'STATE':
                actual = set(backed.obs.loc[mask, 'cell_line'].astype(str))
                if actual != set(DATASETS) - {ds}:
                    raise ValueError('STATE requires exactly the three source cell lines')
            ctrl = backed[mask, idx].to_memory()
        finally:
            backed.file.close()
        X = ctrl.X.toarray() if sparse.issparse(ctrl.X) else np.asarray(ctrl.X)
        if X.shape[0] == 0:
            raise ValueError('Empty calibration control pool')
        zeros += (X == 0).sum(axis=0)
        n_controls += X.shape[0]
        records.append(dict(**stamp(path), n_controls=int(X.shape[0])))
        del ctrl, X
    return zeros / n_controls, n_controls, records


def calibrate_matrix(X, perturbation_mask, z, ratio):
    """Existing per-gene <= quantile rule, with q capped at one; modify perturbed rows only."""
    if not np.isfinite(ratio) or ratio <= 0 or not np.isfinite(z).all() or ((z < 0) | (z > 1)).any():
        raise ValueError('Invalid calibration ratio or control zero fraction')
    report = []
    for g in range(X.shape[1]):
        values = X[perturbation_mask, g]
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite predicted expression')
        q_raw = ratio * z[g]
        q = min(q_raw, 1.0)
        threshold = np.quantile(values, q)
        adjusted = np.where(values <= threshold, 0, values)
        X[perturbation_mask, g] = adjusted
        report.append((z[g], q_raw, q, threshold, int((values == 0).sum()), int((adjusted == 0).sum())))
    return np.array(report)


def write_report(destination, record):
    destination.write_text(json.dumps(record, indent=2) + '\n')


def prepare(model, ds, ratio):
    destination = folder(model, ds, ratio)
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / 'prediction_calibrated.h5ad').exists():
        raise FileExistsError('Calibrated object already exists; refusing to overwrite')
    original = [stamp(p) for p in source_paths(model, ds)]
    obj = load_expression(model, ds)
    z, n_ctrl, ctrl_sources = zero_rates(model, ds, obj.var_names.tolist())
    obj.X = obj.X.toarray() if sparse.issparse(obj.X) else np.array(obj.X, copy=True)
    mask = ~controls_mask(obj)
    ctrl_before = obj.X[~mask].copy()
    report = calibrate_matrix(obj.X, mask, z, ratio)
    assert np.array_equal(ctrl_before, obj.X[~mask])
    obj.write_h5ad(destination / 'prediction_calibrated.h5ad', compression='gzip', compression_opts=1)
    columns = ['control_zero_fraction', 'uncapped_quantile', 'quantile', 'threshold', 'zeros_before', 'zeros_after']
    per_gene = pd.DataFrame(report, columns=columns)
    per_gene.insert(0, 'gene', obj.var_names)
    per_gene.to_csv(destination / 'gene_calibration.csv', index=False)
    if original != [stamp(p) for p in source_paths(model, ds)]:
        raise ValueError('Source prediction changed during calibration')
    record = dict(model=model, task=task(model), dataset=ds, perturbation_split='split1', split='combined', r=ratio,
        rule='q_g=min(r*z_g,1); predicted values <= pooled-perturbed quantile become zero',
        prediction_sources=original, calibration_control_sources=ctrl_sources, n_calibration_controls=n_ctrl,
        n_prediction_cells=int(obj.n_obs), n_predicted_perturbed_cells=int(mask.sum()),
        n_original_target_controls=int((~mask).sum()), n_genes=int(obj.n_vars),
        n_saturated_genes=int((report[:, 1] > 1).sum()), n_genes_at_upper_quantile=int((report[:, 2] == 1).sum()),
        target_controls_unchanged=True, independently_calibrated_from_original=True)
    write_report(destination / 'calibration_report.json', record)
    print(json.dumps(record), flush=True)


def de_worker(job):
    perts, path = job
    sub = _DE_DATA[_DE_DATA.obs.gene.astype(str).isin(['ctrl', *perts])].copy()
    compute_de_statistics(sub, control_key='ctrl', target_col='gene', gene_row='gene_name',
                          alpha=.01, log2fc_threshold=0., save_path=str(path))
    return path


def de(model, ds, ratio, workers):
    global _DE_DATA
    destination = folder(model, ds, ratio)
    final = destination / 'predicted_de.csv'
    if final.exists():
        raise FileExistsError('Predicted DE already exists')
    _DE_DATA = ad.read_h5ad(destination / 'prediction_calibrated.h5ad')
    _DE_DATA.obs['gene'] = _DE_DATA.obs.gene.astype(str).replace('non-targeting', 'ctrl')
    if not names(_DE_DATA).is_unique:
        raise ValueError('Duplicated genes before DE testing')
    perts = [p for p in _DE_DATA.obs.gene.unique() if p != 'ctrl']
    parts = destination / 'de_parts'
    parts.mkdir(exist_ok=True)
    jobs = [(list(p), parts / f'part_{i:02d}.csv') for i, p in enumerate(np.array_split(perts, min(workers, len(perts))))]
    if workers == 1:
        paths = [de_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
            paths = list(pool.map(de_worker, jobs))
    tmp = final.with_suffix('.csv.tmp')
    with tmp.open('wb') as output:
        header = None
        for i, p in enumerate(paths):
            with p.open('rb') as handle:
                line = handle.readline()
                if i == 0:
                    output.write(line)
                    header = line
                elif line != header:
                    raise ValueError('DE-part header mismatch')
                shutil.copyfileobj(handle, output)
    tmp.replace(final)
    shutil.rmtree(parts)


def truth_frame(model, ds):
    path = DATA / f'csv/split1/DE_DOC_{DATASETS[ds]}_splitted.csv'
    query = pl.scan_csv(path).filter(pl.col('split_calib').is_in(['calibration', 'test']))
    if task(model) == 'cross':
        genes = pd.read_csv(DATA / 'common_gene_universe.csv').gene_name.tolist()
        drops = json.loads((DATA / 'split1_metrics/dropped_test_perts.json').read_text())[ds]
        query = query.filter(pl.col('gene').is_in(genes) & ~pl.col('pert').is_in(drops))
    return query.select('pert', 'gene', 'label', 'log2FC').collect().to_pandas()


def summary_row(model, ds):
    path = DATA / 'split1_metrics/metrics_DL_split1_modified.csv'
    frame = pd.read_csv(path, float_precision='round_trip')
    keep = frame.model.eq(model) & frame.dataset.eq(ds) & frame.task.eq(task(model)) & frame.calibration.eq('sparsity') & frame.split.eq('combined')
    if task(model) == 'cross':
        keep &= frame.STATE_eval_set.astype(str).str.lower().eq('true')
    if keep.sum() != 1:
        raise ValueError('Missing/ambiguous existing r=1 metric row')
    return frame[keep].iloc[0]


def pair_record(frame):
    keys = frame[['pert', 'gene']]
    if keys.duplicated().any():
        raise ValueError('Duplicated evaluation pairs')
    hashed = pd.util.hash_pandas_object(keys, index=False).to_numpy()
    return dict(n_pairs=len(keys), n_perturbations=keys.pert.nunique(), n_genes=keys.gene.nunique(),
        pair_hash=hashlib.sha256(np.sort(hashed).tobytes()).hexdigest())


def evaluate(model, ds, ratio, reference=False):
    destination = folder(model, ds, ratio)
    destination.mkdir(parents=True, exist_ok=True)
    if reference:
        obj_path, de_path = reference_paths(model, ds)
        if task(model) == 'cross':
            genes = pd.read_csv(DATA / 'common_gene_universe.csv').gene_name.astype(str).tolist()
        else:
            backed = ad.read_h5ad(source_paths(model, ds)[0], backed='r')
            genes = names(backed).tolist()
            backed.file.close()
        pred = align(ad.read_h5ad(obj_path), genes, model)
    else:
        obj_path, de_path = destination / 'prediction_calibrated.h5ad', destination / 'predicted_de.csv'
        pred = ad.read_h5ad(obj_path)
    truth = truth_frame(model, ds)
    genes = pred.var_names.tolist()
    real = align(load_expression(model, ds, 'real'), genes, model)
    pred_de = pl.scan_csv(de_path).select('pert', 'gene', 'label', 'p_value', 'log2FC').collect().to_pandas()
    expected_perts = set(truth.pert)
    gene_set = set(truth.gene)
    pred_de = pred_de[pred_de.pert.isin(expected_perts) & pred_de.gene.isin(gene_set)].copy()
    for obj in [pred, real]:
        obj.obs['gene'] = obj.obs.gene.astype(str).replace('non-targeting', 'ctrl')
    pred = pred[pred.obs.gene.isin(expected_perts | {'ctrl'}), pred.var_names.isin(gene_set)].copy()
    real = real[real.obs.gene.isin(expected_perts | {'ctrl'}), real.var_names.isin(gene_set)].copy()
    if not pred.var_names.equals(real.var_names) or set(pred.var_names) != gene_set:
        raise ValueError('Expression gene axes differ from reference')
    for obj in [pred, real]:
        if set(obj.obs.gene) - {'ctrl'} != expected_perts:
            raise ValueError('Expression perturbation cohort differs from reference')
    pred_counts = pred.obs.loc[pred.obs.gene != 'ctrl', 'gene'].value_counts().sort_index()
    real_counts = real.obs.loc[real.obs.gene != 'ctrl', 'gene'].value_counts().sort_index()
    pd.testing.assert_series_equal(pred_counts, real_counts, check_names=False, check_dtype=False)
    cohort = pair_record(truth)
    if pair_record(pred_de) != cohort:
        raise ValueError('Predicted DE and ground-truth pair universes differ')
    aligned = truth[['pert', 'gene', 'label']].merge(pred_de[['pert', 'gene', 'p_value', 'log2FC']], on=['pert', 'gene'], validate='one_to_one')
    if len(aligned) != len(truth):
        raise ValueError('Incomplete metric pair alignment')
    if not reference:
        old = json.loads((folder(model, ds, 1.) / 'evaluation_cohort.json').read_text())
        if any(cohort[k] != old[k] for k in ['n_pairs', 'n_perturbations', 'n_genes', 'pair_hash']):
            raise ValueError('Sensitivity evaluation cohort differs from r=1')
    # Categorical keys preserve the shared overlap implementation while avoiding repeated object comparisons.
    for key in ['pert', 'gene']:
        dtype = pd.CategoricalDtype(sorted(truth[key].unique()))
        pred_de[key], truth[key] = pred_de[key].astype(dtype), truth[key].astype(dtype)
    values = compute_all_metrics_from_dfs(pred_de, truth, pred, real, skip_wasserstein=False)
    extra, _ = curve_metrics(aligned.label.to_numpy(), scores_from_de_stats(aligned.log2FC.to_numpy(), aligned.p_value.to_numpy()), curves=False)
    values.update(extra)
    if reference:
        expected = summary_row(model, ds)
        for key, value in values.items():
            if key in expected and pd.notna(expected[key]) and not np.isclose(value, expected[key], rtol=1e-6, atol=1e-8):
                raise ValueError(f'Existing r=1 metrics mismatch: {model}/{ds} {key}: {value} != {expected[key]}')
        cohort['existing_r1_metrics_reproduced'] = True
    cohort.update(model=model, dataset=ds, r=ratio, filters_applied_before_all_metrics=True,
        truth_source=str(DATA / f'csv/split1/DE_DOC_{DATASETS[ds]}_splitted.csv'),
        common_genes_source=str(DATA / 'common_gene_universe.csv') if task(model) == 'cross' else None,
        dropped_perts_source=str(DATA / 'split1_metrics/dropped_test_perts.json') if task(model) == 'cross' else None,
        prediction_source=stamp(obj_path), predicted_de_source=stamp(de_path),
        common_genes_sha256=small_hash(DATA / 'common_gene_universe.csv'),
        drops_sha256=small_hash(DATA / 'split1_metrics/dropped_test_perts.json'))
    write_report(destination / 'evaluation_cohort.json', cohort)
    row = dict(model=model, task=task(model), dataset=ds, calibration='sparsity', split='combined',
        perturbation_split='split1', STATE_eval_set=task(model) == 'cross', r=ratio, **values)
    pd.DataFrame([row]).to_csv(destination / 'metrics_combined.csv', index=False, float_format='%.17g')
    print(json.dumps(row), flush=True)


def reference_check(model, ds):
    destination = folder(model, ds, 1.)
    destination.mkdir(parents=True, exist_ok=True)
    original = load_expression(model, ds)
    genes = original.var_names.tolist()
    z, n_ctrl, records = zero_rates(model, ds, genes)
    path, _ = reference_paths(model, ds)
    old = align(ad.read_h5ad(path), genes, model)
    if not original.obs.gene.astype(str).equals(old.obs.gene.astype(str)):
        # Cell identity, not within-perturbation ordinal matching, governs any reorder.
        if not original.obs_names.is_unique or not old.obs_names.is_unique or set(original.obs_names) != set(old.obs_names):
            raise ValueError('Existing r=1 object cell axis cannot be aligned')
        old = old[original.obs_names].copy()
    mask = ~controls_mask(original)
    indices = np.unique(np.r_[np.linspace(0, len(genes)-1, min(32, len(genes)), dtype=int), np.argmax(z), np.argmin(z)])
    before = original.X[:, indices].toarray() if sparse.issparse(original.X) else np.array(original.X[:, indices])
    observed = old.X[:, indices].toarray() if sparse.issparse(old.X) else np.asarray(old.X[:, indices])
    calibrate_matrix(before, mask, z[indices], 1.)
    if not np.array_equal(before, observed):
        raise ValueError('r=1 calibration does not reproduce the existing object on checked genes')
    report = dict(model=model, dataset=ds, r=1., existing_object=str(path), checked_genes=[genes[i] for i in indices],
        original_rule_matches_existing_object=True, n_calibration_controls=n_ctrl, calibration_control_sources=records,
        n_saturated_genes=0, target_controls_unchanged=True)
    write_report(destination / 'calibration_report.json', report)
    del original, old, before, observed
    gc.collect()
    evaluate(model, ds, 1., reference=True)


def validate():
    rng = np.random.default_rng(305)
    X = rng.normal(size=(24, 6)).astype(np.float32)
    X[:8] = rng.choice([0., 0., 0., 1.], size=(8, 6))
    X[:8, 0] = 0
    mask = np.r_[np.zeros(8, bool), np.ones(16, bool)]
    z = (X[:8] == 0).mean(axis=0)
    for r in [.4, .6, .8, 1.]:
        obj = ad.AnnData(X.copy(), obs=pd.DataFrame({'gene': ['ctrl']*8 + ['P']*16}))
        expected = calibrate_zeros(obj, 'gene', 'ctrl', r).X
        actual = X.copy()
        calibrate_matrix(actual, mask, z, r)
        assert np.array_equal(actual, expected), r
    saturated = X.copy()
    details = calibrate_matrix(saturated, mask, z, 1.2)
    assert np.array_equal(saturated[:8], X[:8])
    assert (saturated[mask, 0] == 0).all() and details[0, 2] == 1 and details[0, 1] > 1
    # Exercise real DE calling and metric interfaces without any full-data job.
    tiny = ad.AnnData(np.abs(rng.normal(size=(18, 4))).astype(np.float32),
        obs=pd.DataFrame({'gene': ['ctrl']*6 + ['A']*6 + ['B']*6}),
        var=pd.DataFrame({'gene_name': ['g1','g2','g3','g4']}, index=['g1','g2','g3','g4']))
    tiny.X[6:12, 0] = 10
    tiny.X[6:12, 1] = 0
    truth = compute_de_statistics(tiny, control_key='ctrl', target_col='gene', gene_row='gene_name')
    scores_from_de_stats(truth.log2FC.to_numpy(), truth.p_value.to_numpy())
    values = compute_all_metrics_from_dfs(truth, truth, tiny, tiny, skip_wasserstein=False)
    assert values['accuracy'] == 1 and values['mae'] == 0 and values['w1_mean'] == 0
    for m, d in CASES:
        for p in source_paths(m, d) + source_paths(m, d, 'real') + control_sources(m, d) + list(reference_paths(m, d)):
            if not p.is_file():
                raise FileNotFoundError(p)
        summary_row(m, d)
    print('PASS: original r<=1 rule, cap at r=1.2, unchanged controls, DE/metric interfaces, all input paths and r=1 summary rows.')
    write_report(OUT / 'validation.json', dict(status='passed', ratios_tested=[.4,.6,.8,1.,1.2],
        original_rule_matches=True, controls_unchanged=True, saturated_genes_zero=True, all_source_paths_exist=True))


def collect():
    rows = []
    for model, ds in CASES:
        for ratio in [1., *RATIOS]:
            destination = folder(model, ds, ratio)
            record = json.loads((destination / 'evaluation_cohort.json').read_text())
            if record['drops_sha256'] != small_hash(DATA / 'split1_metrics/dropped_test_perts.json') or record['common_genes_sha256'] != small_hash(DATA / 'common_gene_universe.csv'):
                raise ValueError('Evaluation filter changed')
            row = pd.read_csv(destination / 'metrics_combined.csv', float_precision='round_trip')
            assert len(row) == 1 and row.iloc[0]['r'] == ratio and row.iloc[0].model == model and row.iloc[0].dataset == ds
            rows.append(row)
    result = pd.concat(rows, ignore_index=True)
    assert len(result) == 60 and not result.duplicated(['model','dataset','r']).any()
    result.to_csv(OUT / 'metrics_sensitivity.csv', index=False, float_format='%.17g')
    print(f'Saved 60 verified rows: {OUT / "metrics_sensitivity.csv"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['validate','reference','prepare','de','metrics','collect'])
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.stage == 'validate':
        validate()
    elif args.stage == 'collect':
        collect()
    elif args.stage == 'reference':
        reference_check(*CASES[args.index])
    else:
        model, ds, ratio = JOBS[args.index]
        if args.stage == 'prepare':
            prepare(model, ds, ratio)
        elif args.stage == 'de':
            de(model, ds, ratio, args.workers)
        else:
            evaluate(model, ds, ratio)


if __name__ == '__main__':
    main()
