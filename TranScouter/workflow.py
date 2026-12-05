"""Output layout and evaluation helpers; model implementation remains upstream."""
from pathlib import Path

DATASETS = ['k562', 'rpe1', 'hepg2', 'jurkat']
CSV_NAME = dict(zip(DATASETS, ['K562', 'RPE1', 'HepG2', 'Jurkat']))
DATA_DIR = Path('/projects/ychen756/project_perturb_data')


def output_dir(split='split1', test_run=False, output_root=None):
    if split not in ('split1', 'split2'):
        raise ValueError(f'Unknown split: {split}')
    root = Path(output_root) if output_root else Path(__file__).resolve().parent
    return root / f'result_{split}' / ('testrun' if test_run else '')


def evaluation_perts(frame):
    groups = {s: frame.loc[frame.split_calib == label, 'pert'].unique().tolist()
              for s, label in [('calib', 'calibration'), ('test', 'test')]}
    if set(groups['calib']) & set(groups['test']):
        raise ValueError('Calibration and test perturbations overlap')
    return groups


def combine_expression(test, calib):
    import anndata as ad
    if not test.var_names.equals(calib.var_names):
        raise ValueError('Calibration and test gene order differs')
    a = set(test.obs.loc[test.obs.gene != 'ctrl', 'gene'])
    b = set(calib.obs.loc[calib.obs.gene != 'ctrl', 'gene'])
    if a & b:
        raise ValueError('Calibration and test perturbations overlap')
    combined = ad.concat([test, calib[calib.obs.gene != 'ctrl']], join='inner')
    combined.var = test.var.copy()
    combined.obs_names_make_unique()
    return combined


def save_combined(prediction_dir, dataset):
    import scanpy as sc
    for kind in ('pred', 'real'):
        test = sc.read_h5ad(prediction_dir / f'{dataset}_test_{kind}.h5ad')
        calib = sc.read_h5ad(prediction_dir / f'{dataset}_calib_{kind}.h5ad')
        combine_expression(test, calib).write_h5ad(
            prediction_dir / f'{dataset}_testcalib_{kind}.h5ad')


def filter_evaluation(pred_de, real_de, pred_ad, real_ad, genes, dropped):
    """Apply the same measured genes and eligible perturbations to all metric inputs."""
    genes, dropped = set(genes), set(dropped) - {'ctrl'}
    pred_de = pred_de[pred_de.gene.isin(genes) & ~pred_de.pert.isin(dropped)].copy()
    real_de = real_de[real_de.gene.isin(genes) & ~real_de.pert.isin(dropped)].copy()
    def gene_names(adata):
        return (adata.var['gene_name'] if 'gene_name' in adata.var
                else adata.var_names).astype(str)
    pred_names, real_names = gene_names(pred_ad), gene_names(real_ad)
    ordered = [g for g in pred_names if g in genes]
    if len(ordered) != len(genes) or len(set(ordered)) != len(ordered):
        raise ValueError('Prediction must contain each common gene exactly once')
    import pandas as pd
    real_index = pd.Index(real_names)
    positions = real_index.get_indexer(ordered)
    if (positions < 0).any():
        raise ValueError('Real expression is missing common genes')
    pred_ad = pred_ad[~pred_ad.obs.gene.isin(dropped), pred_names.isin(genes)].copy()
    real_ad = real_ad[~real_ad.obs.gene.isin(dropped), positions].copy()
    return pred_de, real_de, pred_ad, real_ad
