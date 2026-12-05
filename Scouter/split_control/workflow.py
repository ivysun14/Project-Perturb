"""Full-data Scouter control holdout, using the unchanged training backend."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import anndata as ad
import pandas as pd

from Scouter.workflow import CSV_NAMES, prepare_splits

REPO = Path(__file__).resolve().parents[2]
DEFAULT_RESULT = Path(__file__).resolve().parent / 'result_k562_seed42'


def prepare_control_splits(adata, embeddings, partitions, control_csv):
    assignments = pd.read_csv(control_csv, dtype=str)
    if set(assignments.columns) != {'cell_id', 'assignment'}:
        raise ValueError('Control CSV must have cell_id and assignment columns')
    if assignments.isna().any().any() or not assignments.cell_id.is_unique:
        raise ValueError('Control assignments must have unique, nonmissing cell IDs')
    if set(assignments.assignment) != {'train_pool', 'test'}:
        raise ValueError('Control assignments must contain train_pool and test only')
    counts = assignments.assignment.value_counts()
    if abs(int(counts['train_pool']) - int(counts['test'])) > 1:
        raise ValueError('Expected a 50/50 control split')
    actual_ids = set(adata.obs_names[adata.obs.gene == 'ctrl'])
    if not adata.obs_names.is_unique or set(assignments.cell_id) != actual_ids:
        raise ValueError('Control CSV must exactly cover the input control cells')

    data, actual = prepare_splits(adata, embeddings, partitions)
    test_ids = set(assignments.loc[assignments.assignment == 'test', 'cell_id'])
    heldout = data.test_adata[data.test_adata.obs_names.isin(test_ids)].copy()
    # Remove held-out controls from every model data object before construction/fit.
    for name in ['adata', 'train_adata', 'val_adata', 'test_adata']:
        value = getattr(data, name)
        setattr(data, name, value[~value.obs_names.isin(test_ids)].copy())
    return data, actual, heldout, assignments


def use_evaluation_controls(data, model, heldout):
    """Call only after fitting: prediction inputs and saved baselines use test controls."""
    perturbed = data.test_adata[data.test_adata.obs.gene != 'ctrl']
    data.test_adata = ad.concat([heldout, perturbed], join='inner', merge='same')
    model.test_adata = data.test_adata
    model.ctrl_adata = heldout


def write_config(root, args, dataset, assignments, torch_seed):
    root = Path(root)
    assignments.to_csv(root / 'control_manifest.csv', index=False)
    truth = Path(args.data_dir) / 'csv' / args.split / f'DE_DOC_{CSV_NAMES[dataset]}_splitted.csv'
    config = dict(
        dataset=dataset, experiment='full_data_split_control', perturbation_split=args.split,
        control_csv=str(Path(args.control_split_csv).resolve()),
        control_csv_sha256=hashlib.sha256(Path(args.control_split_csv).read_bytes()).hexdigest(),
        control_counts={k: int(v) for k, v in assignments.assignment.value_counts().items()},
        truth_csv=str(truth.resolve()), ground_truth_controls='all_original_controls',
        prediction_controls='test', evaluation_expression_controls='test',
        training_and_internal_validation_controls='train_pool',
        internal_split_seed=1, internal_validation_ratio=.2, prediction_seed=24,
        torch_initial_seed=torch_seed, normalization='CP10k then log1p before splitting',
        checkpoint_policy='unchanged manuscript backend', test_run=args.test_run,
    )
    (root / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')


def run_stage(stage):
    parser = argparse.ArgumentParser(description='Full-data K562 Scouter split-control experiment')
    parser.add_argument('--split', choices=['split1', 'split2'], default='split1')
    parser.add_argument('--data_dir', default='/projects/ychen756/project_perturb_data')
    parser.add_argument('--control_csv')
    parser.add_argument('--result_dir')
    parser.add_argument('--test_run', action='store_true')
    args = parser.parse_args()
    root = Path(args.result_dir).resolve() if args.result_dir else DEFAULT_RESULT
    if args.split != 'split1' and root == DEFAULT_RESULT:
        parser.error('--split split2 requires a separate --result_dir')
    if args.test_run:
        root = root / 'testrun'
    common = ['--split', args.split, '--result_dir', str(root)]
    if args.test_run:
        common += ['--test_run']
    if stage == 1:
        control_csv = args.control_csv or str(Path(args.data_dir) / 'split_control_metrics/controls.csv')
        commands = [('step01_scouter_train_full.py', ['0', '--data_dir', args.data_dir,
                                                      '--control_split_csv', control_csv])]
    elif stage == 2:
        commands = [('step02_scouter_eval_full.py', [str(i)]) for i in [6, 7]]
    else:
        commands = [('step03_scouter_metric_full.py', ['--task_id', '0', '--data_dir', args.data_dir])]
    for filename, options in commands:
        subprocess.run([sys.executable, '-u', str(REPO / 'Scouter' / filename), *options, *common],
                       cwd=REPO, check=True)
