"""Predict the held-out split2 calibration + test set with the split1 zero-shot checkpoint."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'STATE'))
import anndata as ad
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import numpy as np
import toml
import yaml
import torch
from preprocessing.data_utility import resolve_repeats
from zero_shot_common import CONTROL, write_tomls, check_coverage, check_maps

DATASETS = {'k562': 'K562', 'rpe1': 'RPE1', 'hepg2': 'HepG2', 'jurkat': 'Jurkat'}
STATE_SPLIT2_DROPS = Path(__file__).with_name('dropped_perts_split2_state.json')


def select_evaluation(frame, dropped):
    return frame.loc[frame.split_calib.isin(['calibration', 'test']) &
                     ~frame.pert.isin(dropped), 'pert'].unique().tolist()


def stage_checkpoint(source, destination, prediction_toml):
    """Copy only the location config; reference the original learned artifacts read-only."""
    destination.mkdir(parents=True, exist_ok=True)
    links = ['pert_onehot_map.pt', 'batch_onehot_map.pkl',
             'cell_type_onehot_map.pkl', 'var_dims.pkl', 'checkpoints/best.ckpt']
    for relative in links:
        original = source / relative
        if not original.is_file():
            raise FileNotFoundError(original)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() and target.resolve() == original.resolve():
            continue
        if target.exists() or target.is_symlink():
            raise FileExistsError(f'Refusing to replace {target}')
        target.symlink_to(original.resolve())
    # cell_load opens its saved TOML during load_state(), before STATE's --toml override.
    # Rebase this metadata copy so neither the old directory nor node-local /tmp is needed.
    state = torch.load(source / 'data_module.torch', map_location='cpu', weights_only=False)
    state['toml_config_path'] = str(prediction_toml.resolve())
    torch.save(state, destination / 'data_module.torch')
    with open(source / 'config.yaml') as handle:
        config = yaml.safe_load(handle)
    config['output_dir'] = str(destination.parent.resolve())
    config['name'] = destination.name
    config['data']['kwargs']['toml_config_path'] = str(prediction_toml.resolve())
    with open(destination / 'config.yaml', 'w') as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def prepare(args):
    dataset = args.pred_ds
    base = args.output_root.resolve()
    source = base / 'result_split1' / dataset
    destination = base / 'result_split2' / dataset
    if (destination / 'eval_best.ckpt' / 'adata_pred.h5ad').exists():
        raise FileExistsError(f'Split2 predictions already exist: {destination}')
    train_path = base / 'result_split1/training_data' / f'{dataset}_zeroshot_train_lines.h5ad'
    with open(base / 'result_split1/training_data' / f'{dataset}_zeroshot_train.toml') as handle:
        train_config = toml.load(handle)
    val_perts = {key.removeprefix('train_lines.'): value['val']
                 for key, value in train_config['fewshot'].items()}
    reference = ad.read_h5ad(train_path, backed='r')
    reference_var = reference.var.copy()
    reference.file.close()
    split = pd.read_csv(args.data_dir / 'csv/split2' /
                        f'DE_DOC_{DATASETS[dataset]}_splitted.csv', usecols=['pert', 'split_calib'])
    with open(args.data_dir / 'split2_metrics/dropped_test_perts_split2.json') as handle:
        shared_dropped = json.load(handle)[dataset]
    with open(STATE_SPLIT2_DROPS) as handle:
        state_dropped = json.load(handle)[dataset]
    dropped = sorted(set(shared_dropped) | set(state_dropped))
    print(f'{dataset}: shared split2 drops={len(set(shared_dropped))}; '
          f'STATE-specific validation-only drops={sorted(set(state_dropped))}')
    perts = select_evaluation(split, dropped)

    raw = sc.read_h5ad(args.data_dir / 'h5ad_objects' / f'{DATASETS[dataset]}_raw.h5ad')
    raw.var['gene_id'] = raw.var.index
    raw.var['gene_name'] = raw.var['gene_name'].astype(str)
    raw = resolve_repeats(raw, gene_row='gene_name')
    raw.var = raw.var.set_index('gene_name')
    raw.obs['cell_line'] = dataset
    heldout = raw[raw.obs.gene.isin(perts + [CONTROL]), reference_var.index].copy()
    del raw
    actual = set(heldout.obs.gene.astype(str)) - {CONTROL}
    if actual != set(perts) or CONTROL not in set(heldout.obs.gene.astype(str)):
        raise ValueError(f'Missing held-out perturbations or controls: {set(perts) - actual}')
    data_dir = base / 'result_split2/training_data'
    data_dir.mkdir(parents=True, exist_ok=True)
    heldout_path = data_dir / f'{dataset}_zeroshot_heldout.h5ad'
    # Match write_curated() without reading or rewriting the original training matrix.
    heldout.var = reference_var.copy()
    heldout.obs_names_make_unique()
    heldout.obs.index.name = 'cell_id'
    heldout.obs['cell_barcode'] = heldout.obs_names
    for col in ('gene', 'cell_line'):
        heldout.obs[col] = heldout.obs[col].astype('category').cat.remove_unused_categories()
    sc.pp.normalize_total(heldout, target_sum=1e4, key_added='size_factors')
    sc.pp.log1p(heldout)
    heldout.X = sp.csr_matrix(heldout.X).astype(np.float32)
    heldout.write_h5ad(heldout_path)
    del heldout
    train_toml = data_dir / f'{dataset}_zeroshot_train.toml'
    predict_toml = data_dir / f'{dataset}_zeroshot_predict.toml'
    write_tomls(str(train_path), str(heldout_path), dataset, val_perts,
                str(train_toml), str(predict_toml))
    destination.mkdir(parents=True, exist_ok=True)
    check_coverage(str(train_path), str(heldout_path), val_perts,
                   str(destination / 'coverage_check.json'))
    check_maps(str(source), str(predict_toml))
    stage_checkpoint(source, destination, predict_toml)
    with open(destination / 'prediction_source.json', 'w') as handle:
        json.dump({'checkpoint': str(source / 'checkpoints/best.ckpt'),
                   'training_split': 'split1', 'evaluation_split': 'split2',
                   'evaluation_perts': perts, 'dropped_perts': dropped,
                   'shared_dropped_perts': sorted(set(shared_dropped)),
                   'state_split2_extra_dropped_perts': sorted(set(state_dropped)),
                   'state_split2_drop_file': str(STATE_SPLIT2_DROPS.resolve()),
                   'training_toml': str(base / 'result_split1/training_data' /
                                        f'{dataset}_zeroshot_train.toml')}, handle, indent=2)
    return destination, predict_toml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pred_ds', required=True, choices=DATASETS)
    parser.add_argument('--data_dir', type=Path, default=Path('/projects/ychen756/project_perturb_data'))
    parser.add_argument('--output_root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    destination, predict_toml = prepare(args)
    if args.prepare_only:
        return
    env = os.environ.copy()
    env['WANDB_MODE'] = 'disabled'
    env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    subprocess.run(['state', 'tx', 'predict', '--output-dir', str(destination),
                    '--toml', str(predict_toml), '--checkpoint', 'best.ckpt',
                    '--profile', 'anndata', '--predict-only'], check=True, env=env)
    print(f'Split2 predictions saved: {destination}/eval_best.ckpt/')


if __name__ == '__main__':
    main()
