import os
from pathlib import Path
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root, resolved from this file's location
import sys
import argparse
os.chdir(_REPO)
_root = os.path.abspath('.')
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, 'majority_vote'))
import pandas as pd
import scanpy as sc
import anndata as ad
from metrics.perturb_metrics import compute_all_metrics_from_dfs
from metrics.curve_metrics import curve_metrics, scores_from_de_stats, plot_curves
from Scouter.workflow import output_dir, combine_expression

ds_list = ['k562', 'rpe1', 'hepg2', 'jurkat']

parser = argparse.ArgumentParser()
parser.add_argument('--task_id', type=int, required=True, choices=range(len(ds_list)))
parser.add_argument("--split", choices=['split1', 'split2'], default="split1")
parser.add_argument('--test_run', action='store_true')
parser.add_argument('--output_root', help='Parent folder for result_split1/result_split2')
parser.add_argument('--result_dir', help='Exact result directory (overrides --output_root)')
parser.add_argument('--data_dir', default='/projects/ychen756/project_perturb_data')
args = parser.parse_args()
ds_list = [ds_list[args.task_id]]
CSV_NAME = {'k562': 'K562', 'rpe1': 'RPE1', 'hepg2': 'HepG2', 'jurkat': 'Jurkat'}
root = Path(args.result_dir) if args.result_dir else output_dir(args.split, args.test_run, args.output_root)
ds_csv = {d: f'{args.data_dir}/csv/{args.split}/DE_DOC_{n}_splitted.csv' for d, n in CSV_NAME.items()}
metrics_dir = root / 'metrics'
metrics_dir.mkdir(parents=True, exist_ok=True)

truth_df = {ds: pd.read_csv(ds_csv[ds]) for ds in ds_list}

results = {}
for ds in ds_list:
    pred_dir = root / 'prediction' / ds
    de_dir = root / 'de_label' / ds

    pred_ad = {s: sc.read_h5ad(f'{pred_dir}/{ds}_{s}_pred.h5ad') for s in ['calib', 'test']}
    real_ad = {s: sc.read_h5ad(f'{pred_dir}/{ds}_{s}_real.h5ad') for s in ['calib', 'test']}
    pred_de = {s: pd.read_csv(f'{de_dir}/{ds}-{s}.csv')          for s in ['calib', 'test']}
    real_de = {
        'calib': truth_df[ds][truth_df[ds]['split_calib'] == 'calibration'],
        'test':  truth_df[ds][truth_df[ds]['split_calib'] == 'test'],
    }

    combined_pred_ad = combine_expression(pred_ad['calib'], pred_ad['test'])
    combined_real_ad = combine_expression(real_ad['calib'], real_ad['test'])
    pred_de['combined'] = pd.concat([pred_de['calib'], pred_de['test']], ignore_index=True)
    real_de['combined'] = pd.concat([real_de['calib'], real_de['test']], ignore_index=True)
    pred_ad['combined'] = combined_pred_ad
    real_ad['combined'] = combined_real_ad

    for split in ['calib', 'test', 'combined']:
        print(f'\n{ds} / {split}')
        results[(ds, split)] = compute_all_metrics_from_dfs(
            pred_de_df = pred_de[split],
            real_de_df = real_de[split],
            pred_ad    = pred_ad[split],
            real_ad    = real_ad[split],
        )
        aligned = real_de[split][['pert', 'gene', 'label']].merge(
            pred_de[split][['pert', 'gene', 'log2FC', 'p_value']],
            on=['pert', 'gene'], how='inner', validate='one_to_one')
        scores = scores_from_de_stats(aligned.log2FC.to_numpy(), aligned.p_value.to_numpy())
        extra, curves = curve_metrics(aligned.label.to_numpy(), scores)
        results[(ds, split)].update(extra)
        plot_curves(extra, curves, f'Scouter, {ds} ({args.split}, {split})',
                    str(metrics_dir / f'{ds}_curves_{split}'))

ds = ds_list[0]
results_df = pd.DataFrame(results).T
results_df.index.names = ['dataset', 'split']
out_path = metrics_dir / f'scouter_metric_{ds}.csv'
results_df.to_csv(out_path)
print(f'\nSaved to {out_path}')
print(results_df.to_string())
