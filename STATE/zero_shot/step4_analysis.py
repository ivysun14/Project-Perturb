"""
step4_analysis.py  (zero_shot)
================================
Compute benchmark metrics for zero-shot STATE predictions.

Evaluation space
----------------
Ground truth: pred_ds calib + test perts (split_calib in {'calibration', 'test'})
              — inner-joined with the perts actually predicted (some dropped due to
              unseen vocab; see dropped_perts_{pred_ds}_zeroshot.json)
Predictions:  STATE/zero_shot/result_split1/{pred_ds}/de_zeroshot_pred.csv
              STATE/zero_shot/result_split1/{pred_ds}/eval_best.ckpt/adata_pred.h5ad

Output:
  STATE/zero_shot/result_split1/{pred_ds}/STATE_zeroshot_metric_{pred_ds}.csv
"""

import os
import sys
import argparse

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_root = os.path.abspath('.')
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, 'majority_vote'))

import pandas as pd
import scanpy as sc
from metrics.perturb_metrics import compute_all_metrics_from_dfs
from metrics.curve_metrics import curve_metrics, scores_from_de_stats, plot_curves

ds_list = ['k562', 'rpe1', 'hepg2', 'jurkat']

parser = argparse.ArgumentParser()
parser.add_argument('--task_id', type=int, required=True, choices=range(len(ds_list)))
parser.add_argument('--split', choices=['split1', 'split2'], default='split1')
parser.add_argument('--curves-only', action='store_true',
                    help='Add curve metrics to an existing metric CSV without recomputing its other metrics')
args = parser.parse_args()
pred_ds = ds_list[args.task_id]

ds_csv = {
    'k562':   '/projects/ychen756/project_perturb_data/csv/split1/DE_DOC_K562_splitted.csv',
    'rpe1':   '/projects/ychen756/project_perturb_data/csv/split1/DE_DOC_RPE1_splitted.csv',
    'hepg2':  '/projects/ychen756/project_perturb_data/csv/split1/DE_DOC_HepG2_splitted.csv',
    'jurkat': '/projects/ychen756/project_perturb_data/csv/split1/DE_DOC_Jurkat_splitted.csv',
}

ds_csv = {ds: path.replace('/split1/', f'/{args.split}/') for ds, path in ds_csv.items()}
results_dir = f'STATE/zero_shot/result_{args.split}/{pred_ds}'
pred_dir    = f'{results_dir}/eval_best.ckpt'
print(f'\n{pred_ds} / zero-shot (calib+test evaluation)')

# Ground truth: calib + test perts
truth_columns = ['pert', 'gene', 'label', 'split_calib'] if args.curves_only else None
read_options = {'dtype': {'pert': 'category', 'gene': 'category'}} if args.curves_only else {}
truth_df   = pd.read_csv(ds_csv[pred_ds], usecols=truth_columns, **read_options)
common_genes = set(pd.read_csv('/projects/ychen756/project_perturb_data/common_gene_universe.csv')['gene_name'])
real_de_df = truth_df[truth_df['split_calib'].isin(['calibration', 'test']) &
                       truth_df['gene'].isin(common_genes)]
prediction_columns = ['pert', 'gene', 'log2FC', 'p_value'] if args.curves_only else None
pred_de_df = pd.read_csv(f'{results_dir}/de_zeroshot_pred.csv', usecols=prediction_columns, **read_options)
out_path = f'{results_dir}/STATE_zeroshot_metric_{pred_ds}.csv'
if args.curves_only:
    results_df = pd.read_csv(out_path, float_precision='round_trip')
    if len(results_df) != 1 or results_df.iloc[0]['pred_ds'] != pred_ds:
        raise ValueError('Expected one existing metric row for the selected dataset')
else:
    pred_ad = sc.read_h5ad(f'{pred_dir}/adata_pred.h5ad')
    real_ad = sc.read_h5ad(f'{pred_dir}/adata_real.h5ad')
    pred_ad.obs['gene'] = pred_ad.obs['gene'].replace('non-targeting', 'ctrl')
    real_ad.obs['gene'] = real_ad.obs['gene'].replace('non-targeting', 'ctrl')
    metrics = compute_all_metrics_from_dfs(
        pred_de_df=pred_de_df,
        real_de_df=real_de_df,
        pred_ad=pred_ad,
        real_ad=real_ad,
    )
    results_df = pd.DataFrame([{'pred_ds': pred_ds, **metrics}])

# Use the same paired DE scores and ranking convention as Scouter/TranScouter.
aligned = real_de_df[['pert', 'gene', 'label']].merge(
    pred_de_df[['pert', 'gene', 'log2FC', 'p_value']],
    on=['pert', 'gene'], how='inner', validate='one_to_one')
scores = scores_from_de_stats(aligned.log2FC.to_numpy(), aligned.p_value.to_numpy())
extra, curves = curve_metrics(aligned.label.to_numpy(), scores)
for name, value in extra.items():
    results_df[name] = value
plot_curves(extra, curves, f'STATE zero-shot, {pred_ds} ({args.split}, calib+test)',
            f'{results_dir}/{pred_ds}_curves_combined')
results_df.to_csv(out_path, index=False)
print(f'\nSaved → {out_path}')
print(results_df.to_string())
