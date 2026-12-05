"""
step3_DE.py  (zero_shot)
=========================
Compute DE statistics on zero-shot STATE predictions.

Unlike the few-shot (full) pipeline, there is only one prediction output:
  eval_best.ckpt/adata_pred.h5ad  — calib + test perts of pred_ds

Output:
  STATE/zero_shot/result_split1/{pred_ds}/de_zeroshot_pred.csv
"""

import os
import sys
import argparse
import pandas as pd
import scanpy as sc

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, '.')
from preprocessing.DE_DOC_stats import compute_de_statistics

parser = argparse.ArgumentParser()
parser.add_argument('--pred_ds', required=True, choices=['k562', 'rpe1', 'hepg2', 'jurkat'])
parser.add_argument('--split', choices=['split1', 'split2'], default='split1')
args = parser.parse_args()

pred_ds = args.pred_ds
out_dir  = f'STATE/zero_shot/result_{args.split}/{pred_ds}'
gene_universe_df = pd.read_csv('/projects/ychen756/project_perturb_data/common_gene_universe.csv', index_col=0)


def load_pred(path):
    adata = sc.read_h5ad(path)
    adata.var['gene_name'] = gene_universe_df['gene_name'].values
    return adata


print(f"\n{'='*60}")
print(f"Zero-shot DE — held-out cell line: {pred_ds.upper()}")
print(f"Predictions: eval_best.ckpt/adata_pred.h5ad")
print('='*60)

adata = load_pred(f'{out_dir}/eval_best.ckpt/adata_pred.h5ad')
print(f"Loaded: {adata.n_obs} cells x {adata.n_vars} genes")

n_pert = (adata.obs['gene'] != 'non-targeting').sum()
n_ctrl = (adata.obs['gene'] == 'non-targeting').sum()
print(f"  Perturbed cells: {n_pert}  |  Control cells: {n_ctrl}")

df = compute_de_statistics(
    adata=adata,
    control_key='non-targeting',
    target_col='gene',
    gene_row='gene_name',
    alpha=0.01,
    log2fc_threshold=0.0,
)
df.insert(0, 'cell_line', pred_ds)

out_path = f'{out_dir}/de_zeroshot_pred.csv'
df.to_csv(out_path, index=False)
print(f"Saved {len(df)} rows → {out_path}")
