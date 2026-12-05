"""
step3_DE.py  (perturbQA_zero_shot)
====================================
Compute DE statistics on zero-shot STATE predictions for perturbQA.

Output:
  STATE/perturbQA_zero_shot/results/{pred_ds}/de_zeroshot_pred.csv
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
args = parser.parse_args()

pred_ds  = args.pred_ds
out_dir  = f'STATE/perturbQA_zero_shot/results/{pred_ds}'
pred_dir = f'{out_dir}/eval_best.ckpt'
gene_universe = pd.read_csv('/projects/ychen756/project_perturb_data/perturbqa_metrics/common_gene_universe_QA.csv')


def load_pred(path):
    adata = sc.read_h5ad(path)
    adata.var['gene_name'] = gene_universe['gene_name'].values
    return adata


print(f"\n{'='*60}")
print(f"PerturbQA Zero-shot DE — held-out cell line: {pred_ds.upper()}")
print(f"Predictions: eval_best.ckpt/adata_pred.h5ad")
print('='*60)

adata = load_pred(f'{pred_dir}/adata_pred.h5ad')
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
print(f"Saved {len(df)} rows -> {out_path}")
