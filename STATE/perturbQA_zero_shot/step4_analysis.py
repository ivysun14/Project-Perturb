"""
step4_analysis.py  (perturbQA_zero_shot)
==========================================
Evaluate zero-shot STATE predictions on perturbQA test perts.

Output:
  STATE/perturbQA_zero_shot/results/{pred_ds}/STATE_perturbqa_zeroshot_metric_{pred_ds}.csv
"""

import os
import sys
import json
import argparse

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.abspath('.'))
sys.path.insert(0, os.path.join(os.path.abspath('.'), 'majority_vote'))

import pandas as pd
import scanpy as sc
from metrics.perturb_metrics import compute_all_metrics_from_dfs

DS_LIST = ['k562', 'rpe1', 'hepg2', 'jurkat']
DS_CSV  = {
    'k562':   '/projects/ychen756/project_perturb_data/csv/split1/DE_DOC_K562_splitted.csv',
    'rpe1':   '/projects/ychen756/project_perturb_data/csv/split1/DE_DOC_RPE1_splitted.csv',
    'hepg2':  '/projects/ychen756/project_perturb_data/csv/split1/DE_DOC_HepG2_splitted.csv',
    'jurkat': '/projects/ychen756/project_perturb_data/csv/split1/DE_DOC_Jurkat_splitted.csv',
}
QA_DIR            = '/projects/ychen756/project_perturb_data/perturbqa_datasets'
GENE_UNIVERSE_CSV = '/projects/ychen756/project_perturb_data/perturbqa_metrics/common_gene_universe_QA.csv'

parser = argparse.ArgumentParser()
parser.add_argument('--task_id', type=int, required=True, choices=range(len(DS_LIST)))
args = parser.parse_args()
pred_ds = DS_LIST[args.task_id]

pred_dir = f'STATE/perturbQA_zero_shot/results/{pred_ds}/eval_best.ckpt'
de_dir   = f'STATE/perturbQA_zero_shot/results/{pred_ds}'

print(f'\n{pred_ds} / perturbQA zero-shot (test split evaluation)')

dropped_json = '/projects/ychen756/project_perturb_data/perturbqa_metrics/dropped_test_perts_QA.json'
with open(dropped_json) as f:
    dropped_perts = set(json.load(f)[pred_ds])

common_genes = set(pd.read_csv(GENE_UNIVERSE_CSV).iloc[:, 0])
print(f"  Dropping {len(dropped_perts)} perts; common gene universe: {len(common_genes)} genes")

# Ground truth: exact QA test (pert, gene) pairs, dropped perts excluded, restricted to common genes
qa_de   = pd.read_csv(f'{QA_DIR}/{pred_ds}-de.csv')
qa_test = qa_de[qa_de['split'] == 'test'].copy()
qa_test = qa_test[~qa_test['pert'].isin(dropped_perts)]
qa_test = qa_test[qa_test['gene'].isin(common_genes)]
qa_test['_key'] = qa_test['pert'] + '|||' + qa_test['gene']
test_key_set = set(qa_test['_key'])
print(f"  Eval pairs (no dropped perts, common genes): {len(test_key_set)}, "
      f"perts: {qa_test['pert'].nunique()}, genes: {qa_test['gene'].nunique()}")

full_truth_df = pd.read_csv(DS_CSV[pred_ds])
full_truth_df['_key'] = full_truth_df['pert'] + '|||' + full_truth_df['gene']
real_de_df = full_truth_df[full_truth_df['_key'].isin(test_key_set)].drop(columns='_key').copy()
print(f"  DE_DOC rows matched: {len(real_de_df)}")

pred_de_df = pd.read_csv(f'{de_dir}/de_zeroshot_pred.csv')
pred_de_df = pred_de_df[~pred_de_df['pert'].isin(dropped_perts)]

pred_ad = sc.read_h5ad(f'{pred_dir}/adata_pred.h5ad')
real_ad = sc.read_h5ad(f'{pred_dir}/adata_real.h5ad')

pred_ad.obs['gene'] = pred_ad.obs['gene'].replace('non-targeting', 'ctrl')
real_ad.obs['gene'] = real_ad.obs['gene'].replace('non-targeting', 'ctrl')

pred_ad = pred_ad[~pred_ad.obs['gene'].isin(dropped_perts)].copy()
real_ad = real_ad[~real_ad.obs['gene'].isin(dropped_perts)].copy()
print(f"  pred_ad: {pred_ad.n_obs} cells, real_ad: {real_ad.n_obs} cells")

metrics = compute_all_metrics_from_dfs(
    pred_de_df=pred_de_df,
    real_de_df=real_de_df,
    pred_ad=pred_ad,
    real_ad=real_ad,
)

results_df = pd.DataFrame([{'pred_ds': pred_ds, **metrics}])
out_path   = f'{de_dir}/STATE_perturbqa_zeroshot_metric_{pred_ds}.csv'
results_df.to_csv(out_path, index=False)
print(f'\nSaved -> {out_path}')
print(results_df.to_string())
