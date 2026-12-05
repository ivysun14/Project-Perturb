"""
step1_curation.py  (perturbQA_zero_shot)
=========================================
Curate the data for zero-shot STATE on the PerturbQA subset. Per held-out cell line, two files:
- training lines: all PerturbQA perts (train + test) + control cells of the 3 training cell lines
- held-out line: PerturbQA test perts + control cells of the held-out cell line
  (perts absent from every training line's PerturbQA vocabulary are dropped)

The held-out file is never referenced by the training TOML, so no held-out cell, control
cells included, is used in training (see STATE/zero_shot_common.py).

Output per held-out cell line:
  STATE/perturbQA_zero_shot/training_data/{pred_ds}_perturbqa_zeroshot_train_lines.h5ad
  STATE/perturbQA_zero_shot/training_data/{pred_ds}_perturbqa_zeroshot_heldout.h5ad
"""

import os
import sys
import json
import argparse
import resource
import time
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = '/projects/ychen756/project_perturb_data'
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'STATE'))
from preprocessing.data_utility import resolve_repeats
from zero_shot_common import write_curated

parser = argparse.ArgumentParser()
parser.add_argument('--pred_ds', type=str, default=None, help='Single held-out cell line. If omitted, runs all 4.')
args = parser.parse_args()
started = time.monotonic()

with open(f'{DATA}/perturbqa_metrics/dropped_test_perts_QA.json') as f:
    dropped_perts_by_ds = json.load(f)
DS_LIST = ['k562', 'rpe1', 'hepg2', 'jurkat']
DS_NAME = {'k562': 'K562', 'rpe1': 'RPE1', 'hepg2': 'HepG2', 'jurkat': 'Jurkat'}
QA_DIR = f'{DATA}/perturbqa_datasets'
TRAIN_DATA_DIR = 'STATE/perturbQA_zero_shot/training_data'
os.makedirs(TRAIN_DATA_DIR, exist_ok=True)

common_genes = pd.read_csv(f'{DATA}/perturbqa_metrics/common_gene_universe_QA.csv')['gene_name'].tolist()
print(f"PerturbQA common gene universe: {len(common_genes)} genes")


def scread_uniq_genes(ds):
    source = sc.read_h5ad(f'{DATA}/h5ad_objects/{DS_NAME[ds]}_raw.h5ad', backed='r')
    keep_cells = source.obs['gene'].isin(split_df[ds]['pert'].unique().tolist() + ['non-targeting'])
    keep_genes = source.var['gene_name'].isin(common_genes)
    raw_ad = source[keep_cells, keep_genes].to_memory()
    source.file.close()
    var_df = raw_ad.var.copy()
    var_df['gene_id']   = var_df.index
    var_df['gene_name'] = var_df['gene_name'].astype(str)
    raw_ad.var = var_df
    raw_ad = resolve_repeats(raw_ad, gene_row='gene_name')
    raw_ad.var = raw_ad.var.set_index('gene_name')
    raw_ad.obs['cell_line'] = ds
    return raw_ad


def on_gene_universe(sub_ad, ref_var):
    result = sub_ad[:, common_genes].copy()
    result.var = ref_var.copy()
    return result


split_df    = {ds: pd.read_csv(f'{QA_DIR}/{ds}-de.csv') for ds in DS_LIST}
raw_ad_dict = {ds: scread_uniq_genes(ds) for ds in DS_LIST}

pred_ds_list = [args.pred_ds] if args.pred_ds else DS_LIST
for pred_ds in pred_ds_list:
    print(f"\nProcessing target={pred_ds} ..........................")
    train_ds_list = [ds for ds in DS_LIST if ds != pred_ds]
    ref_var = raw_ad_dict[train_ds_list[0]][:, common_genes].var[['gene_id']].copy()

    # Training cell lines: all QA perts (train + test) + controls
    train_ads = []
    for td in train_ds_list:
        td_perts = split_df[td]['pert'].unique().tolist()
        sub_ad = raw_ad_dict[td][raw_ad_dict[td].obs['gene'].isin(td_perts + ['non-targeting'])].copy()
        print(f"  Training {td}: {len(td_perts)} perts (all QA), {sub_ad.n_obs} cells")
        train_ads.append(on_gene_universe(sub_ad, ref_var))

    # Held-out cell line: QA test perts + controls
    test_perts = split_df[pred_ds][split_df[pred_ds]['split'] == 'test']['pert'].unique().tolist()
    dropped = set(dropped_perts_by_ds.get(pred_ds, []))
    pred_perts_filtered = [p for p in test_perts if p not in dropped]
    print(f"  Held-out {pred_ds}: test={len(test_perts)}, dropped={len(dropped)}, retained={len(pred_perts_filtered)}")
    pred_sub_ad = raw_ad_dict[pred_ds][
        raw_ad_dict[pred_ds].obs['gene'].isin(pred_perts_filtered + ['non-targeting'])].copy()
    heldout_ad = on_gene_universe(pred_sub_ad, ref_var)

    write_curated(train_ads, heldout_ad, ref_var,
                  f'{TRAIN_DATA_DIR}/{pred_ds}_perturbqa_zeroshot_train_lines.h5ad',
                  f'{TRAIN_DATA_DIR}/{pred_ds}_perturbqa_zeroshot_heldout.h5ad')
print(f'Peak memory: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2:.2f} GiB')
print(f'Elapsed: {time.monotonic() - started:.1f} seconds')
