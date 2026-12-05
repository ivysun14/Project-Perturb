"""
step1_curation.py  (zero_shot)
==============================
Curate the data for zero-shot cross-cell-line STATE. Per held-out cell line, two files:
- training lines: train + test perturbations + control cells of the 3 training cell lines
- held-out line: calibration + test perturbations + control cells of the held-out cell line
  (perturbations absent from every training line's train+test vocabulary are dropped)

The held-out file is never referenced by the training TOML, so no held-out cell, control
cells included, is used in training (see STATE/zero_shot_common.py).

Output per held-out cell line:
  STATE/zero_shot/result_split1/training_data/{pred_ds}_zeroshot_train_lines.h5ad
  STATE/zero_shot/result_split1/training_data/{pred_ds}_zeroshot_heldout.h5ad
"""

import os
import sys
import json
import argparse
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
parser.add_argument('--pred_ds', type=str, default=None, help='Single held-out cell line to process. If omitted, runs all 4.')
args = parser.parse_args()

with open(f'{DATA}/split1_metrics/dropped_test_perts.json') as f:
    dropped_perts_by_ds = json.load(f)
ds_list = ['k562', 'rpe1', 'hepg2', 'jurkat']
ds_name = {'k562': 'K562', 'rpe1': 'RPE1', 'hepg2': 'HepG2', 'jurkat': 'Jurkat'}
out_dir = 'STATE/zero_shot/result_split1/training_data'
os.makedirs(out_dir, exist_ok=True)


def scread_uniq_genes(ds):
    raw_ad = sc.read(f'{DATA}/h5ad_objects/{ds_name[ds]}_raw.h5ad')
    var_df = raw_ad.var.copy()
    var_df['gene_id']   = var_df.index
    var_df['gene_name'] = var_df['gene_name'].astype(str)
    raw_ad.var = var_df
    raw_ad = resolve_repeats(raw_ad, gene_row='gene_name')
    raw_ad.var = raw_ad.var.set_index('gene_name')
    raw_ad.obs['cell_line'] = ds
    return raw_ad


def on_gene_universe(sub_ad, gene_universe, ref_var):
    X = sub_ad.X.toarray() if sp.issparse(sub_ad.X) else sub_ad.X
    X_df = pd.DataFrame(X, index=sub_ad.obs_names, columns=sub_ad.var_names).reindex(columns=gene_universe, fill_value=0.)
    return sc.AnnData(X=X_df.values, obs=sub_ad.obs.copy(), var=ref_var)


split_df    = {ds: pd.read_csv(f'{DATA}/csv/split1/DE_DOC_{ds_name[ds]}_splitted.csv') for ds in ds_list}
raw_ad_dict = {ds: scread_uniq_genes(ds) for ds in ds_list}

# common gene universe across all 4 datasets (same as full pipeline)
common_genes = sorted(set.intersection(*[set(raw_ad_dict[ds].var_names) for ds in ds_list]))
print(f"Common genes across all datasets: {len(common_genes)}")

pred_ds_list = [args.pred_ds] if args.pred_ds else ds_list
for pred_ds in pred_ds_list:
    print(f"\nProcessing target={pred_ds} ..........................")
    train_ds = [i for i in ds_list if i != pred_ds]
    ref_var = raw_ad_dict[train_ds[0]][:, common_genes].var[['gene_id']].copy()

    # Training cell lines: train + test perts + controls (calibration excluded)
    train_ads = []
    for td in train_ds:
        td_split = split_df[td]
        td_perts = td_split[td_split['split_calib'].isin(['train', 'test'])]['pert'].unique().tolist()
        sub_ad = raw_ad_dict[td][raw_ad_dict[td].obs['gene'].isin(td_perts + ['non-targeting'])].copy()
        print(f"  Training {td}: {len(td_perts)} perts (train+test, no calib), {sub_ad.n_obs} cells")
        train_ads.append(on_gene_universe(sub_ad, common_genes, ref_var))

    # Held-out cell line: calib + test perts + controls
    pred_split  = split_df[pred_ds]
    calib_perts = pred_split[pred_split['split_calib'] == 'calibration']['pert'].unique().tolist()
    test_perts  = pred_split[pred_split['split_calib'] == 'test']['pert'].unique().tolist()
    dropped = set(dropped_perts_by_ds.get(pred_ds, []))
    pred_perts_filtered = [p for p in calib_perts + test_perts if p not in dropped]
    print(f"  Held-out {pred_ds}: calib={len(calib_perts)}, test={len(test_perts)}, "
          f"dropped={len(dropped)}, retained={len(pred_perts_filtered)}")
    pred_sub_ad = raw_ad_dict[pred_ds][
        raw_ad_dict[pred_ds].obs['gene'].isin(pred_perts_filtered + ['non-targeting'])].copy()
    heldout_ad = on_gene_universe(pred_sub_ad, common_genes, ref_var)

    write_curated(train_ads, heldout_ad, ref_var,
                  f'{out_dir}/{pred_ds}_zeroshot_train_lines.h5ad',
                  f'{out_dir}/{pred_ds}_zeroshot_heldout.h5ad')
