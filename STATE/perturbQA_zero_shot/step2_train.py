"""
step2_train.py  (perturbQA_zero_shot)
=======================================
Train STATE on the 3 training cell lines only (PerturbQA perts), then predict the held-out cell
line's PerturbQA test perts. No held-out cell, control cells included, is used in training; the
held-out control cells are only the input STATE perturbs at prediction. See
STATE/zero_shot_common.py for the checks run before training and predicting.

Outputs
-------
  STATE/perturbQA_zero_shot/results/{pred_ds}/eval_best.ckpt/adata_pred.h5ad
  STATE/perturbQA_zero_shot/results/{pred_ds}/eval_best.ckpt/adata_real.h5ad
  STATE/perturbQA_zero_shot/results/{pred_ds}/coverage_check.json
"""

import os
import sys
import argparse
import pandas as pd
import anndata as ad
from sklearn.model_selection import train_test_split

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = '/projects/ychen756/project_perturb_data'
os.chdir(REPO)
sys.path.insert(0, os.path.join(REPO, 'STATE'))
from zero_shot_common import write_tomls, check_coverage, train_and_predict, subsample_for_test_run

parser = argparse.ArgumentParser()
parser.add_argument('--pred_ds', type=str, required=True, choices=['k562', 'rpe1', 'hepg2', 'jurkat'])
parser.add_argument('--test-run', action='store_true', help='Subsample perts and run 10 steps to verify pipeline end-to-end')
parser.add_argument('--data_dir', default=None)
parser.add_argument('--prepare-only', action='store_true')
args = parser.parse_args()
pred_ds, test_run = args.pred_ds, args.test_run
print(f"------------- PerturbQA Zero-shot: held-out = {pred_ds} -------------")

train_ds = [ds for ds in ['k562', 'rpe1', 'hepg2', 'jurkat'] if ds != pred_ds]
QA_DIR = f'{DATA}/perturbqa_datasets'
TRAIN_DATA_DIR = 'STATE/perturbQA_zero_shot/training_data'
OUTPUT_DIR     = 'STATE/perturbQA_zero_shot/results'
RESULTS_DIR    = f'{OUTPUT_DIR}/{pred_ds}'
os.makedirs(RESULTS_DIR, exist_ok=True)
data_dir = args.data_dir or TRAIN_DATA_DIR
train_path   = f'{data_dir}/{pred_ds}_perturbqa_zeroshot_train_lines.h5ad'
heldout_path = f'{data_dir}/{pred_ds}_perturbqa_zeroshot_heldout.h5ad'
with_train = ad.read_h5ad(train_path, backed='r')
with_heldout = ad.read_h5ad(heldout_path, backed='r')
assert set(with_train.obs['cell_line'].astype(str)) == set(train_ds)
assert set(with_heldout.obs['cell_line'].astype(str)) == {pred_ds}
with_train.file.close()
with_heldout.file.close()

# Val perts: 5% holdout of QA train-split perts from each training cell line independently,
# excluding the held-out line's evaluation perts: a perturbation seen only in validation
# would reach prediction with an embedding that was never trained
heldout_perts = set(ad.read_h5ad(heldout_path, backed='r').obs['gene'].astype(str))
val_perts = {}
for td in train_ds:
    td_df = pd.read_csv(f'{QA_DIR}/{td}-de.csv')
    td_train_perts = td_df[td_df['split'] == 'train']['pert'].unique().tolist()
    td_train_perts = [p for p in td_train_perts if p not in heldout_perts]
    _, val_perts[td] = train_test_split(td_train_perts, test_size=0.05, random_state=305)
    print(f"Val perts from {td}: {len(val_perts[td])} / {len(td_train_perts)} train perts")

if test_run:
    print("*** TEST RUN: subsampled perts, 10 steps ***")
    train_path, heldout_path, val_perts = subsample_for_test_run(
        train_path, heldout_path, f'{TRAIN_DATA_DIR}/{pred_ds}_perturbqa_zeroshot')

suffix = '_testrun' if test_run else ''
train_toml   = f'{TRAIN_DATA_DIR}/{pred_ds}_perturbqa_zeroshot_train{suffix}.toml'
predict_toml = f'{TRAIN_DATA_DIR}/{pred_ds}_perturbqa_zeroshot_predict{suffix}.toml'
write_tomls(train_path, heldout_path, pred_ds, val_perts, train_toml, predict_toml)
check_coverage(train_path, heldout_path, val_perts, f'{RESULTS_DIR}/coverage_check{suffix}.json')
if args.prepare_only:
    sys.exit(0)
train_and_predict(train_toml, predict_toml, OUTPUT_DIR, pred_ds, test_run)
