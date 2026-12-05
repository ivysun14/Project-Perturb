import os
from pathlib import Path
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root, resolved from this file's location
import sys
import pandas as pd
import scanpy as sc
import argparse
import pickle
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, _REPO)
from preprocessing.data_utility import resolve_repeats
from ModifiedScouter_TranScouter.scouter import Scouter
from Scouter.workflow import (CSV_NAMES, output_dir, read_partitions,
                              prepare_splits, write_split_report)
from metrics.curve_metrics import STYLE


ds_list = ['k562', 'rpe1', 'hepg2', 'jurkat']

os.chdir(_REPO)
parser = argparse.ArgumentParser()
parser.add_argument("i", type=int, choices=range(len(ds_list)))
parser.add_argument("--test_run", action="store_true",
                    help="Subset to small perturbation sets (10 train / 5 calib / 5 test) and cap epochs to 3 for sanity check.")
parser.add_argument("--split", choices=['split1', 'split2'], default="split1")
parser.add_argument('--data_dir', default='/projects/ychen756/project_perturb_data')
parser.add_argument('--output_root', help='Parent folder for result_split1/result_split2')
parser.add_argument('--result_dir', help='Exact result directory (overrides --output_root)')
parser.add_argument('--control_split_csv', help='Optional disjoint train_pool/test control assignments')
args = parser.parse_args()
ds_filename = {d: f'{args.data_dir}/h5ad_objects/{n}_raw.h5ad' for d, n in CSV_NAMES.items()}
root = Path(args.result_dir) if args.result_dir else output_dir(args.split, args.test_run, args.output_root)


def scread_uniq_genes(ds):
    raw_ad = sc.read(f'{ds_filename[ds]}')
    var_df = raw_ad.var.copy()
    var_df['gene_id'] = var_df.index
    var_df['gene_name'] = var_df['gene_name'].astype(str)
    raw_ad.var = var_df
    raw_ad = resolve_repeats(raw_ad, gene_row='gene_name')
    raw_ad.var = raw_ad.var.set_index('gene_name')
    return raw_ad


ds = ds_list[args.i]
print(f"Processing {ds}..........................")

# separate train, calibration, and test perturbations
partitions = read_partitions(f'{args.data_dir}/csv/{args.split}/DE_DOC_{CSV_NAMES[ds]}_splitted.csv',
                             args.test_run)
test_pert, calib_pert, train_pert = [partitions[name] for name in ['test', 'calibration', 'train']]

all_perts  = test_pert + calib_pert + train_pert + ["ctrl"]

# process h5ad
raw_ad = scread_uniq_genes(ds)
raw_ad.obs = raw_ad.obs[['gene', 'gene_id']]
raw_ad.obs['gene'] = raw_ad.obs['gene'].cat.rename_categories({"non-targeting": "ctrl"})
raw_ad.var = raw_ad.var[['gene_id']]
raw_ad.var.index.name = None
raw_ad.var['gene_name'] = raw_ad.var.index.astype(str)

# normalize
sc.pp.normalize_total(raw_ad, target_sum=1e4, key_added="size_factors")
sc.pp.log1p(raw_ad)

# each row is an embedding, ctrl get 0-embedding
embd_path_1 = f'{args.data_dir}/embedding/GenePT_gene_protein_embedding_model_3_text.pickle.'
embd_path_2 = f'{args.data_dir}/embedding/additional_genePT_embeddings.pkl'
with open(embd_path_1, 'rb') as f:
    embd_1 = pd.DataFrame(pickle.load(f)).T
with open(embd_path_2, 'rb') as f:
    embd_2 = pd.DataFrame(pickle.load(f)).T
ctrl_row = pd.DataFrame([np.zeros(embd_1.shape[1])], columns=embd_1.columns, index=['ctrl'])
embd = pd.concat([ctrl_row, embd_1, embd_2], axis=0)

filtered_ad = raw_ad[raw_ad.obs.gene.isin(all_perts)]

# cell counts from original data before any Scouter splitting
raw_cell_counts = filtered_ad.obs.gene.value_counts()

if args.control_split_csv:
    from Scouter.split_control.workflow import prepare_control_splits, use_evaluation_controls, write_config
    scouterdata, actual_splits, heldout_controls, assignments = prepare_control_splits(
        filtered_ad, embd, partitions, args.control_split_csv)
else:
    scouterdata, actual_splits = prepare_splits(filtered_ad, embd, partitions)

results_dir = root / 'prediction' / ds
results_dir.mkdir(parents=True, exist_ok=True)
write_split_report(results_dir / 'split_membership.json', ds, args.split, partitions, actual_splits)
ckpt_path = results_dir / f'{ds}_scouter_checkpoint.pt'
if args.control_split_csv:
    write_config(root, args, ds, assignments, torch.initial_seed())

# training
scouter_model = Scouter(scouterdata)
scouter_model.model_init()
print(scouter_model.network)
n_params = sum(p.numel() for p in scouter_model.network.parameters())
print(f"Total parameters: {n_params:,}")
if args.test_run:
    scouter_model.train(n_epochs=3)
else:
    scouter_model.train()

checkpoint = {
    'model_state_dict': scouter_model.network.state_dict(),
    'n_genes': scouter_model.n_genes,
    'loss_history': scouter_model.loss_history,
    'best_val_loss': scouter_model.best_val_loss,
    'ds': ds,
}
torch.save(checkpoint, ckpt_path)
print(f"Model checkpoint saved to {ckpt_path}")

# plot train / val loss curve
plt.rcParams.update(STYLE)
history = scouter_model.loss_history
fig, ax = plt.subplots(figsize=(10, 7))
ax.plot(history['train_loss'], label='Train')
if history['val_loss']:
    ax.plot(history['val_loss'], label='Val')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
suffix = '_testrun' if args.test_run else ''
ax.set_title(f'{ds} Scouter loss curve{suffix}')
ax.legend()
fig.tight_layout()
fig.canvas.draw()
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontweight('bold')
curve_path = f'{results_dir}/{ds}_loss_curve{suffix}'
fig.savefig(curve_path + '.pdf', dpi=400)
fig.savefig(curve_path + '.png', dpi=150)
plt.close(fig)
print(f"Loss curve saved to {curve_path}")

if args.control_split_csv:
    use_evaluation_controls(scouterdata, scouter_model, heldout_controls)

def predict_and_save(pert_list, split_name, ctrl_array, ctrl_labels):
    # make prediction for every perturbation in pert_list
    pred_dict = {}
    for pert in pert_list:
        n = int(raw_cell_counts.get(pert, 300))
        pred_dict.update(scouter_model.pred([pert], n_pred=n))
    
    # check if any perturbation get skipped
    dropped = set(pert_list) - set(pred_dict.keys())
    if dropped:
        print(f"WARNING: {len(dropped)} {split_name} perturbations dropped: {dropped}")
    else:
        print(f"All {len(pert_list)} {split_name} perturbations predicted.")
    
    pred_arrays = [ctrl_array]
    pert_labels = ctrl_labels[:]
    for pert, arr in pred_dict.items():
        pred_arrays.append(arr)
        pert_labels.extend([pert] * arr.shape[0])
    
    # form prediction matrix
    pred_matrix = np.vstack(pred_arrays)
    obs_df = pd.DataFrame({'gene': pert_labels})
    pred_adata = sc.AnnData(X=pred_matrix, obs=obs_df, var=scouterdata.test_adata.var)
    pred_adata.write(f'{results_dir}/{ds}_{split_name}_pred.h5ad')
    
    # real: filter test_adata to this split's perts + ctrl
    true_adata = scouterdata.test_adata[scouterdata.test_adata.obs.gene.isin(pert_list + ['ctrl'])].copy()
    true_adata.obs = true_adata.obs[obs_df.columns]
    true_adata.write(f'{results_dir}/{ds}_{split_name}_real.h5ad')

ctrl_adata = scouterdata.test_adata[scouterdata.test_adata.obs.gene == 'ctrl']
ctrl_array = ctrl_adata.X.toarray() if hasattr(ctrl_adata.X, 'toarray') else ctrl_adata.X
ctrl_labels = ['ctrl'] * ctrl_array.shape[0]

# make predictions on both the test set and the calibration set
predict_and_save(test_pert,  'test',  ctrl_array, ctrl_labels)
predict_and_save(calib_pert, 'calib', ctrl_array, ctrl_labels)
