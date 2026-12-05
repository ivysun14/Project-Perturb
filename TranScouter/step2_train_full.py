import os
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root, resolved from this file's location
import sys
import gc
import argparse
import random
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import pickle
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, 'ModifiedScouter_TranScouter/TranScouter'))
from preprocessing.data_utility import resolve_repeats
from transcouter import TranScouter, ScouterData
from TranScouter.workflow import output_dir, evaluation_perts, save_combined

ds_list = ['k562', 'rpe1', 'hepg2', 'jurkat']
ds_filename = {
    'k562':   '/projects/ychen756/project_perturb_data/h5ad_objects/K562_raw.h5ad',
    'rpe1':   '/projects/ychen756/project_perturb_data/h5ad_objects/RPE1_raw.h5ad',
    'hepg2':  '/projects/ychen756/project_perturb_data/h5ad_objects/HepG2_raw.h5ad',
    'jurkat': '/projects/ychen756/project_perturb_data/h5ad_objects/Jurkat_raw.h5ad',
}
ds_csv = {
    'k562':   '/projects/ychen756/project_perturb_data/csv/split1/DE_DOC_K562_splitted.csv',
    'rpe1':   '/projects/ychen756/project_perturb_data/csv/split1/DE_DOC_RPE1_splitted.csv',
    'hepg2':  '/projects/ychen756/project_perturb_data/csv/split1/DE_DOC_HepG2_splitted.csv',
    'jurkat': '/projects/ychen756/project_perturb_data/csv/split1/DE_DOC_Jurkat_splitted.csv',
}

os.chdir(_REPO)
parser = argparse.ArgumentParser()
parser.add_argument('--pred_ds', type=str, required=True, choices=ds_list,
                    help='Held-out cell line for cross-condition prediction.')
parser.add_argument('--split', choices=['split1', 'split2'], default='split1',
                    help='Held-out evaluation split; split2 requires --checkpoint.')
parser.add_argument('--checkpoint', help='Restore this trusted checkpoint and skip training.')
parser.add_argument('--data_dir', default='/projects/ychen756/project_perturb_data')
parser.add_argument('--output_root', help='Parent directory of result_split1/result_split2')
parser.add_argument('--test_run', action='store_true',
                    help='Subset to small pert sets (5 train-val / 3 calib per training cell line, '
                         '5 test for held-out) and cap epochs to 3 for a quick sanity check.')
args = parser.parse_args()
if args.split == 'split2' and not args.checkpoint:
    parser.error('split2 is evaluation only; use predict_from_checkpoint.py')
ds_filename = {ds: path.replace('/projects/ychen756/project_perturb_data', args.data_dir)
               for ds, path in ds_filename.items()}
ds_csv = {ds: path.replace('/projects/ychen756/project_perturb_data', args.data_dir)
          for ds, path in ds_csv.items()}

pred_ds  = args.pred_ds
train_ds = [ds for ds in ds_list if ds != pred_ds]
print(f"Held-out: {pred_ds}  |  Training on: {train_ds}")
if args.test_run:
    print("TEST RUN: subsetting perturbations and capping epochs to 3.")


def set_seeds(seed=24):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def scread_uniq_genes(ds):
    """Load raw h5ad, deduplicate genes, rename non-targeting → ctrl."""
    raw_ad = sc.read(ds_filename[ds])
    var_df = raw_ad.var.copy()
    var_df['gene_id'] = var_df.index
    var_df['gene_name'] = var_df['gene_name'].astype(str)
    raw_ad.var = var_df
    raw_ad = resolve_repeats(raw_ad, gene_row='gene_name')
    raw_ad.var = raw_ad.var.set_index('gene_name')
    raw_ad.obs['cell_line'] = ds
    raw_ad.obs['gene'] = raw_ad.obs['gene'].cat.rename_categories({'non-targeting': 'ctrl'})
    return raw_ad

def to_array(X):
    return X.toarray() if sp.issparse(X) else np.array(X)

def predict_and_save(pert_list, ctrl_arr, cell_line, raw_counts, real_source, split_name):
    """
    For each pert in pert_list: sample n ctrl cells → call pred() → write pred/real h5ads.
    n is drawn from raw_counts (cell counts from the source data).
    real_source: AnnData to slice ground-truth cells from (filtered to cell_line + pert_list + ctrl).
    """
    pred_dict = {}
    for pert in pert_list:
        n = int(raw_counts.get(pert, 300))
        ctrl_idx = np.random.choice(len(ctrl_arr), size=n, replace=True)
        pred_df  = scouter_model.pred(
            pert_names=[pert] * n,
            ctrl_expr=ctrl_arr[ctrl_idx],
            covariate=[cell_line] * n,
        )
        pred_dict[pert] = pred_df.values

    dropped = set(pert_list) - set(pred_dict)
    if dropped:
        print(f"  WARNING: {len(dropped)} {split_name} perts dropped: {dropped}")
    else:
        print(f"  All {len(pert_list)} {split_name} perts predicted.")

    # pred adata: stack ctrl rows on top of predicted rows
    pred_arrays = [ctrl_arr]
    pert_labels = ['ctrl'] * ctrl_arr.shape[0]
    for pert, arr in pred_dict.items():
        pred_arrays.append(arr)
        pert_labels.extend([pert] * arr.shape[0])
    obs_df     = pd.DataFrame({'gene': pert_labels, 'cell_line': [cell_line] * len(pert_labels)})
    pred_adata = sc.AnnData(X=np.vstack(pred_arrays), obs=obs_df, var=scouter_model.all_adata.var)
    pred_adata.write(f'{results_dir}/{pred_ds}_{split_name}_pred.h5ad')

    # real adata: filter real_source to this cell line + predicted perts + ctrl
    real_mask  = (real_source.obs['cell_line'] == cell_line) & \
                 (real_source.obs['gene'].isin(list(pred_dict) + ['ctrl']))
    real_adata = real_source[real_mask].copy()
    real_adata.obs = real_adata.obs[['gene', 'cell_line']].copy()
    real_adata.var = scouter_model.all_adata.var
    real_adata.write(f'{results_dir}/{pred_ds}_{split_name}_real.h5ad')

    print(f"  {split_name}: pred={pred_adata.shape}, real={real_adata.shape}")


###################### Load Data ##########################
set_seeds()
combined_ad = sc.read_h5ad(output_dir('split1', output_root=args.output_root) /
                         'training_data' / f'combined_for_{pred_ds}.h5ad')
common_genes = combined_ad.var_names.tolist()
print(f"Combined AnnData loaded: {combined_ad.shape}")

embd_path_1 = f'{args.data_dir}/embedding/GenePT_gene_protein_embedding_model_3_text.pickle.'
embd_path_2 = f'{args.data_dir}/embedding/additional_genePT_embeddings.pkl'
with open(embd_path_1, 'rb') as f:
    embd_1 = pd.DataFrame(pickle.load(f)).T
with open(embd_path_2, 'rb') as f:
    embd_2 = pd.DataFrame(pickle.load(f)).T
ctrl_row = pd.DataFrame([np.zeros(embd_1.shape[1])], columns=embd_1.columns, index=['ctrl'])
embd = pd.concat([ctrl_row, embd_1, embd_2], axis=0)

pertdata = ScouterData(
    adata=combined_ad,
    embd=embd,
    key_pert='gene',
    key_cov='cell_line',
    key_var_gnames='gene_name',
    ctrl_value='ctrl',
)
# slim=False: keep full embedding so held-out cell line test perts are accessible at prediction time
pertdata.setup_ad('embd_index', slim=False)
# set cov_pert column manually (bypass gene_ranks; same pattern as upstream TranScouter scripts)
pertdata.key_cov_pert       = 'cov_pert'
pertdata.key_uns_DegNames   = None
pertdata.key_uns_DegIdx     = None
pertdata.key_uns_NonzeroIdx = None
pertdata.adata.obs['cov_pert'] = pertdata.adata.obs[['cell_line', 'gene']].agg('_'.join, axis=1)
del combined_ad, embd


###################### Data Split ##########################
split_df   = {ds: pd.read_csv(ds_csv[ds]) for ds in ds_list}
calib_pert = {td: split_df[td][split_df[td]['split_calib'] == 'calibration']['pert'].unique().tolist()
              for td in train_ds}
test_pert  = split_df[pred_ds][split_df[pred_ds]['split_calib'] == 'test']['pert'].unique().tolist()

# all cov_perts present after embedding filtering (ctrl excluded)
present_cov_perts = set(pertdata.adata.obs.loc[pertdata.adata.obs['gene'] != 'ctrl', 'cov_pert'].unique())

# test_conds: calib perts of 3 training cell lines, held out for Task 2 prediction
test_conds      = [f"{td}_{p}" for td in train_ds for p in calib_pert[td] if f"{td}_{p}" in present_cov_perts]
# train_val_conds: train + test perts of 3 training cell lines
train_val_conds = [cp for cp in present_cov_perts if cp not in set(test_conds)]

if args.test_run:
    new_tv, new_tc = [], []
    for td in train_ds:
        new_tv += [cp for cp in train_val_conds if cp.startswith(f"{td}_")][:5]
        new_tc += [cp for cp in test_conds       if cp.startswith(f"{td}_")][:3]
    train_val_conds, test_conds, test_pert = new_tv, new_tc, test_pert[:5]

# resolve calib perts per cell line that survived embedding + test_run filtering
calib_pert_available = {td: [p for p in calib_pert[td] if f"{td}_{p}" in set(test_conds)]
                        for td in train_ds}

train_conds, val_conds = train_test_split(train_val_conds, test_size=0.1, random_state=42)
print(f"Split — train: {len(train_conds)}, val: {len(val_conds)}, test/calib: {len(test_conds)}")

pertdata.split_Train_Val_Test(train_conds=train_conds, val_conds=val_conds, test_conds=test_conds)

# raw cell counts per training cell line (for n_pred sampling in predict_and_save)
raw_cell_counts = {td: pertdata.adata[pertdata.adata.obs['cell_line'] == td].obs['gene'].value_counts()
                   for td in train_ds}


###################### Model Training ##########################
scouter_model = TranScouter(pertdata)
# key_stratify must be a list (BalancedDataset calls .agg("_".join, axis=1) on a DataFrame)
scouter_model.data_init(key_stratify=['cell_line'])
scouter_model.model_init(
    hidden_enc_embd=(512, 256),
    hidden_enc_ctrl=(2048, 1024),
    bottle_dim=512,
    hidden_dec=(1024, 2048),
    use_batch_norm=True,
    use_layer_norm=False,
    dropout_rate=0.0,
    use_sampling=False,
    condition='control',
)
print(scouter_model.network)
print(f"Total parameters: {sum(p.numel() for p in scouter_model.network.parameters()):,}")

if args.checkpoint:
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if checkpoint['pred_ds'] != pred_ds or checkpoint['n_genes'] != scouter_model.n_genes:
        raise ValueError('Checkpoint does not match the held-out dataset or gene count')
    scouter_model.network.load_state_dict(checkpoint['model_state_dict'])
    scouter_model.network.eval()
    print(f'Loaded checkpoint without training: {args.checkpoint}')
else:
    scouter_model.train(
        batch_size=512,
        w_norm=0.0,
        w_direction=0.25,
        w_kld=0.0,
        lr=0.0001,
        n_epochs=3 if args.test_run else 50,
        if_nonzero=False,
    )


###################### Save Checkpoint and Loss Curve ##########################
results_dir = output_dir(args.split, args.test_run, args.output_root) / 'prediction' / pred_ds
os.makedirs(results_dir, exist_ok=True)

if not args.checkpoint:
    torch.save({
        'model_state_dict': scouter_model.network.state_dict(),
        'n_genes':          scouter_model.n_genes,
        'loss_history':     scouter_model.loss_history,
        'best_val_loss':    scouter_model.best_val_loss,
        'pred_ds':          pred_ds,
    }, f'{results_dir}/{pred_ds}_transcouter_checkpoint.pt')
    print(f"Checkpoint saved to {results_dir}/{pred_ds}_transcouter_checkpoint.pt")

    history = scouter_model.loss_history
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history['train_loss'], label='Train')
    if history['val_loss']:
        ax.plot(history['val_loss'], label='Val')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    suffix = '_testrun' if args.test_run else ''
    ax.set_title(f'{pred_ds} TranScouter loss curve{suffix}')
    ax.legend(); fig.tight_layout()
    fig.savefig(f'{results_dir}/{pred_ds}_loss_curve{suffix}.png', dpi=150)
    plt.close(fig)


###################### Prediction ##########################
# Task 2: calib perts of 3 training cell lines (used for conformal calibration later)
print("\nTask 2: calib perts of training cell lines")
for td in ([] if args.checkpoint else train_ds):
    ctrl_arr_td = to_array(scouter_model.ctrl_adata[scouter_model.ctrl_adata.obs['cell_line'] == td].X)
    if len(ctrl_arr_td) == 0:
        print(f"  WARNING: no ctrl cells found for {td}, skipping.")
        continue
    predict_and_save(
        pert_list   = calib_pert_available[td],
        ctrl_arr    = ctrl_arr_td,
        cell_line   = td,
        raw_counts  = raw_cell_counts[td],
        real_source = scouter_model.test_adata,
        split_name  = f'{td}_calib',
    )

# Task 1: test perts of held-out cell line (zero-shot cross-condition prediction)
print(f"\nTask 1: test perts of held-out cell line ({pred_ds})")
_raw = scread_uniq_genes(pred_ds)
pred_ds_raw = _raw[:, common_genes].copy()
del _raw; gc.collect()
pred_ds_raw.obs = pred_ds_raw.obs[['gene', 'gene_id', 'cell_line']].copy()
pred_ds_raw.var = pred_ds_raw.var[['gene_id']].copy()
pred_ds_raw.var.index.name = None
pred_ds_raw.var['gene_name'] = pred_ds_raw.var.index.astype(str)
sc.pp.normalize_total(pred_ds_raw, target_sum=1e4, key_added='size_factors')
sc.pp.log1p(pred_ds_raw)

ctrl_arr_pred = to_array(pred_ds_raw[pred_ds_raw.obs['gene'] == 'ctrl'].X)
if len(ctrl_arr_pred) == 0:
    raise ValueError(f"No ctrl cells found in {pred_ds}.")

# filter to perts reachable through the embedding (slim=False keeps all original embedding genes)
eval_csv = ds_csv[pred_ds].replace('/split1/', f'/{args.split}/')
eval_perts = evaluation_perts(pd.read_csv(eval_csv, usecols=['pert', 'split_calib']))
if args.test_run:
    eval_perts = {s: perts[:5] for s, perts in eval_perts.items()}
test_pert = eval_perts['test']
test_pert_available = [p for p in test_pert if p in scouter_model.embd_idx_dict]
if len(test_pert_available) < len(test_pert):
    dropped = set(test_pert) - set(test_pert_available)
    print(f"  WARNING: {len(dropped)} test perts not in embedding, dropped: {dropped}")

predict_and_save(
    pert_list   = test_pert_available,
    ctrl_arr    = ctrl_arr_pred,
    cell_line   = pred_ds,
    raw_counts  = pred_ds_raw.obs['gene'].value_counts(),
    real_source = pred_ds_raw,
    split_name  = 'test',
)

# Keep the original source-calibration and held-out test prediction order above.
calib_pert_available = [p for p in eval_perts['calib'] if p in scouter_model.embd_idx_dict]
missing = set(eval_perts['calib']) - set(calib_pert_available)
if missing:
    print(f'Calibration perturbations without embeddings: {sorted(missing)}')
predict_and_save(
    pert_list=calib_pert_available, ctrl_arr=ctrl_arr_pred, cell_line=pred_ds,
    raw_counts=pred_ds_raw.obs['gene'].value_counts(), real_source=pred_ds_raw,
    split_name='calib',
)
save_combined(results_dir, pred_ds)
