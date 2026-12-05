"""PerturbQA cross-cell-line metrics on the held-out test pairs, after gene and perturbation filtering."""
import os
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root, resolved from this file's location
import sys
import json
import argparse
os.chdir(_REPO)
sys.path.insert(0, _REPO)
import pandas as pd
import scanpy as sc
from metrics.perturb_metrics import compute_all_metrics_from_dfs
from metrics.curve_metrics import curve_metrics, scores_from_de_stats, plot_curves
from TranScouter.workflow import DATASETS, CSV_NAME, DATA_DIR, filter_evaluation

QA_DIR = DATA_DIR / 'perturbqa_datasets'
QA_METRICS = DATA_DIR / 'perturbqa_metrics'

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--task_id', type=int, required=True, choices=range(len(DATASETS)))
args = parser.parse_args()
pred_ds = DATASETS[args.task_id]
print(f'\nProcessing {pred_ds} ..........................')

genes = set(pd.read_csv(QA_METRICS / 'common_gene_universe_QA.csv')['gene_name'])
with open(QA_METRICS / 'dropped_test_perts_QA.json') as f:
    dropped = json.load(f)[pred_ds]

# evaluation pairs: PerturbQA test pairs of the held-out line in the common genes, minus dropped perts
qa_test = pd.read_csv(QA_DIR / f'{pred_ds}-de.csv', usecols=['pert', 'gene', 'split'])
qa_test = qa_test[(qa_test['split'] == 'test') & qa_test['gene'].isin(genes) & ~qa_test['pert'].isin(dropped)]
pairs = qa_test[['pert', 'gene']].drop_duplicates()
print(f'{len(dropped)} dropped perts; evaluation pairs: {len(pairs)} '
      f'({pairs.pert.nunique()} perts, {pairs.gene.nunique()} genes)')

# true labels come from the full DE_DOC file; both DE tables are limited to the evaluation pairs
truth = pd.read_csv(DATA_DIR / 'csv' / 'split1' / f'DE_DOC_{CSV_NAME[pred_ds]}_splitted.csv')
real_de = truth.merge(pairs, on=['pert', 'gene'])
pred_de = pd.read_csv(f'TranScouter/perturbqa_expr/de_label/{pred_ds}/{pred_ds}-test.csv').merge(pairs, on=['pert', 'gene'])
pred_dir = f'TranScouter/perturbqa_expr/prediction/{pred_ds}'
pred_ad = sc.read_h5ad(f'{pred_dir}/{pred_ds}_test_pred.h5ad')
real_ad = sc.read_h5ad(f'{pred_dir}/{pred_ds}_test_real.h5ad')
# expression metrics use the common PerturbQA genes for the kept perts (controls stay)
pred_de, real_de, pred_ad, real_ad = filter_evaluation(pred_de, real_de, pred_ad, real_ad, genes, dropped)
print(f'pred_de: {len(pred_de)} pairs, real_de: {len(real_de)} pairs, '
      f'pred_ad: {pred_ad.shape}, real_ad: {real_ad.shape}')

metrics = compute_all_metrics_from_dfs(pred_de, real_de, pred_ad, real_ad)
aligned = real_de[['pert', 'gene', 'label']].merge(
    pred_de[['pert', 'gene', 'log2FC', 'p_value']], on=['pert', 'gene'], validate='one_to_one')
extra, curves = curve_metrics(aligned.label.to_numpy(), scores_from_de_stats(aligned.log2FC.to_numpy(), aligned.p_value.to_numpy()))
metrics.update(extra)

metrics_dir = 'TranScouter/perturbqa_expr/metrics'
os.makedirs(metrics_dir, exist_ok=True)
plot_curves(extra, curves, f'TranScouter, {CSV_NAME[pred_ds]} cross cell line (PerturbQA)',
            f'{metrics_dir}/{pred_ds}_curves')
results_df = pd.DataFrame([{'pred_ds': pred_ds, 'n_pairs': len(aligned), **metrics}])
out_path = f'{metrics_dir}/transcouter_metric_{pred_ds}.csv'
results_df.to_csv(out_path, index=False)
print(f'\nSaved to {out_path}')
print(results_df.to_string())
