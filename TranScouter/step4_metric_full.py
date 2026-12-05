"""Compute cross-cell-line metrics after gene and perturbation filtering."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import scanpy as sc
from metrics.perturb_metrics import compute_all_metrics_from_dfs
from metrics.curve_metrics import curve_metrics, scores_from_de_stats, plot_curves
from TranScouter.workflow import DATASETS, CSV_NAME, DATA_DIR, output_dir, filter_evaluation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--task_id', type=int, required=True, choices=range(4))
parser.add_argument('--split', choices=['split1', 'split2'], default='split1')
parser.add_argument('--subset', choices=['calib', 'test', 'testcalib'],
                    help='Default: report all three evaluation sets')
parser.add_argument('--test_run', action='store_true')
parser.add_argument('--output_root')
parser.add_argument('--data_dir', type=Path, default=DATA_DIR)
args = parser.parse_args()
dataset = DATASETS[args.task_id]
root = output_dir(args.split, args.test_run, args.output_root)
metrics_dir = root / 'metrics'
metrics_dir.mkdir(parents=True, exist_ok=True)
truth = pd.read_csv(args.data_dir / 'csv' / args.split / f'DE_DOC_{CSV_NAME[dataset]}_splitted.csv')
genes = pd.read_csv(args.data_dir / 'common_gene_universe.csv')['gene_name']
drop_name = 'dropped_test_perts.json' if args.split == 'split1' else 'dropped_test_perts_split2.json'
with open(args.data_dir / f'{args.split}_metrics' / drop_name) as handle:
    dropped = json.load(handle)[dataset]

results = []
for subset in ([args.subset] if args.subset else ['calib', 'test', 'testcalib']):
    labels = {'calib': ['calibration'], 'test': ['test'],
              'testcalib': ['calibration', 'test']}[subset]
    real_de = truth[truth.split_calib.isin(labels)]
    pred_de = pd.read_csv(root / 'de_label' / dataset / f'{dataset}-{subset}.csv')
    pred_ad = sc.read_h5ad(root / 'prediction' / dataset / f'{dataset}_{subset}_pred.h5ad')
    real_ad = sc.read_h5ad(root / 'prediction' / dataset / f'{dataset}_{subset}_real.h5ad')
    pred_de, real_de, pred_ad, real_ad = filter_evaluation(
        pred_de, real_de, pred_ad, real_ad, genes, dropped)
    metrics = compute_all_metrics_from_dfs(pred_de, real_de, pred_ad, real_ad)
    aligned = real_de[['pert', 'gene', 'label']].merge(
        pred_de[['pert', 'gene', 'log2FC', 'p_value']],
        on=['pert', 'gene'], how='inner', validate='one_to_one')
    scores = scores_from_de_stats(aligned.log2FC.to_numpy(), aligned.p_value.to_numpy())
    extra, curves = curve_metrics(aligned.label.to_numpy(), scores)
    metrics.update(extra)
    plot_curves(extra, curves, f'TranScouter, {dataset} ({args.split}, {subset})',
                str(metrics_dir / f'{dataset}_curves_{subset}'))
    row = {'pred_ds': dataset, 'split': subset, **metrics}
    # One file per subset lets partial reevaluation preserve the other results.
    destination = metrics_dir / f'transcouter_metric_{dataset}_{subset}.csv'
    pd.DataFrame([row]).to_csv(destination, index=False)
    results.append(row)
    print(f'Saved filtered metrics: {destination}')
print(pd.DataFrame(results).to_string(index=False))
