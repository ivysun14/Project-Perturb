"""Call DE for held-out predictions, or an original source-calibration task."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scanpy as sc
from preprocessing.DE_DOC_stats import compute_de_statistics
from TranScouter.workflow import DATASETS, output_dir

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('i', type=int, nargs='?', choices=range(16),
                    help='Original task index: test + three source-calibration sets per held-out line')
parser.add_argument('--pred_ds', choices=DATASETS,
                    help='Process held-out calib, test and testcalib for this line')
parser.add_argument('--split', choices=['split1', 'split2'], default='split1')
parser.add_argument('--subset', choices=['calib', 'test', 'testcalib'])
parser.add_argument('--test_run', action='store_true')
parser.add_argument('--output_root')
args = parser.parse_args()
if (args.i is None) == (args.pred_ds is None):
    parser.error('Supply either the original task index or --pred_ds')
if args.i is not None:
    if args.split != 'split1' or args.subset:
        parser.error('Original task indices require split1 and no --subset')
    params = [(ds, subset) for ds in DATASETS
              for subset in ['test'] + [f'{td}_calib' for td in DATASETS if td != ds]]
    dataset, subset = params[args.i]
    subsets = [subset]
else:
    dataset = args.pred_ds
    subsets = [args.subset] if args.subset else ['calib', 'test', 'testcalib']

root = output_dir(args.split, args.test_run, args.output_root)
de_dir = root / 'de_label' / dataset
de_dir.mkdir(parents=True, exist_ok=True)
for subset in subsets:
    prediction = root / 'prediction' / dataset / f'{dataset}_{subset}_pred.h5ad'
    frame = compute_de_statistics(
        adata=sc.read_h5ad(prediction), control_key='ctrl', target_col='gene',
        gene_row='gene_name', log2fc_threshold=0.0, alpha=0.01)
    destination = de_dir / f'{dataset}-{subset}.csv'
    frame.assign(pred_ds=dataset, split_name=subset).to_csv(destination, index=False)
    print(f'Saved {destination}')
