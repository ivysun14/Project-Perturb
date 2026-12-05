import os
from pathlib import Path
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root, resolved from this file's location
import sys
os.chdir(_REPO)
sys.path.insert(0, _REPO)
import scanpy as sc
from preprocessing.DE_DOC_stats import compute_de_statistics
import argparse
import itertools
from Scouter.workflow import output_dir

ds_list = ["rpe1", "jurkat", "hepg2", "k562"]
split_type_list = ['test', 'calib']
params = list(itertools.product(ds_list, split_type_list))

parser = argparse.ArgumentParser()
parser.add_argument("i", type=int, choices=range(len(params)))
parser.add_argument("--split", choices=['split1', 'split2'], default="split1")
parser.add_argument('--test_run', action='store_true')
parser.add_argument('--output_root', help='Parent folder for result_split1/result_split2')
parser.add_argument('--result_dir', help='Exact result directory (overrides --output_root)')
args = parser.parse_args()
root = Path(args.result_dir) if args.result_dir else output_dir(args.split, args.test_run, args.output_root)

ds, split_type = params[args.i]
print(f'Processing {ds}_{split_type} ..........................')

# where to find predicted expressions
pred_dir = root / 'prediction' / ds
ad_for_de = sc.read_h5ad(f'{pred_dir}/{ds}_{split_type}_pred.h5ad')
print(ad_for_de)
print(ad_for_de.var)
print(ad_for_de.obs)

# where to save discretized DE labels
save_folder = root / 'de_label' / ds
os.makedirs(save_folder, exist_ok=True)

df = compute_de_statistics(adata=ad_for_de,
                            control_key='ctrl',
                            target_col='gene',
                            gene_row='gene_name',
                            log2fc_threshold=0.0,
                            alpha=0.01)
df = df.assign(Dataset=ds, split_type=split_type)
df.to_csv(f'{save_folder}/{ds}-{split_type}.csv', index=False)
