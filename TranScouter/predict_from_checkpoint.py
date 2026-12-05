"""Generate held-out calib, test and testcalib predictions without retraining."""
import argparse
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from TranScouter.workflow import DATASETS, output_dir

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--pred_ds', required=True, choices=DATASETS)
parser.add_argument('--split', choices=['split1', 'split2'], default='split2')
parser.add_argument('--checkpoint', help='Default: the original split1 checkpoint')
parser.add_argument('--data_dir', default='/projects/ychen756/project_perturb_data')
parser.add_argument('--output_root')
parser.add_argument('--test_run', action='store_true')
args = parser.parse_args()
checkpoint = (Path(args.checkpoint) if args.checkpoint else
              output_dir('split1', args.test_run, args.output_root) / 'prediction' / args.pred_ds /
              f'{args.pred_ds}_transcouter_checkpoint.pt')
if not checkpoint.is_file():
    parser.error(f'Checkpoint does not exist: {checkpoint}')
sys.argv = ['step2_train_full.py', '--pred_ds', args.pred_ds, '--split', args.split,
            '--checkpoint', str(checkpoint.resolve()), '--data_dir', args.data_dir]
if args.output_root:
    sys.argv += ['--output_root', args.output_root]
if args.test_run:
    sys.argv += ['--test_run']
runpy.run_path(str(Path(__file__).with_name('step2_train_full.py')), run_name='__main__')
