# K562 Disjoint-Control Experiment

Within-cell-line Scouter sensitivity experiment on K562 (full-data `split1`) using disjoint control cells for model fitting (`train_pool`: 5,345 controls) and evaluation (`test`: 5,346 controls), specified in `${DATA_DIR}/split_control_metrics/controls.csv`. Ground-truth DE labels remain `${DATA_DIR}/csv/split1/DE_DOC_K562_splitted.csv`.

## Stages

1. `step01_train_predict.py`: trains Scouter on split1 training perturbations using only `train_pool` controls, then predicts calibration and test perturbations using `test` controls as input baseline.
2. `step02_call_de.py`: calls predicted DE separately for calibration and test splits against held-out `test` controls (Wilcoxon rank-sum, BH-adjusted $p < 0.01$, no fold-change cutoff).
3. `step03_compute_metrics.py`: computes classification, DE-overlap, expression, and curve metrics on calibration, test, and combined evaluation sets.

## Commands

Run from the repository root:

```bash
DATA_DIR=/path/to/project_perturb_data
python -u Scouter/split_control/step01_train_predict.py --data_dir ${DATA_DIR}
python -u Scouter/split_control/step02_call_de.py --data_dir ${DATA_DIR}
python -u Scouter/split_control/step03_compute_metrics.py --data_dir ${DATA_DIR}
```

All three entry points accept `--data_dir`, `--result_dir`, `--split` (default `split1`), and `--test_run`; `step01_train_predict.py` also accepts `--control_csv`. Outputs are written under `Scouter/split_control/result_k562_seed42/`.
