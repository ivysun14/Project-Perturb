# STATE (Zero-Shot Cross-Cell-Line)

Zero-shot cross-cell-line training, prediction, DE calling, evaluation, and sparsity calibration for [STATE](https://doi.org/10.1016/j.cell.2026.07.052) using the official CLI from [ArcInstitute/state](https://github.com/ArcInstitute/state). No cells from the held-out target cell line (including controls) are used during training.

Run all commands from the repository root (`--pred_ds`: `k562`, `rpe1`, `hepg2`, `jurkat`; `--task_id`: `0=k562`, `1=rpe1`, `2=hepg2`, `3=jurkat`). Shared utilities live in `zero_shot_common.py` and Hydra config in `configs/`.

## 1. Full-data split1 (train & evaluate)

```bash
python STATE/zero_shot/step1_curation.py --pred_ds k562
python STATE/zero_shot/step2_train.py --pred_ds k562
python STATE/zero_shot/step3_DE.py --pred_ds k562 --split split1
python STATE/zero_shot/step4_analysis.py --task_id 0 --split split1
```

## 2. Full-data split2 (evaluate from saved split1 checkpoint)

```bash
DATA_DIR=/path/to/project_perturb_data
python STATE/zero_shot/predict_from_checkpoint.py --pred_ds k562 --data_dir ${DATA_DIR}
python STATE/zero_shot/step3_DE.py --pred_ds k562 --split split2
python STATE/zero_shot/step4_analysis.py --task_id 0 --split split2
```

## 3. Split1 sparsity calibration

Applies post-prediction sparsity calibration ($r = 1.0$) using pooled controls from the three training cell lines:

```bash
DATA_DIR=/path/to/project_perturb_data
python STATE/zero_shot/sparsity_calibration.py --stage prepare --task_id 0 --data_dir ${DATA_DIR}
python STATE/zero_shot/sparsity_calibration.py --stage de --task_id 0 --workers 4 --data_dir ${DATA_DIR}
python STATE/zero_shot/sparsity_calibration.py --stage metrics --task_id 0 --data_dir ${DATA_DIR}
python STATE/zero_shot/sparsity_calibration.py --stage collect --data_dir ${DATA_DIR}
```

## 4. PerturbQA zero-shot

```bash
python STATE/perturbQA_zero_shot/step1_curation.py --pred_ds k562
python STATE/perturbQA_zero_shot/step2_train.py --pred_ds k562
python STATE/perturbQA_zero_shot/step3_DE.py --pred_ds k562
python STATE/perturbQA_zero_shot/step4_analysis.py --task_id 0
```
