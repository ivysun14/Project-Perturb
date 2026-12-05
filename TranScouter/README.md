# TranScouter

We train [TranScouter](https://www.biorxiv.org/content/10.64898/2026.07.30.741892v1) using the official codebase in [PancakeZoy/TranScouter](https://github.com/PancakeZoy/TranScouter).

Run commands from the repository root. `--pred_ds k562` holds K562 out entirely from training (`--task_id` indices: `0=k562`, `1=rpe1`, `2=hepg2`, `3=jurkat`).

## Split1 training and evaluation (cross-cell-line)

```bash
python -u TranScouter/step1_curation_full.py --pred_ds k562
python -u TranScouter/step2_train_full.py --pred_ds k562
python -u TranScouter/step3_eval_full.py --pred_ds k562 --split split1
python -u TranScouter/step4_metric_full.py --task_id 0 --split split1
```

- `step1_curation_full.py` intersects measured genes across all four cell lines and curates the three training lines.
- `step2_train_full.py` trains on the three source lines' split1 train + test perturbations (10% internal validation, seed 42), saves the checkpoint and loss curve, and predicts the held-out line's `calib`, `test`, and combined `testcalib` splits (controls included once).
- `step3_eval_full.py` computes Wilcoxon/BH DE labels (adjusted $p < 0.01$, no fold-change cutoff) for `calib`, `test`, and `testcalib`.
- `step4_metric_full.py` restricts predictions and truth to `common_gene_universe.csv`, excludes perturbations in `split1_metrics/dropped_test_perts.json`, and outputs classification, DE-overlap, expression, and PR/ROC metrics and curves. Use `--subset calib|test|testcalib` to run a single subset in steps 3–4.

## Split2 evaluation from saved split1 checkpoint

```bash
python -u TranScouter/predict_from_checkpoint.py --pred_ds k562 --split split2
python -u TranScouter/step3_eval_full.py --pred_ds k562 --split split2
python -u TranScouter/step4_metric_full.py --task_id 0 --split split2
```

`predict_from_checkpoint.py` restores `TranScouter/result_split1/prediction/{ds}/{ds}_transcouter_checkpoint.pt` (override with `--checkpoint`) and evaluates on split2 held-out calibration and test perturbations without retraining. Step 4 uses `split2_metrics/dropped_test_perts_split2.json` and `common_gene_universe.csv`.

## PerturbQA cross-cell-line evaluation

```bash
python -u TranScouter/perturbqa_expr/step1_curation_perturbQA.py --pred_ds k562
python -u TranScouter/perturbqa_expr/step2_train_perturbQA.py --pred_ds k562
python -u TranScouter/perturbqa_expr/step3_eval_perturbQA.py 0
python -u TranScouter/perturbqa_expr/step4_metric_perturbQA.py --task_id 0
```

Step 4 restricts predictions and truth to `perturbqa_metrics/common_gene_universe_QA.csv` and excludes perturbations in `perturbqa_metrics/dropped_test_perts_QA.json`.
