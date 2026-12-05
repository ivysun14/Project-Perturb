# Calibration

Post-prediction calibration methods applied to continuous deep-learning perturbation predictions. Run all commands from the repository root (`--task_id`: `0=k562`, `1=rpe1`, `2=hepg2`, `3=jurkat`).

## Sparsity Calibration

For each gene $g$, computes the zero-expression fraction $z_g$ in reference control cells and zeros out predicted perturbed values at or below the $q_g = \min(r \cdot z_g, 1)$ quantile ($r = 1$ in the manuscript).

```bash
# Generic single-file calibration and DE calling
python calibration/calibrate_sparsity.py --input pred.h5ad --ratio 1.0 --out_dir calibration/sparsity_calibrated
python calibration/compute_de.py --input calibration/sparsity_calibrated/pred_sparsity.h5ad --dataset k562 --out_dir calibration/sparsity_calibrated_de

# Model-specific sparsity calibration and evaluation (Scouter, TranScouter)
python calibration/calibrate_sparsity_scouter.py --task_id 0
python calibration/eval_metrics_scouter_sparsity.py --task_id 0

python calibration/calibrate_sparsity_transcouter.py --task_id 0
python calibration/eval_metrics_transcouter_sparsity.py --task_id 0
```

Zero-shot STATE sparsity calibration is in [`STATE/README.md`](../STATE/README.md). For the sparsity ratio ($r \in \{0.4, 0.6, 0.8, 1.0, 1.2\}$) sensitivity analysis, see [`sensitivity/README.md`](sensitivity/README.md).

## Hyperparameter Tuning (`tuning/`)

```bash
python calibration/tuning/tune_calibration.py --model Scouter --method sparsity --task_id 0
python calibration/tuning/gather_tuning.py --model all --method all
```

## Alternative Calibrations

*Note: The alternative calibration methods below are exploratory and are not included in the manuscript.*

### Variance Calibration (`var_calibration/`)

Rescales predicted perturbed expression around each gene's mean toward the variance observed in control cells:

```bash
python calibration/var_calibration/calibrate_var.py --input pred.h5ad --ratio 0.8 --out_dir calibration/var_calibrated
```

### Logistic Regression Calibration (`logreg_calibration/`)

Fits a multinomial logistic regression on calibration-split predicted DE features to remap predictions to 3-class labels (Non-DE / Up / Down):

```bash
# Within-cell-line
python calibration/logreg_calibration/calibrate_de_logreg_within.py \
    --pred_de_calib calib_de.csv --pred_de_test test_de.csv --truth DE_DOC_K562_splitted.csv \
    --model Scouter --dataset k562 --calib_method none --out_dir calibration/logreg_results

# Cross-cell-line
python calibration/logreg_calibration/calibrate_de_logreg_cross.py \
    --pred_de_calib calib_de.csv --pred_de_test test_de.csv \
    --truth DE_DOC_RPE1_splitted.csv DE_DOC_HepG2_splitted.csv DE_DOC_Jurkat_splitted.csv \
    --truth_test DE_DOC_K562_splitted.csv \
    --model TranScouter --dataset k562 --calib_method none --out_dir calibration/logreg_results
```
