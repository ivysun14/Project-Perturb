# DE Threshold Sensitivity Analysis

Evaluates whether benchmark model rankings depend on the significance and fold-change cutoffs used to call ground-truth and predicted DE labels on full-data `split1`.

## DE Definitions

| `--definition` key | Label column | Adjusted $p$ | $\lvert \log_2\text{FC} \rvert$ cutoff |
| --- | --- | --- | --- |
| `baseline` | `label` | $< 0.01$ | None |
| `padj_0.05` | `label_padj_0_05` | $< 0.05$ | None |
| `padj_0.10` | `label_padj_0_10` | $< 0.10$ | None |
| `padj_0.05_lfc_0.25` | `label_padj_0_05_lfc_0_25` | $< 0.05$ | $\ge 0.25$ |

## Workflow

Run all commands from the repository root (`DATA_DIR=/path/to/project_perturb_data`; `--dataset`: `k562`, `rpe1`, `hepg2`, `jurkat`):

```bash
DATA_DIR=/path/to/project_perturb_data

# Step 1: Summarize label composition across definitions and threshold sweeps
python de_sensitivity/de_threshold/step01_label_composition.py --data-dir ${DATA_DIR}

# Step 2: Append alternative threshold label columns to split1 truth CSVs
python de_sensitivity/de_threshold/step02_build_labels.py --dataset k562 --data-dir ${DATA_DIR}

# Step 3: Retrain non-DL baselines (MV, KNN1, KNN10, LogReg) under each new definition
python de_sensitivity/de_threshold/step03_retrain_nondl.py \
    --definition padj_0.05 --model KNN10 --task within --dataset k562 --data-dir ${DATA_DIR}

# Step 4: Re-label and evaluate predictions (MV, KNN1, KNN10, LogReg, Scouter, TranScouter, STATE_zero_shot)
python de_sensitivity/de_threshold/step04_evaluate_predictions.py \
    --definition padj_0.05 --model Scouter --task within --dataset k562 --data-dir ${DATA_DIR}

# Step 5: Collect metrics and compute Kendall's tau-b rank correlations
python de_sensitivity/de_threshold/step05_collect_and_rank.py --data-dir ${DATA_DIR}

# Optional: Plot rank-sensitivity summary figures
python de_sensitivity/de_threshold/plot_rank_sensitivity.py
```

Shared DE definitions and path helpers live in `threshold_common.py`.
