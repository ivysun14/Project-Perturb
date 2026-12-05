# Scouter

We train [Scouter](https://www.nature.com/articles/s43588-025-00912-8) using the official codebase in [PancakeZoy/scouter](https://github.com/PancakeZoy/scouter).

All commands are run from the repository root. Dataset indices are `0=k562`, `1=rpe1`, `2=hepg2`, `3=jurkat`.

## Full-data workflow (within-cell-line)

Every step accepts `--split split1` (default) or `--split split2` and optional `--data_dir /path/to/project_perturb_data`. Use the same split across all steps.

```bash
# Step 1: Train Scouter on K562 (writes checkpoint and predictions to Scouter/result_split1/prediction/k562/)
python -u Scouter/step01_scouter_train_full.py 0 --split split1

# Step 2: Call Wilcoxon DE on predicted expression (writes to Scouter/result_split1/de_label/k562/)
# Pair indices: 0,1=(hepg2 test/calib), 2,3=(jurkat), 4,5=(rpe1), 6,7=(k562)
python -u Scouter/step02_scouter_eval_full.py 6 --split split1
python -u Scouter/step02_scouter_eval_full.py 7 --split split1

# Step 3: Compute classification, DE-overlap, expression, and curve metrics (writes to Scouter/result_split1/metrics/)
python -u Scouter/step03_scouter_metric_full.py --task_id 0 --split split1
```

## PerturbQA workflow (within-cell-line)

```bash
python -u Scouter/perturbqa_expr/scouter_train_perturbQA.py 0
python -u Scouter/perturbqa_expr/scouter_eval_perturbQA.py 0
python -u Scouter/perturbqa_expr/scouter_metric_perturbQA.py --task_id 0
```

## Disjoint-control sensitivity experiment

See [`split_control/README.md`](split_control/README.md) for the K562 disjoint train/test control-cell experiment.
