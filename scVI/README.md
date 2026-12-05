# scVI (`scVI_mean` & `scVI_sampling`)

Perturbation prediction model based on scVI, adapted from [ArcInstitute/state-reproduce baselines](https://github.com/ArcInstitute/state-reproduce/tree/main/baselines). Given a control-cell expression profile, perturbation identity, and optional cell-line/batch covariates, the model exports either deterministic ZINB distribution means (`mean`) or sampled counts (`sampling`).

Run all commands from `scVI/` (pass `--help` to `scripts/train.py`, `scripts/predict.py`, or `scripts/predict_calib.py` for full CLI options).

## Prerequisites

- **Environment:** Python 3.10+ with `torch`, `lightning`, `hydra-core`, `omegaconf`, `anndata`, `scanpy`, `numpy`, `pandas`, `pyyaml`, `tqdm`, `h5py`, `torchmetrics`, `transformers`, and `cell_load`.
- **Inputs:** `<CELL_LINE>_raw.h5ad` (`adata.X` expression matrix), a per-perturbation split CSV (`pert` + split column), and optional perturbation embeddings.
- **Default paths:** `--dataset-dir data/h5ad_objects`, `--split-csv "data/csv/DE_DOC_<CELL_LINE>_splitted.csv"`, `--output-dir outputs` (writes to `<output-dir>/<run-name>/`, default `<CELL_LINE>_<mode>`).
- **Optional embeddings & environment overrides:**
  ```bash
  export SCVI_DATA_ROOT=/path/to/data
  export SCVI_DATASET_DIR=/path/to/h5ad_objects
  export SCVI_SPLIT_CSV=/path/to/csv/DE_DOC_HepG2_splitted.csv
  export SCVI_SPLIT_COLUMN=split_calib
  export SCVI_OUTPUT_ROOT=/path/to/run_root
  export SCVI_PERT_EMBEDDING_PATHS="data/embedding/GenePT_gene_protein_embedding_model_3_text.pickle.,data/embedding/additional_genePT_embeddings.pkl"
  ```
  Embeddings can also be passed directly via repeated `--pert-embedding-path` flags.

## Train

```bash
# Cross-cell-line
python scripts/train.py --cell-line HepG2 --mode cross

# Within-cell-line
python scripts/train.py --cell-line Jurkat --mode within \
    --train-split-groups train --test-split-groups test

# PerturbQA (cross-cell-line example)
python scripts/train.py --cell-line RPE1 --mode cross \
    --split-csv data/perturbqa_datasets/rpe1-de.csv --split-column split \
    --test-split-groups test --calib-split-groups "" \
    --use-split-gene-space true --dropped-test-perts-json /path/to/dropped_test_perts_QA.json

# Custom data paths
python scripts/train.py --cell-line HepG2 --mode cross \
    --dataset-dir /path/to/h5ad_objects \
    --split-csv /path/to/csv/DE_DOC_HepG2_splitted.csv \
    --output-dir /path/to/outputs \
    --pert-embedding-path /path/to/embedding/GenePT_gene_protein_embedding_model_3_text.pickle. \
    --pert-embedding-path /path/to/embedding/additional_genePT_embeddings.pkl
```

## Predict (Test & Calibration)

`--prediction-modes` selects `mean` (default), `sampling`, or `both`. If training used custom paths, pass the same `--output-dir`/`--run-name` (or `--run-dir`).

```bash
# Test prediction — cross-cell-line & within-cell-line
python scripts/predict.py --cell-line HepG2 --mode cross --prediction-modes both
python scripts/predict.py --cell-line Jurkat --mode within --prediction-modes both

# Test prediction — PerturbQA
python scripts/predict.py --cell-line RPE1 --mode cross \
    --split-csv data/perturbqa_datasets/rpe1-de.csv --split-column split \
    --test-split-groups test --use-split-gene-space true --prediction-modes both

# Test prediction — custom paths
python scripts/predict.py --cell-line HepG2 --mode cross \
    --output-dir /path/to/outputs \
    --split-csv /path/to/csv/DE_DOC_HepG2_splitted.csv --prediction-modes both

# Calibration-set prediction (for follow-up post-calibration)
python scripts/predict_calib.py --cell-line HepG2 --prediction-modes both
python scripts/predict.py --cell-line Jurkat --mode within \
    --run-name Jurkat_within_calib --test-split-groups calibration --prediction-modes both
```
