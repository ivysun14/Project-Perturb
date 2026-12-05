# scVI (`scVI_mean` & `scVI_sampling`)

Perturbation prediction model based on scVI, adapted from [ArcInstitute/state-reproduce baselines](https://github.com/ArcInstitute/state-reproduce/tree/main/baselines). Given a control-cell expression profile, perturbation identity, and optional cell-line/batch covariates, the model exports either deterministic ZINB distribution means (`mean`) or sampled counts (`sampling`).

Run all commands from `scVI/` (pass `--help` to `scripts/train.py`, `scripts/predict.py`, or `scripts/predict_calib.py` for full CLI options).

## Prerequisites

- **Environment:** Python 3.10+ with `torch`, `lightning`, `hydra-core`, `omegaconf`, `anndata`, `scanpy`, `numpy`, `pandas`, `pyyaml`, `tqdm`, `h5py`, `torchmetrics`, `transformers`, and `cell_load`.
- **Inputs:** `<CELL_LINE>_raw.h5ad` (`adata.X` expression matrix), a per-perturbation split CSV (`pert` + split column), and required perturbation embeddings.
- **Default paths:** `--dataset-dir data/h5ad_objects`, `--split-csv "data/csv/DE_DOC_<CELL_LINE>_splitted.csv"`, `--output-dir outputs` (writes to `<output-dir>/<run-name>/`, default `<CELL_LINE>_<mode>`).
- **Required embeddings & environment overrides:**
  ```bash
  export SCVI_DATA_ROOT=/path/to/data
  export SCVI_DATASET_DIR=/path/to/h5ad_objects
  export SCVI_SPLIT_CSV="/path/to/csv/DE_DOC_{cell_line}_splitted.csv"
  export SCVI_SPLIT_COLUMN=split_calib
  export SCVI_OUTPUT_ROOT=/path/to/run_root
  export SCVI_PERT_EMBEDDING_PATHS="data/embedding/GenePT_gene_protein_embedding_model_3_text.pickle.,data/embedding/additional_genePT_embeddings.pkl"
  ```
  Embeddings can also be passed directly via repeated `--pert-embedding-path` flags. In `SCVI_SPLIT_CSV`, `{cell_line}` is replaced by the value of `--cell-line`.

## Train

```bash
# Cross-cell-line
python scripts/train.py --cell-line HepG2 --mode cross \
    --train-split-groups train,test --test-split-groups test,calibration

# Within-cell-line
python scripts/train.py --cell-line Jurkat --mode within \
    --train-split-groups train --test-split-groups test,calibration

# PerturbQA (cross-cell-line example)
python scripts/train.py --cell-line RPE1 --mode cross \
    --split-csv "${SCVI_DATA_ROOT}/perturbqa_datasets/rpe1-de.csv" --split-column split \
    --train-split-groups train,test --test-split-groups test --calib-split-groups "" \
    --use-split-gene-space true \
    --dropped-test-perts-json "${SCVI_DATA_ROOT}/perturbqa_metrics/dropped_test_perts_QA.json" \
    --output-dir "${SCVI_OUTPUT_ROOT}/outputs_qa_AD"
```

## Predict (Test & Calibration)

`--prediction-modes` selects `mean` (default), `sampling`, or `both`. If training used custom paths, pass the same `--output-dir`/`--run-name` (or `--run-dir`).

```bash
# Test prediction — cross-cell-line & within-cell-line
python scripts/predict.py --cell-line HepG2 --mode cross --prediction-modes both
python scripts/predict.py --cell-line Jurkat --mode within --prediction-modes both

# Test prediction — PerturbQA
python scripts/predict.py --cell-line RPE1 --mode cross \
    --output-dir "${SCVI_OUTPUT_ROOT}/outputs_qa_AD" \
    --split-csv "${SCVI_DATA_ROOT}/perturbqa_datasets/rpe1-de.csv" --split-column split \
    --test-split-groups test --use-split-gene-space true \
    --dropped-test-perts-json "${SCVI_DATA_ROOT}/perturbqa_metrics/dropped_test_perts_QA.json" \
    --prediction-modes both

# Cross-cell-line split2 evaluation (using saved split1 checkpoint)
python scripts/predict_split2_cross.py --cell_line HepG2 \
    --old_run "${SCVI_OUTPUT_ROOT}/outputs/HepG2_cross" \
    --output_dir "${SCVI_OUTPUT_ROOT}/outputs_split2/HepG2_cross" \
    --data_root "${SCVI_DATA_ROOT}" \
    --split2_csv "${SCVI_DATA_ROOT}/csv/split2/DE_DOC_HepG2_splitted.csv"
```
