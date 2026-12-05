# VAE (`VAE_scGen`)

Conditional VAE perturbation prediction model adapted from [scGen](https://github.com/theislab/scgen). Given control cells and perturbation embeddings, the model learns latent perturbation effects and transfers them to unseen perturbations (within cell line) or a held-out cell line (cross cell line).

Run all commands from `VAE/` (pass `--help` to `main.py` for full CLI options).

## Prerequisites

- **Environment:** Python 3.10+ with `torch`, `anndata`, `scanpy`, `numpy`, `pandas`, and `scipy`.
- **Inputs:** `<CELL_LINE>_raw.h5ad` under `--dataset_dir` (`adata.X` expression matrix; perturbation labels in `adata.obs["gene"]`, controls named `non-targeting`), a per-perturbation split CSV (`pert` + split column such as `split_calib`), and perturbation embedding `.pkl` files.
- **Default paths:**
  - `--dataset_dir data/h5ad_objects`
  - `--split_csv_path "data/csv/DE_DOC_{cell}_splitted.csv"`
  - `--embedding_path data/embedding/GenePT_gene_protein_embedding_model_3_text.pickle.`
  - `--missing_embedding_path data/embedding/additional_genePT_embeddings.pkl`
  - `--output_root results`

## Train

```bash
# Cross-cell-line
python main.py --cell_line HepG2 --mode cross --stage train

# Within-cell-line
python main.py --cell_line Jurkat --mode within --stage train \
    --split_set_train train --split_set_test test

# PerturbQA (cross-cell-line example)
python main.py --cell_line RPE1 --mode cross --stage train \
    --split_csv_path "data/perturbqa_datasets/{cell_lower}-de.csv" \
    --split_column split --split_set_test test --split_set_calibration "" \
    --use_split_gene_space true --dropped_test_perts_json /path/to/dropped_test_perts_QA.json

# Custom data paths
python main.py --cell_line HepG2 --mode cross --stage train \
    --dataset_dir /path/to/h5ad_objects \
    --split_csv_path "/path/to/csv/DE_DOC_{cell}_splitted.csv" \
    --embedding_path /path/to/embedding/GenePT_gene_protein_embedding_model_3_text.pickle. \
    --missing_embedding_path /path/to/embedding/additional_genePT_embeddings.pkl \
    --output_root /path/to/results
```

## Predict (Test & Calibration)

If training used custom paths, pass the same path arguments during prediction.

```bash
# Test prediction — cross-cell-line & within-cell-line
python main.py --cell_line HepG2 --mode cross --stage test
python main.py --cell_line Jurkat --mode within --stage test \
    --split_set_train train --split_set_test test

# Test prediction — PerturbQA
python main.py --cell_line RPE1 --mode cross --stage test \
    --split_csv_path "data/perturbqa_datasets/{cell_lower}-de.csv" \
    --split_column split --split_set_test test --use_split_gene_space true

# Calibration-set prediction (for follow-up post-calibration)
python main.py --cell_line HepG2 --mode cross --stage calibration
python main.py --cell_line Jurkat --mode within --stage test \
    --split_set_train train --split_set_test calibration
```

## Outputs

Each run writes to `<output_root>/<CELL_LINE>_<mode>/`:

- `models/best_model.pt`
- `prediction/<CELL_LINE>_cross_test.h5ad`
- `prediction/<CELL_LINE>_within_test.h5ad` and `prediction/<CELL_LINE>_within_test_true.h5ad`
