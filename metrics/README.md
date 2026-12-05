# Evaluation Metrics

Shared classification, curve, continuous expression, DE-overlap, and GO pathway recovery metrics used across all models.

## Python Modules

- `class_metrics.py`: 3-class DE classification metrics (`compute_3class_metrics` — accuracy, balanced accuracy, macro and per-class precision/recall/F1).
- `curve_metrics.py`: threshold-free PR-AUC (average precision) and AUROC metrics (`curve_metrics`, `class_and_curve_metrics`, `plot_curves`).
- `perturb_metrics.py`: continuous expression metrics (MAE, MSE, global/delta/per-perturbation/per-gene Pearson, Wasserstein W1/W2) and DE overlap (`de_overlap` at `@N` and `@50`).

## GO Pathway Enrichment Recovery (R)

`pathway_metrics.R` evaluates Gene Ontology (GO) over-representation recovery using `clusterProfiler::enrichGO()` against an explicit effective background of annotated measured genes (BH-adjusted $p < 0.05$, fold enrichment $> 1$, term size 10–500), computing per-perturbation GO Jaccard overlap and fold-enrichment Spearman correlation.

### Setup (installs R/Bioconductor packages into local `metrics/.go_R/library/`)

```bash
Rscript metrics/setup_go.R
```

### Usage

```bash
DATA_DIR=/path/to/project_perturb_data
Rscript metrics/pathway_metrics.R \
    --prediction ${DATA_DIR}/split1_predictions/cross_full/TranScouter/hepg2-testcalib.csv \
    --truth ${DATA_DIR}/csv/split1/DE_DOC_HepG2_splitted.csv \
    --task cross --dataset hepg2 --split split1 \
    --ontology BP --directions de up down \
    --data-dir ${DATA_DIR} \
    --output-dir path/to/go_output
```

Run `Rscript metrics/pathway_metrics.R --help` for all supported options (`--go-alpha`, `--min-size`, `--max-size`, `--prediction-label-column`, `--truth-label-column`, `--gene-universe`, `--dropped-perts`, `--truth-is-evaluation-set`).
