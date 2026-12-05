# Beyond Expression Prediction: Benchmarking Differential Expression Classification in Single-Cell Perturbation Models

Official code repository for [Sun, He, Zhu, and Chen (2026)](https://www.biorxiv.org/content/10.64898/2026.07.20.739620v1).

We benchmark three non-deep-learning classifiers (Perturbation Majority Vote, GenePT-weighted KNN, and regularized Logistic Regression) and five deep-learning expression models (Scouter, TranScouter, VAE_scGen, scVI, and zero-shot STATE) on 3-class differential expression (DE) classification (upregulated, downregulated, non-DE) across four essential-gene Perturb-seq screens (**K562**, **RPE1**, **HepG2**, **Jurkat**) under two generalization regimes: **unseen perturbations** (within cell line) and **unseen cellular contexts** (cross cell line).

## ⚙️ Environment

```bash
conda env create -f environment.yml
conda activate Project-Perturb
```

`VAE/` and `scVI/` document additional package requirements in their respective READMEs; GO pathway recovery installs its own local R library via `Rscript metrics/setup_go.R`.

## 📦 Data Access & Expected Layout

- **Full-dataset raw `.h5ad` files and processed DE train/test splits:** [Google Drive (`full_data.zip`)](https://drive.google.com/file/d/1ZVLPp0dw3URB-kq_xM1S4ULOsHN67ZRt/view?usp=drive_link)
- **PerturbQA downsampled subsets:** [Google Drive (`perturbqa_datasets.zip`)](https://drive.google.com/file/d/1DQdo-2qhRusCYytc29hToiiUbireV3xb/view?usp=drive_link) or [Genentech/PerturbQA](https://github.com/genentech/PerturbQA)
- **Gene embeddings (GenePT, ESM2, WikiCrow):** [Google Drive (`embeddings/`)](https://drive.google.com/drive/folders/19UTD1Znm4iYnikyUjnHZ7nM4bChTnyeE?usp=drive_link)

Unpack the downloaded data into a single data directory (`DATA=/path/to/project_perturb_data`) organized as:

```text
project_perturb_data/
├── h5ad_objects/          # Raw K562, RPE1, HepG2, Jurkat AnnData files
├── csv/{split1,split2}/   # DE_DOC_{Dataset}_splitted.csv (Wilcoxon/BH labels + splits)
├── embedding/             # GenePT, ESM2, and WikiCrow embedding files
├── perturbqa/             # PerturbQA {dataset}-{de,dir}.csv files
└── common_gene_universe.csv
```

> **Note on data splits:** The processed CSVs store a 60/20/20 `split_calib` partition (`train` / `calibration` / `test`) originally created for calibration hyperparameter tuning. For all final manuscript evaluations, `calibration` and `test` are merged (`combined` / `testcalib`) to form the reported **60/40 train/test split** (see [`preprocessing/README.md`](preprocessing/README.md)).

## 📂 Repository Layout

Method details and commands are in each directory's README.

| Category | Folder | Contents |
| --- | --- | --- |
| **Data & splits** | [`preprocessing/`](preprocessing/README.md) | DE calling and 60/40 train/test splits (split1 & split2) |
| **Baselines** | [`majority_vote/`](majority_vote/README.md) | Perturbation majority-vote classifier |
| | [`KNN_vote/`](KNN_vote/README.md) | Weighted KNN classifier (GenePT + embedding sensitivity) |
| | [`logistic_reg/`](logistic_reg/README.md) | Per-gene L2-regularized multinomial logistic regression |
| **Deep learning** | [`Scouter/`](Scouter/README.md) | Within-cell-line Scouter (+ K562 disjoint-control experiment) |
| | [`TranScouter/`](TranScouter/README.md) | Cross-cell-line TranScouter |
| | [`VAE/`](VAE/README.md) | Adapted scGen variational autoencoder (`VAE_scGen`) |
| | [`scVI/`](scVI/README.md) | `scVI_mean` and `scVI_sampling` |
| | [`STATE/`](STATE/README.md) | Zero-shot cross-cell-line STATE |
| **Evaluation & analysis** | [`metrics/`](metrics/README.md) | Classification, PR/ROC curve, expression, DE-overlap, and GO recovery metrics |
| | [`calibration/`](calibration/README.md) | Post-prediction sparsity calibration (+ ratio sensitivity & alternatives) |
| | [`de_sensitivity/`](de_sensitivity/README.md) | Alternative DE tests (edgeR, DESeq2, t-test, Wilcoxon) & threshold sensitivity |
| | [`EDA/`](EDA/README.md) | Reference and predicted distributional diagnostics |

## 📖 Citation

```bibtex
@article{Sun2026BeyondExpression,
  title   = {Beyond Expression Prediction: Benchmarking Differential Expression Classification in Single-Cell Perturbation Models},
  author  = {Sun, Junwei and He, Yuxun and Zhu, Ouyang and Chen, Yiqun T.},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.07.20.739620},
  url     = {https://www.biorxiv.org/content/10.64898/2026.07.20.739620v1}
}
```
