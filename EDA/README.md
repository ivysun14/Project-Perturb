# Exploratory Data Analysis (EDA)

Computes and plots reference expression/DE distributions, gene/perturbation covariances, and observed-vs.-predicted expression diagnostics. Input paths are centralized in `config.py`.

## Commands

Run from `EDA/` (`--dataset`: `k562`, `rpe1`, `hepg2`, `jurkat`):

```bash
# 1. Compute reference summary statistics and covariance matrices
python compute_gene_stats.py --dataset k562
python compute_de_profile_stats.py --dataset k562
python compute_covariance.py --dataset k562 --n_top_genes 500

# 2. Plot reference distributions and covariance heatmaps
python plot_expression_distributions.py
python plot_de_distributions.py
python plot_covariance.py --dataset k562

# 3. Compare model predictions against reference profiles (--model: Scouter, TranScouter, STATE; --calibration: none, sparsity)
python plot_model_prediction_eda.py --model Scouter --dataset k562 --calibration none
python plot_model_prediction_eda.py --model TranScouter --dataset rpe1 --calibration sparsity
```

## Scripts & Outputs

| Script | Output directory / key files |
| --- | --- |
| `compute_gene_stats.py` | `results/gene_stats_{dataset}.csv` (per-gene mean, variance, zero fraction, quantiles) |
| `compute_de_profile_stats.py` | `results/{gene,pert}_de_stats_{dataset}.csv` (DE rates, up/down counts, logFC stats) |
| `compute_covariance.py` | `results/{gene,pert}_covariance_{dataset}.npz` (top-$N$ gene & perturbation covariances) |
| `plot_expression_distributions.py` | `figures/gene_*.pdf` (marginal, mean–variance, and control-vs.-perturbed distributions) |
| `plot_de_distributions.py` | `figures/{gene,pert}_*de*.pdf` (logFC, DE rate, and up/down asymmetry plots) |
| `plot_covariance.py` | `figures/{gene,pert}_covariance_{dataset}.pdf` (clustered correlation heatmaps) |
| `plot_model_prediction_eda.py` | `figures/{model}_{dataset}_{calibration}/*.pdf` & `results/.../gene_summary.csv` |
| `plot_pert_mean_de_only.py` | `figures/` (perturbation mean-expression plots restricted to DE pairs) |
