# Sparsity-Calibration Ratio ($r$) Sensitivity

Evaluates split1 predictions for Scouter (within-cell-line), TranScouter (cross-cell-line), and zero-shot STATE (cross-cell-line) across sparsity calibration ratios $r \in \{0.4, 0.6, 0.8, 1.0, 1.2\}$ across all four datasets (`k562`, `rpe1`, `hepg2`, `jurkat`).

## Method

For each gene $g$, the control zero fraction $z_g$ is estimated from matched within-line controls (Scouter) or pooled controls from the three training cell lines (TranScouter, STATE). Predicted perturbed values at or below the $q_g = \min(r \cdot z_g, 1)$ quantile are set to zero; held-out controls are preserved unchanged. Predicted DE is called with Wilcoxon rank-sum + BH ($p_{\text{adj}} < 0.01$, no fold-change cutoff), and cross-cell-line metrics restrict to `common_gene_universe.csv` and exclude `split1_metrics/dropped_test_perts.json`.

## Commands

Run from the repository root (`--index`: `0–11` for `reference` across 3 models × 4 datasets; `0–47` for `prepare`/`de`/`metrics` across 3 models × 4 datasets × 4 ratios `{0.4, 0.6, 0.8, 1.2}`):

```bash
# Recompute r=1.0 reference rows from existing calibrated outputs (index 0..11)
python calibration/sensitivity/run_sensitivity.py --stage reference --index 0

# Run a sensitivity (model, dataset, r) task (index 0..47)
python calibration/sensitivity/run_sensitivity.py --stage prepare --index 0
python calibration/sensitivity/run_sensitivity.py --stage de --index 0 --workers 4
python calibration/sensitivity/run_sensitivity.py --stage metrics --index 0

# Collect all 60 metric rows into calibration/sensitivity/metrics_sensitivity.csv
python calibration/sensitivity/run_sensitivity.py --stage collect
```
