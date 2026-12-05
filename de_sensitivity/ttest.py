"""
ttest.py
========

Per-cell parametric DE calling: two-sample t-test on log1p(CP10k) expression.

Everything except the test (preprocessing, pooled non-targeting controls, per-perturbation BH,
logFC definition, output columns) matches wilcoxon_tiecorrected.py.

--variance selects the variance model:
    welch   unequal variances, as in scanpy's default rank_genes_groups(method="t-test")
    pooled  equal variances (Student)

Computed from per-group means and variances (ttest_ind_from_stats); genes with zero variance in
both groups get p = 1, as in scanpy.

Output: DE_ttest_{variance}_{dataset}.csv with columns
    pert, gene, label, p_value (raw), p_adj (BH), logFC, log2FC

Usage:
    python ttest.py --dataset K562 --variance pooled [--test_run]
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
from scipy.stats import ttest_ind_from_stats
from statsmodels.stats.multitest import multipletests

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from preprocessing.data_utility import resolve_repeats

DATA_DIR = "/projects/ychen756/project_perturb_data"
CONTROL = "non-targeting"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["K562", "RPE1", "HepG2", "Jurkat"])
    parser.add_argument("--variance", required=True, choices=["pooled", "welch"])
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--out_dir", default=os.path.join(DATA_DIR, "de_sensitivity"))
    parser.add_argument("--test_run", action="store_true", help="Only the first 3 perturbations")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # read in adata and normalize
    adata = ad.read_h5ad(os.path.join(DATA_DIR, "h5ad_objects", f"{args.dataset}_raw.h5ad"))
    print(f"Loaded {args.dataset}: {adata.shape[0]} cells x {adata.shape[1]} genes", flush=True)
    adata = resolve_repeats(adata, gene_row="gene_name")
    sc.pp.normalize_total(adata, target_sum=1e4, key_added="size_factors")
    sc.pp.log1p(adata)

    # get control mean and variance
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    genes = adata.var["gene_name"].values
    labels = adata.obs["gene"].values
    ctrl = X[labels == CONTROL]
    # float64 avoids p-value underflow
    ctrl_mean = ctrl.mean(axis=0, dtype=np.float64)
    ctrl_var = ctrl.var(axis=0, ddof=1, dtype=np.float64)
    n_ctrl = ctrl.shape[0]
    perts = [p for p in pd.unique(labels) if p != CONTROL]
    if args.test_run:
        perts = perts[:3]
    print(f"{len(perts)} perturbations vs {n_ctrl} control cells, {args.variance} variance", flush=True)

    results = []
    for i, pert in enumerate(perts):
        pert_expr = X[labels == pert]
        pert_mean = pert_expr.mean(axis=0, dtype=np.float64)
        pert_var = pert_expr.var(axis=0, ddof=1, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            _, pvals = ttest_ind_from_stats(pert_mean, np.sqrt(pert_var), len(pert_expr),
                                            ctrl_mean, np.sqrt(ctrl_var), n_ctrl,
                                            equal_var=args.variance == "pooled")
        pvals = np.nan_to_num(pvals, nan=1.0)
        padj = multipletests(pvals, method="fdr_bh")[1]
        logfc = pert_mean - ctrl_mean
        log2fc = logfc / np.log(2)
        label = np.where(padj < args.alpha, np.where(log2fc > 0, 1, 2), 0)
        results.append(pd.DataFrame({"pert": pert, "gene": genes, "label": label,
                                     "p_value": pvals, "p_adj": padj,
                                     "logFC": logfc, "log2FC": log2fc}))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(perts)} perturbations done", flush=True)

    df = pd.concat(results, ignore_index=True)
    print(f"Label counts:\n{df['label'].value_counts().sort_index()}")
    suffix = "_testrun" if args.test_run else ""
    out_path = os.path.join(args.out_dir, "labels", f"ttest_{args.variance}", f"DE_ttest_{args.variance}_{args.dataset}{suffix}.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
