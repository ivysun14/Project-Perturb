"""
wilcoxon_tiecorrected.py
========================

Re-run the original per-cell DE calling (preprocessing/DE_DOC_stats.py) with tie correction.

Uses scipy.stats.mannwhitneyu with its defaults (tie and continuity correction) instead of the
original's ranksums; everything else (preprocessing, pooled non-targeting controls,
per-perturbation BH, logFC definition) is identical to the original.
Output columns: pert, gene, label, p_value (raw), p_adj (BH), logFC, log2FC.

Usage:
    python wilcoxon_tiecorrected.py --dataset K562 [--test_run]
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from preprocessing.data_utility import resolve_repeats

DATA_DIR = "/projects/ychen756/project_perturb_data"
CONTROL = "non-targeting"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["K562", "RPE1", "HepG2", "Jurkat"])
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

    # get control and perturbations
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    genes = adata.var["gene_name"].values
    labels = adata.obs["gene"].values
    # float64 avoids p-value underflow
    ctrl = X[labels == CONTROL].astype(np.float64)
    ctrl_mean = ctrl.mean(axis=0)
    perts = [p for p in pd.unique(labels) if p != CONTROL]
    if args.test_run:
        perts = perts[:3]
    print(f"{len(perts)} perturbations vs {ctrl.shape[0]} control cells", flush=True)

    # for each unique perturbation conduct the test
    results = []
    for i, pert in enumerate(perts):
        pert_expr = X[labels == pert].astype(np.float64)
        _, pvals = mannwhitneyu(pert_expr, ctrl, use_continuity=True, alternative="two-sided",
                                axis=0, method="auto")
        padj = multipletests(pvals, method="fdr_bh")[1]
        logfc = pert_expr.mean(axis=0) - ctrl_mean
        log2fc = logfc / np.log(2)
        label = np.where(padj < args.alpha, np.where(log2fc > 0, 1, 2), 0)
        results.append(pd.DataFrame({"pert": pert, "gene": genes, "label": label,
                                     "p_value": pvals, "p_adj": padj,
                                     "logFC": logfc, "log2FC": log2fc}))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(perts)} perturbations done", flush=True)

    df = pd.concat(results, ignore_index=True)
    print(f"Label counts:\n{df['label'].value_counts().sort_index()}")
    out_path = os.path.join(args.out_dir, "labels", "wilcoxon_tiecorrected", f"DE_wilcoxon_tiecorrected_{args.dataset}{'_testrun' if args.test_run else ''}.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
