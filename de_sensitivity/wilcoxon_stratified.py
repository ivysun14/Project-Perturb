"""
wilcoxon_stratified.py
======================

Per-cell DE calling with the van Elteren test: a Wilcoxon rank-sum test stratified by gem_group.

Each perturbed cell is ranked only against control cells from its own gem group, and the
per-stratum rank sums are combined with van Elteren's 1/(N_s + 1) weights.

Per stratum s with n_s perturbed and m_s control cells (N_s = n_s + m_s), midranks R give
    W_s = sum of perturbed-cell ranks,  E[W_s] = n_s (N_s + 1) / 2
    Var[W_s] = n_s m_s / (N_s (N_s - 1)) * sum_i (R_i - (N_s + 1) / 2)^2
the exact permutation variance of midranks, which equals the tie-corrected formula.
    z = sum_s w_s (W_s - E[W_s]) / sqrt(sum_s w_s^2 Var[W_s]),  w_s = 1 / (N_s + 1)

logFC: weighted mean of within-stratum mean(log1p) differences, weights n_s m_s / (N_s + 1).

Preprocessing, per-perturbation BH and output columns (p_value raw, p_adj BH) match
wilcoxon_tiecorrected.py; no continuity correction.

Usage:
    python wilcoxon_stratified.py --dataset K562 [--test_run]
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
from scipy.stats import norm, rankdata
from statsmodels.stats.multitest import multipletests

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from preprocessing.data_utility import resolve_repeats

DATA_DIR = "/projects/ychen756/project_perturb_data"
CONTROL = "non-targeting"


def van_elteren(pert_by_stratum, ctrl_by_stratum):
    """Two-sided van Elteren p-values and stratified logFC for every gene (columns)."""
    num, var, effect, effect_weight = 0.0, 0.0, 0.0, 0.0
    for s, pert in pert_by_stratum.items():
        ctrl = ctrl_by_stratum[s]
        n, m = len(pert), len(ctrl)
        N = n + m
        R = rankdata(np.vstack([pert, ctrl]), axis=0)
        w = 1.0 / (N + 1)
        num = num + w * (R[:n].sum(axis=0) - n * (N + 1) / 2)
        var = var + w ** 2 * n * m / (N * (N - 1)) * ((R - (N + 1) / 2) ** 2).sum(axis=0)
        effect = effect + n * m * w * (pert.mean(axis=0) - ctrl.mean(axis=0))
        effect_weight += n * m * w
    # Genes constant within every stratum: p = 1
    with np.errstate(divide="ignore", invalid="ignore"):
        z = num / np.sqrt(var)
    return np.where(var > 0, 2 * norm.sf(np.abs(z)), 1.0), effect / effect_weight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["K562", "RPE1", "HepG2", "Jurkat"])
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--out_dir", default=os.path.join(DATA_DIR, "de_sensitivity"))
    parser.add_argument("--test_run", action="store_true", help="Only the first 3 perturbations")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    adata = ad.read_h5ad(os.path.join(DATA_DIR, "h5ad_objects", f"{args.dataset}_raw.h5ad"))
    print(f"Loaded {args.dataset}: {adata.shape[0]} cells x {adata.shape[1]} genes", flush=True)
    adata = resolve_repeats(adata, gene_row="gene_name")
    sc.pp.normalize_total(adata, target_sum=1e4, key_added="size_factors")
    sc.pp.log1p(adata)

    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    genes = adata.var["gene_name"].values
    labels = adata.obs["gene"].values
    gem_groups = adata.obs["gem_group"].values
    is_ctrl = labels == CONTROL
    ctrl_by_stratum = {s: X[is_ctrl & (gem_groups == s)] for s in np.unique(gem_groups[is_ctrl])}
    perts = [p for p in pd.unique(labels) if p != CONTROL]
    if args.test_run:
        perts = perts[:3]
    print(f"{len(perts)} perturbations, {len(ctrl_by_stratum)} gem groups with controls", flush=True)

    results = []
    for i, pert in enumerate(perts):
        is_pert = labels == pert
        pert_by_stratum = {s: X[is_pert & (gem_groups == s)] for s in np.unique(gem_groups[is_pert])}
        pvals, logfc = van_elteren(pert_by_stratum, ctrl_by_stratum)
        padj = multipletests(pvals, method="fdr_bh")[1]
        log2fc = logfc / np.log(2)
        label = np.where(padj < args.alpha, np.where(log2fc > 0, 1, 2), 0)
        results.append(pd.DataFrame({"pert": pert, "gene": genes, "label": label,
                                     "p_value": pvals, "p_adj": padj,
                                     "logFC": logfc, "log2FC": log2fc}))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(perts)} perturbations done", flush=True)

    df = pd.concat(results, ignore_index=True)
    print(f"Label counts:\n{df['label'].value_counts().sort_index()}")
    out_path = os.path.join(args.out_dir, "labels", "wilcoxon_stratified", f"DE_wilcoxon_stratified_{args.dataset}{'_testrun' if args.test_run else ''}.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
