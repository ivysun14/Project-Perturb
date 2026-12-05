"""
pseudobulk.py
=============

Build per-gem-group pseudobulk counts, the input of edgeR.R and DESeq2.R: raw UMI counts summed
over cells within each (perturbation, gem_group), for perturbed and non-targeting cells alike
(Nadig et al. 2025).

Outputs (in --out_dir):
    {dataset}_pseudobulk.h5              dataset "counts": int32, samples x genes
    {dataset}_pseudobulk_samples.csv     one row per sample: pert, gem_group, n_cells
    {dataset}_pseudobulk_genes.csv       gene order of the counts columns

Usage:
    python pseudobulk.py --dataset K562
"""

import os
import argparse
import numpy as np
import pandas as pd
import anndata as ad
import h5py
import scipy.sparse as sp

DATA_DIR = "/projects/ychen756/project_perturb_data"


def indicator(codes, n_groups):
    """Sparse (n_groups x n_items) 0/1 matrix mapping each item to its group."""
    return sp.csr_matrix((np.ones(len(codes), dtype=np.float32), (codes, np.arange(len(codes)))),
                         shape=(n_groups, len(codes)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["K562", "RPE1", "HepG2", "Jurkat"])
    parser.add_argument("--out_dir", default=os.path.join(DATA_DIR, "de_sensitivity", "pseudobulk"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    adata = ad.read_h5ad(os.path.join(DATA_DIR, "h5ad_objects", f"{args.dataset}_raw.h5ad"))
    print(f"Loaded {args.dataset}: {adata.shape[0]} cells x {adata.shape[1]} genes", flush=True)

    obs = adata.obs[["gene", "gem_group"]].astype(str)
    sample_codes, sample_keys = pd.factorize(obs["gene"] + "|" + obs["gem_group"])
    pb = indicator(sample_codes, len(sample_keys)) @ adata.X

    # Sum duplicated gene names so counts stay integer
    gene_codes, genes = pd.factorize(adata.var["gene_name"])
    pb = (indicator(gene_codes, len(genes)) @ pb.T).T
    pb = np.rint(pb).astype(np.int32)

    samples = pd.DataFrame([k.split("|") for k in sample_keys], columns=["pert", "gem_group"])
    samples["n_cells"] = np.bincount(sample_codes)
    print(f"{len(samples)} pseudobulk samples x {len(genes)} genes "
          f"({samples['pert'].nunique()} perturbations incl. control)")

    prefix = os.path.join(args.out_dir, f"{args.dataset}_pseudobulk")
    with h5py.File(f"{prefix}.h5", "w") as f:
        f.create_dataset("counts", data=pb, compression="gzip", chunks=(min(256, len(pb)), len(genes)))
    samples.to_csv(f"{prefix}_samples.csv", index=False)
    pd.Series(genes, name="gene").to_csv(f"{prefix}_genes.csv", index=False)
    print(f"Saved to {prefix}*")


if __name__ == "__main__":
    main()
