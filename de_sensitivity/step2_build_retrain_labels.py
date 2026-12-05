"""
step2_build_retrain_labels.py
=============================

Build "splitted" edgeR DE label files, in the format the original
non-DL training scripts read (majority_vote/, KNN_vote/, logistic_reg/), so MV / KNN / LogReg
can be retrained on edgeR labels without modifying them.

Each file is laid out on the original (pert, gene) grid with the original per-perturbation
split columns, so train/calibration/test perturbations are identical across label sets. Pairs a
method did not test (p_adj NA, or a perturbation it skipped) get label 0 and p_adj 1.

Output: {SPLITTED_DIR}/edgeR/DE_edgeR_{dataset}_splitted.csv with columns
    pert, gene, label, p_adj, logFC, log2FC, split, split_calib, split_80

Usage:
    python step2_build_retrain_labels.py
"""

import os
import numpy as np
import polars as pl

from de_config import DATASETS, label_path, splitted_path

SPLIT_COLS = ["split", "split_calib", "split_80"]


def main():
    for ds in DATASETS:
        grid = pl.scan_csv(label_path("original", ds)).select("pert", "gene", *SPLIT_COLS).collect()
        lab = pl.scan_csv(label_path("edgeR", ds), schema_overrides={"p_adj": pl.Float64, "log2FC": pl.Float64}) \
            .select("pert", "gene", "label", "p_adj", "log2FC").collect()
        out = grid.join(lab, on=["pert", "gene"], how="left").select(
            "pert", "gene",
            pl.col("label").fill_null(0).cast(pl.Int8),
            pl.col("p_adj").fill_null(1.0),
            (pl.col("log2FC") * np.log(2)).alias("logFC"),
            "log2FC", *SPLIT_COLS)
        path = splitted_path("edgeR", ds)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        out.write_csv(path)
        print(f"{ds} edgeR: {out.height} rows, {(out['label'] > 0).sum()} DE -> {path}", flush=True)


if __name__ == "__main__":
    main()
