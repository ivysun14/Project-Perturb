"""
resplit_train_test.py
=====================

Second train / test split ("split2") of the existing DE label files, with the DE labels unchanged.

The original evaluation perturbations (split_calib in {calibration, test}, 40%) all move to the new
training set; the new 40% evaluation set is drawn from the original training perturbations, so the
two evaluation sets are disjoint. As in the original pipeline, perturbations are stratified by their
dominant DE class, and the new evaluation set is divided equally into 'calibration' and 'test'
(60/20/20; calibration + test form the reported 40%).

Output (same format as the input, read by the existing scripts):
    {OUT_DIR}/DE_DOC_{dataset}_splitted.csv with columns
    pert, gene, label, p_value, logFC, log2FC, split_calib (new), split_calib_original

Usage:
    python preprocessing/resplit_train_test.py --dataset K562
"""

import os
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = "/projects/ychen756/project_perturb_data/csv"
OUT_DIR = os.path.join(DATA_DIR, "split2")
TEST_FRACTION = 0.4
SEED = 305


def dominant_class(df, perts):
    """Each perturbation's most frequent DE class; strata with < 2 members merged into the largest."""
    counts = df[df["pert"].isin(perts)].groupby("pert")["label"].value_counts().unstack(fill_value=0) \
        .reindex(columns=[0, 1, 2], fill_value=0)
    dom = counts.idxmax(axis=1)
    sizes = dom.value_counts()
    return dom.replace(list(sizes[sizes < 2].index), sizes.idxmax()).reindex(perts)


def stratified_pick(df, perts, n):
    _, picked = train_test_split(np.array(perts), test_size=n, stratify=dominant_class(df, perts).values,
                                 random_state=SEED)
    return list(picked)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["K562", "RPE1", "HepG2", "Jurkat"])
    args = parser.parse_args()

    # Statistics kept as text so they are written back unchanged
    df = pd.read_csv(os.path.join(DATA_DIR, "split1", f"DE_DOC_{args.dataset}_splitted.csv"),
                     dtype={"p_value": str, "logFC": str, "log2FC": str})
    orig = df.drop_duplicates("pert").set_index("pert")["split_calib"]
    orig_eval = orig.index[orig != "train"].tolist()
    orig_train = orig.index[orig == "train"].tolist()

    n_eval = round(TEST_FRACTION * len(orig))
    new_eval = stratified_pick(df, orig_train, n_eval)
    new_calib = set(stratified_pick(df, new_eval, n_eval // 2))
    new_split = pd.Series("train", index=orig.index)
    new_split[new_eval] = ["calibration" if p in new_calib else "test" for p in new_eval]

    out = df[["pert", "gene", "label", "p_value", "logFC", "log2FC"]].copy()
    out["split_calib"] = df["pert"].map(new_split)
    out["split_calib_original"] = df["split_calib"]

    assert (new_split[orig_eval] == "train").all()
    assert set(new_eval).isdisjoint(orig_eval)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"DE_DOC_{args.dataset}_splitted.csv")
    out.to_csv(path, index=False)

    n = new_split.value_counts()
    print(f"{args.dataset}: {len(orig)} perturbations -> train {n['train']} ({n['train'] / len(orig):.1%}), "
          f"calibration {n['calibration']}, test {n['test']} (eval {(n['calibration'] + n['test']) / len(orig):.1%}); "
          f"original eval perturbations in new train: {len(orig_eval)}/{len(orig_eval)}")
    for name, perts in [("original train", orig_train), ("new train", new_split.index[new_split == "train"]),
                        ("new eval", new_eval)]:
        lab = df.loc[df["pert"].isin(perts), "label"].value_counts(normalize=True).reindex([0, 1, 2], fill_value=0)
        print(f"  {name:15s} label shares non-DE / up / down: {lab[0]:.4f} / {lab[1]:.4f} / {lab[2]:.4f}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
