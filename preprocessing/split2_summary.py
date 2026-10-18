"""
split2_summary.py
=================

Statistics of the original and the second ("split2") train / calibration / test split, and a figure
of how (perturbation, gene) pairs move from the original to the new split.

Outputs (preprocessing/results/):
    split2_statistics.csv      per dataset x scheme x split: perturbations, pairs, label shares
    split2_movement_counts.csv pairs by original x new split, per dataset
    split2_movement.pdf/.png   alluvial plot of pairs from the original to the new split, per dataset

Usage:
    python preprocessing/split2_summary.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, ".claude", "skills", "paper-plot", "scripts"))
from paper_style import set_style, save_figure, SAKURA

SPLIT2_DIR = "/projects/ychen756/project_perturb_data/csv/split2"
RESULTS_DIR = os.path.join(REPO, "preprocessing", "results")
DATASETS = ["K562", "RPE1", "HepG2", "Jurkat"]
SPLITS = ["train", "calibration", "test"]
SPLIT_COLORS = {"train": SAKURA[3], "calibration": SAKURA[4], "test": SAKURA[6]}


def load(ds):
    return pd.read_csv(os.path.join(SPLIT2_DIR, f"DE_DOC_{ds}_splitted.csv"),
                       usecols=["pert", "label", "split_calib", "split_calib_original"])


def statistics(df, ds):
    rows = []
    for scheme, col in [("original", "split_calib_original"), ("split2", "split_calib")]:
        groups = {s: df[col] == s for s in SPLITS}
        groups["calibration + test"] = df[col] != "train"
        for split, mask in groups.items():
            sub = df[mask]
            shares = sub["label"].value_counts(normalize=True).reindex([0, 1, 2], fill_value=0)
            rows.append({"dataset": ds, "scheme": scheme, "split": split,
                         "n_perturbations": sub["pert"].nunique(),
                         "pct_perturbations": 100 * sub["pert"].nunique() / df["pert"].nunique(),
                         "n_pairs": len(sub), "pct_pairs": 100 * len(sub) / len(df),
                         "pct_non_de": 100 * shares[0], "pct_up": 100 * shares[1], "pct_down": 100 * shares[2]})
    return rows


def plot_movement(moves):
    """Alluvial plot: original-split blocks (left) joined to new-split blocks (right) by bands whose width
    is the share of pairs; bands colored by original split."""
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(32, 11))
    gap, w = 0.03, 0.12
    xs = np.linspace(w, 1 - w, 100)
    smooth = 3 * ((xs - w) / (1 - 2 * w)) ** 2 - 2 * ((xs - w) / (1 - 2 * w)) ** 3
    for ax, ds in zip(axes, DATASETS):
        m = moves[ds] / moves[ds].to_numpy().sum()
        left_top = dict(zip(SPLITS, 1 + 2 * gap - np.concatenate([[0], np.cumsum(m.sum(axis=1).to_numpy())[:-1]])
                            - gap * np.arange(len(SPLITS))))
        right_top = dict(zip(SPLITS, 1 + 2 * gap - np.concatenate([[0], np.cumsum(m.sum(axis=0).to_numpy())[:-1]])
                             - gap * np.arange(len(SPLITS))))
        for x0, tops, sizes, side in [(0, left_top, m.sum(axis=1), "left"), (1 - w, right_top, m.sum(axis=0), "right")]:
            for s in SPLITS:
                if sizes[s] > 0:
                    ax.add_patch(plt.Rectangle((x0, tops[s] - sizes[s]), w, sizes[s], facecolor=SPLIT_COLORS[s],
                                               edgecolor="#444444", linewidth=1.5))
                    ax.text(-0.02 if side == "left" else 1.02, tops[s] - sizes[s] / 2,
                            f"{s.capitalize()}\n{100 * sizes[s]:.0f}%", ha="right" if side == "left" else "left",
                            va="center", fontsize=18, fontweight="bold")
        l_cur, r_cur = dict(left_top), dict(right_top)
        for orig in SPLITS:
            for new in SPLITS:
                f = m.loc[orig, new]
                if f == 0:
                    continue
                top = l_cur[orig] + (r_cur[new] - l_cur[orig]) * smooth
                ax.fill_between(xs, top - f, top, color=SPLIT_COLORS[orig], alpha=0.55, linewidth=0)
                l_cur[orig] -= f
                r_cur[new] -= f
        ax.set_xlim(-0.3, 1.3)
        ax.set_ylim(-0.02, 1 + 2 * gap + 0.02)
        ax.set_xticks([w / 2, 1 - w / 2], ["Original", "split2"])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(ds, fontweight="bold")
    fig.suptitle("Flow of perturbation-gene pairs from the original split to split2 (percent of all pairs)",
                 fontsize=24, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.legend(handles=[Patch(facecolor=SPLIT_COLORS[s], edgecolor="#444444", label=s.capitalize()) for s in SPLITS],
               ncol=3, loc="lower center", frameon=False, fontsize=18, title="Split (band color = original split)")
    return fig


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows, moves = [], {}
    for ds in DATASETS:
        df = load(ds)
        rows += statistics(df, ds)
        moves[ds] = pd.crosstab(df["split_calib_original"], df["split_calib"]).reindex(index=SPLITS, columns=SPLITS, fill_value=0)
        print(f"{ds}: pairs by original (rows) x new (columns)\n{moves[ds]}", flush=True)
    stats = pd.DataFrame(rows)
    stats.round(3).to_csv(os.path.join(RESULTS_DIR, "split2_statistics.csv"), index=False)
    pd.concat(moves, names=["dataset", "original_split"]).to_csv(os.path.join(RESULTS_DIR, "split2_movement_counts.csv"))
    set_style()
    save_figure(plot_movement(moves), os.path.join(RESULTS_DIR, "split2_movement.pdf"))


if __name__ == "__main__":
    main()
