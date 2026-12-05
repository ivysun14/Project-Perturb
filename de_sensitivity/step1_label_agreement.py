"""
step1_label_agreement.py
========================

How well are (perturbation, gene) up / down / non-DE classes preserved across DE calling
methods? Compares the original labels with the six re-called label sets on all pairs of each
dataset.

Untested pairs (edgeR filterByExpr / DESeq2 independent filtering, p_adj NA; plus the single-
cell Jurkat perturbation skipped by both) keep label 0, as a benchmark would use them, and are
reported separately.

Outputs (results/):
    step1_label_agreement.pdf               (A) pairwise Cohen's kappa, (B) class retention
    step1_de_call_rate.pdf                  (A) DE call rate vs original, (B) up/down make-up
    step1_label_agreement_by_method.csv     per dataset x method: composition, kappa, retention
    step1_direction_and_fate.pdf            (A) direction agreement, (B) fate of original down pairs
    step1_kappa_pairwise.csv                per dataset: kappa and 3x3 confusion counts per pair of label sets
    step1_original_class_fate.csv           per dataset x method: what original up / down pairs become

Usage:
    python step1_label_agreement.py [--plot_only]
"""

import os
import argparse
import itertools
import numpy as np
import pandas as pd
import polars as pl
import matplotlib
import matplotlib.pyplot as plt

from de_config import (DATASETS, METHODS, PLOT_METHODS, METHOD_DISPLAY, METHOD_COLORS, FILTERING_METHODS,
                       RESULTS_DIR, AGREEMENT_CMAP, CLASS_COLORS, label_path, set_style, save_figure)

CLASSES = {0: "Non-DE", 1: "Up", 2: "Down"}
DS_MARKERS = {"K562": "o", "RPE1": "s", "HepG2": "^", "Jurkat": "D"}


def load_labels(ds):
    """One row per (pert, gene) of the original grid; one label column per method."""
    df = pl.scan_csv(label_path("original", ds)).select(
        "pert", "gene", pl.col("label").cast(pl.Int8).alias("original")).collect()
    for m in METHODS[1:]:
        lab = pl.scan_csv(label_path(m, ds), schema_overrides={"p_adj": pl.Float64}).select(
            "pert", "gene", pl.col("label").cast(pl.Int8).alias(m),
            pl.col("p_adj").is_null().alias(f"{m}_untested")).collect()
        # Perturbations skipped by a method count as untested
        df = df.join(lab, on=["pert", "gene"], how="left").with_columns(
            pl.col(m).fill_null(0), pl.col(f"{m}_untested").fill_null(True))
    print(f"{ds}: {df.height} pairs", flush=True)
    return df


def confusion(df, a, b):
    """3x3 counts, rows = label set a, columns = label set b."""
    cm = np.zeros((3, 3), dtype=np.int64)
    for (i, j, n) in df.group_by(a, b).len().iter_rows():
        cm[i, j] = n
    return cm


def cohen_kappa(cm):
    n = cm.sum()
    p_obs = np.trace(cm) / n
    p_exp = (cm.sum(1) * cm.sum(0)).sum() / n ** 2
    return (p_obs - p_exp) / (1 - p_exp)


def compute_tables():
    by_method, pairwise, fate = [], [], []
    for ds in DATASETS:
        df = load_labels(ds)
        cms = {(a, b): confusion(df, a, b) for a, b in itertools.combinations(METHODS, 2)}
        for (a, b), cm in cms.items():
            pairwise.append({"dataset": ds, "method_a": a, "method_b": b, "kappa": cohen_kappa(cm),
                             **{f"n_{i}{j}": int(cm[i, j]) for i in range(3) for j in range(3)}})
        # Where original up / down pairs end up, separating tested from untested non-DE
        for m in METHODS[1:]:
            counts = df.filter(pl.col("original") > 0).group_by("original", m, f"{m}_untested").len()
            for orig, lab, untested, n_pairs in counts.iter_rows():
                outcome = CLASSES[lab] if lab > 0 else ("Non-DE (untested)" if untested else "Non-DE (tested)")
                fate.append({"dataset": ds, "method": m, "original_class": CLASSES[orig],
                             "outcome": outcome, "n": n_pairs})
        n = df.height
        for m in METHODS:
            counts = df[m].value_counts().to_dict(as_series=False)
            counts = dict(zip(counts[m], counts["count"]))
            row = {"dataset": ds, "method": m, "n_pairs": n,
                   "pct_up": 100 * counts.get(1, 0) / n, "pct_down": 100 * counts.get(2, 0) / n,
                   "pct_untested": 100 * df[f"{m}_untested"].mean() if m in FILTERING_METHODS else 0.0}
            if m != "original":
                cm = cms[("original", m)]   # rows: original class, columns: this method
                row["kappa_vs_original"] = cohen_kappa(cm)
                for c, name in CLASSES.items():
                    row[f"retained_{name}"] = 100 * cm[c, c] / cm[c].sum()
                row["flip_Up_to_Down"] = 100 * cm[1, 2] / cm[1].sum()
                row["flip_Down_to_Up"] = 100 * cm[2, 1] / cm[2].sum()
                row["gained_DE_from_NonDE"] = 100 * cm[0, 1:].sum() / cm[0].sum()
            by_method.append(row)
        del df

    fate = pd.DataFrame(fate).groupby(["dataset", "method", "original_class", "outcome"], as_index=False).n.sum()
    fate["pct"] = 100 * fate.n / fate.groupby(["dataset", "method", "original_class"]).n.transform("sum")
    return pd.DataFrame(by_method), pd.DataFrame(pairwise), fate


def plot(by_method, pairwise):
    set_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(30, 11), gridspec_kw={"width_ratios": [1, 1.25]})

    # (A) mean kappa across datasets, symmetric matrix
    k = len(PLOT_METHODS)
    mean_k = pairwise.groupby(["method_a", "method_b"])["kappa"].mean()
    mat = np.eye(k)
    for i, j in itertools.combinations(range(k), 2):
        mat[i, j] = mat[j, i] = mean_k[(PLOT_METHODS[i], PLOT_METHODS[j])]
    # Color scale starts at 0.5
    im = ax_a.imshow(mat, cmap=AGREEMENT_CMAP, vmin=0.5, vmax=1)
    for i in range(k):
        for j in range(k):
            ax_a.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=18,
                      color="white" if mat[i, j] > 0.9 else "black")
    ticks = [METHOD_DISPLAY[m] for m in PLOT_METHODS]
    ax_a.set_xticks(range(k), ticks, rotation=45, ha="right")
    ax_a.set_yticks(range(k), ticks)
    ax_a.set_title("(A) Pairwise agreement of 3-class DE labels")
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.03)
    cbar.set_label("Cohen's κ (mean over 4 datasets)", fontweight="bold", fontsize=20)
    cbar.ax.tick_params(labelsize=18)

    # (B) retention of each original class under each method
    new = PLOT_METHODS[1:]
    width = 0.8 / len(new)
    for ci, name in enumerate(["Up", "Down", "Non-DE"]):
        for mi, m in enumerate(new):
            x = ci + (mi - (len(new) - 1) / 2) * width
            vals = by_method[by_method.method == m].set_index("dataset")[f"retained_{name}"]
            ax_b.bar(x, vals.mean(), width * 0.92, color=METHOD_COLORS[m], edgecolor="black",
                     label=METHOD_DISPLAY[m].replace("\n", " ") if ci == 0 else None)
            for ds in DATASETS:
                ax_b.scatter(x, vals[ds], marker=DS_MARKERS[ds], s=70, facecolor="white",
                             edgecolor="black", zorder=3)
    ax_b.set_xticks(range(3), ["Up", "Down", "Non-DE"])
    ax_b.set_xlabel("Class under the original labels")
    ax_b.set_ylabel("Pairs keeping the same class (%)")
    ax_b.set_ylim(0, 105)
    ax_b.set_title("(B) Retention of original classes by each method")
    ax_b.grid(axis="y", alpha=0.3)
    # Figure-level legends below panel B
    method_handles, method_labels = ax_b.get_legend_handles_labels()
    fig.legend(method_handles, method_labels, title="DE method", ncol=3,
               loc="upper center", bbox_to_anchor=(0.69, 0.02), frameon=False, title_fontsize=18)
    ds_handles = [plt.Line2D([], [], marker=DS_MARKERS[ds], linestyle="", markersize=11,
                             markerfacecolor="white", markeredgecolor="black") for ds in DATASETS]
    fig.legend(ds_handles, DATASETS, title="Dataset", ncol=4, loc="upper center",
               bbox_to_anchor=(0.69, -0.12), frameon=False, title_fontsize=18)

    fig.suptitle("Agreement of (perturbation, gene) DE classes across DE calling methods",
                 fontsize=24, fontweight="bold")
    out = os.path.join(RESULTS_DIR, "step1_label_agreement.pdf")
    save_figure(fig, out)


def plot_call_rate(by_method):
    """Methods ordered by how readily they call a pair DE, and the up/down make-up of their calls."""
    set_style()
    df = by_method[by_method.method.isin(PLOT_METHODS)].copy()
    df = df.assign(pct_de=df.pct_up + df.pct_down)
    # DE rate relative to the original labels within each dataset
    base = df[df.method == "original"].set_index("dataset").pct_de
    df["ratio"] = df.pct_de / df.dataset.map(base)
    order = df.groupby("method").ratio.mean().sort_values(ascending=False).index.tolist()
    y = {m: i for i, m in enumerate(order)}
    labels = [METHOD_DISPLAY[m].replace("\n", " ") for m in order]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(28, 10), sharey=True,
                                     gridspec_kw={"width_ratios": [1, 1.3]})
    # (A) DE call rate relative to the original labels
    ax_a.axvline(1, color="#666666", linestyle="--", linewidth=2)
    for m in order:
        g = df[df.method == m].set_index("dataset")
        mean = g.ratio.mean()
        ax_a.plot([1, mean], [y[m]] * 2, color=METHOD_COLORS[m], linewidth=5, zorder=1)
        ax_a.scatter(mean, y[m], s=500, color=METHOD_COLORS[m], edgecolor="black", linewidth=1.5, zorder=2)
        for ds in DATASETS:
            ax_a.scatter(g.ratio[ds], y[m], marker=DS_MARKERS[ds], s=90, facecolor="white",
                         edgecolor="black", zorder=3)
    ax_a.set_xscale("log", base=2)
    ax_a.set_xticks([0.75, 1, 1.5, 2], ["0.75×", "1×", "1.5×", "2×"])
    ax_a.set_yticks(range(len(order)), labels)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("DE pairs relative to original labels")
    ax_a.set_ylabel("DE method")
    ax_a.set_title("(A) How readily each method calls a pair DE")
    ax_a.grid(axis="x", alpha=0.3)

    # (B) up / down composition, % of all pairs (down to the left)
    up_color, down_color = CLASS_COLORS["Up"], CLASS_COLORS["Down"]
    for m in order:
        g = df[df.method == m].set_index("dataset")
        ax_b.barh(y[m], g.pct_up.mean(), color=up_color, edgecolor="black", height=0.6)
        ax_b.barh(y[m], -g.pct_down.mean(), color=down_color, edgecolor="black", height=0.6)
        for ds in DATASETS:
            ax_b.scatter([g.pct_up[ds], -g.pct_down[ds]], [y[m]] * 2, marker=DS_MARKERS[ds], s=90,
                         facecolor="white", edgecolor="black", zorder=3)
        if m in FILTERING_METHODS:
            ax_b.text(g.pct_up.max() + 0.2, y[m], f"untested: {g.pct_untested.min():.0f}–{g.pct_untested.max():.0f}%",
                      va="center", fontsize=18)
    ax_b.axvline(0, color="black", linewidth=1.5)
    lim = np.ceil(max(df.pct_up.max(), df.pct_down.max())) + 0.5
    ax_b.set_xlim(-lim, lim)
    ax_b.set_xticks(np.arange(-np.floor(lim), np.floor(lim) + 1, 2))
    ax_b.set_xticklabels([f"{abs(t):.0f}" for t in ax_b.get_xticks()])
    ax_b.set_xlabel("% of pairs called DE   (← down | up →)")
    ax_b.set_title("(B) Direction of DE calls (bar = mean over datasets)")
    ax_b.grid(axis="x", alpha=0.3)

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=up_color, edgecolor="black"),
               plt.Rectangle((0, 0), 1, 1, facecolor=down_color, edgecolor="black")] + \
              [plt.Line2D([], [], marker=DS_MARKERS[ds], linestyle="", markersize=11,
                          markerfacecolor="white", markeredgecolor="black") for ds in DATASETS]
    fig.legend(handles, ["Up", "Down"] + DATASETS, ncol=6, loc="upper center",
               bbox_to_anchor=(0.5, 0.0), frameon=False, title="Direction (bars) and dataset (points)",
               title_fontsize=18)
    fig.suptitle("DE call rates of each method relative to the original labels", fontsize=24, fontweight="bold")
    out = os.path.join(RESULTS_DIR, "step1_de_call_rate.pdf")
    save_figure(fig, out)


FATE_COLORS = CLASS_COLORS


def plot_direction_fate(pairwise, fate):
    """(A) direction agreement among pairs both label sets call DE; (B) fate of original down pairs."""
    set_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(32, 17), gridspec_kw={"width_ratios": [1, 1.15]})

    # (A) Opposite-direction calls per 100,000 pairs both label sets call DE, pooled over datasets
    k = len(PLOT_METHODS)
    tot = pairwise.groupby(["method_a", "method_b"])[[f"n_{i}{j}" for i in (1, 2) for j in (1, 2)]].sum()
    opposite = 1e5 * (tot.n_12 + tot.n_21) / tot.sum(axis=1)
    mat = np.full((k, k), np.nan)
    for i, j in itertools.combinations(range(k), 2):
        mat[i, j] = mat[j, i] = opposite[(PLOT_METHODS[i], PLOT_METHODS[j])]
    im = ax_a.imshow(mat, cmap=AGREEMENT_CMAP, vmin=0, vmax=np.nanmax(mat))
    for i in range(k):
        for j in range(k):
            ax_a.text(j, i, "–" if i == j else f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=18,
                      color="white" if i != j and mat[i, j] > 0.7 * np.nanmax(mat) else "black")
    ticks = [METHOD_DISPLAY[m] for m in PLOT_METHODS]
    ax_a.set_xticks(range(k), ticks, rotation=45, ha="right")
    ax_a.set_yticks(range(k), ticks)
    ax_a.set_title("(A) Opposite-direction calls among pairs both call DE")
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.03)
    cbar.set_label("Per 100,000 shared DE pairs (all datasets)", fontweight="bold", fontsize=20)
    cbar.ax.tick_params(labelsize=18)
    ax_a.text(0.5, -0.36,
              "Cell value = 100,000 × (pairs called up by one method and down by the other)\n"
              "÷ (pairs called DE by both methods), pooled over the 4 datasets.\n"
              "E.g. 6.9 = 145 opposite calls among 2.1M pairs both call DE (0.0069%).\n"
              "Same-direction agreement is therefore > 99.99% for every pair of methods.",
              transform=ax_a.transAxes, ha="center", va="top", fontsize=18)

    # (B) outcome of original down pairs, one bar per method x dataset
    down = fate[fate.original_class == "Down"].pivot_table(
        index=["method", "dataset"], columns="outcome", values="pct", fill_value=0)
    rows = [(m, ds) for m in PLOT_METHODS[1:] for ds in DATASETS]
    ypos, gap, y = {}, 1.0, 0.0
    for m in PLOT_METHODS[1:]:
        for ds in DATASETS:
            ypos[(m, ds)] = y
            y += 1
        y += gap
    shares = down.reindex(index=rows, columns=list(FATE_COLORS), fill_value=0)
    left = np.zeros(len(rows))
    for outcome, color in FATE_COLORS.items():
        ax_b.barh([ypos[r] for r in rows], shares[outcome].values, left=left, color=color, edgecolor="black",
                  height=0.85, hatch="//" if outcome == "Non-DE (untested)" else None, label=outcome)
        left += shares[outcome].values
    ax_b.set_yticks([ypos[r] for r in rows], [ds for _, ds in rows], fontsize=18)
    for m in PLOT_METHODS[1:]:
        center = np.mean([ypos[(m, ds)] for ds in DATASETS])
        # x in axes fraction, left of the dataset tick labels
        ax_b.text(-0.13, center, METHOD_DISPLAY[m].replace("\n", " "), ha="right", va="center",
                  fontsize=20, fontweight="bold", transform=ax_b.get_yaxis_transform())
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 100)
    ax_b.set_xlabel("Original down pairs (%)")
    ax_b.set_title("(B) What original down pairs become under each method")
    ax_b.legend(title="Label under the method", loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4,
                frameon=False, title_fontsize=18)
    ax_b.tick_params(axis="y", pad=4)
    fig.suptitle("Direction agreement and the fate of original down-regulated pairs",
                 fontsize=24, fontweight="bold")
    fig.subplots_adjust(wspace=0.75)
    out = os.path.join(RESULTS_DIR, "step1_direction_and_fate.pdf")
    save_figure(fig, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot_only", action="store_true", help="Redraw from the saved tables")
    args = parser.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    by_method_path = os.path.join(RESULTS_DIR, "step1_label_agreement_by_method.csv")
    pairwise_path = os.path.join(RESULTS_DIR, "step1_kappa_pairwise.csv")
    fate_path = os.path.join(RESULTS_DIR, "step1_original_class_fate.csv")
    if args.plot_only:
        by_method, pairwise, fate = (pd.read_csv(p) for p in (by_method_path, pairwise_path, fate_path))
    else:
        by_method, pairwise, fate = compute_tables()
        by_method.round(4).to_csv(by_method_path, index=False)
        pairwise.round(4).to_csv(pairwise_path, index=False)
        fate.round(4).to_csv(fate_path, index=False)
    print(by_method.round(2).to_string())
    plot(by_method, pairwise)
    plot_call_rate(by_method)
    plot_direction_fate(pairwise, fate)


if __name__ == "__main__":
    main()
