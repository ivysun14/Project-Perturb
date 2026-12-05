"""
de_config.py
============

Shared paths, label-set definitions and plot style for the de_sensitivity step* scripts.
"""

import os
import sys
from pathlib import Path
import matplotlib
import matplotlib.colors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plotting_scripts.viz_config import COLORS, EDGE

DATA_DIR = "/projects/ychen756/project_perturb_data"
DE_DIR = os.path.join(DATA_DIR, "de_sensitivity")
SPLITTED_DIR = os.path.join(DE_DIR, "splitted")
RETRAIN_DIR = os.path.join(DE_DIR, "retrain")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

DATASETS = ["K562", "RPE1", "HepG2", "Jurkat"]

# Reference label sets; "original" is the manuscript's ranksums labels
METHODS = ["original", "wilcoxon_tiecorrected", "wilcoxon_stratified",
           "ttest_pooled", "ttest_welch", "edgeR", "DESeq2"]
# Keep all computed results, but omit stratified Wilcoxon from the current figures.
PLOT_METHODS = [method for method in METHODS if method != "wilcoxon_stratified"]
METHOD_DISPLAY = {
    "original":              "Original\n(Wilcoxon)",
    "wilcoxon_tiecorrected": "Wilcoxon\n(tie-corr.)",
    "wilcoxon_stratified":   "Wilcoxon\n(stratified)",
    "ttest_pooled":          "t-test\n(pooled)",
    "ttest_welch":           "t-test\n(Welch)",
    "edgeR":                 "edgeR",
    "DESeq2":                "DESeq2",
}
# Reuse manuscript hues; Wilcoxon variants share the established blue family.
METHOD_COLORS = {
    "original":              COLORS["1NN_GenePT"],
    "wilcoxon_tiecorrected": COLORS["10NN_GenePT"],
    "wilcoxon_stratified":   COLORS["majority_vote"],
    "ttest_pooled":          COLORS["logistic_reg"],
    "ttest_welch":           COLORS["Scouter"],
    "edgeR":                 COLORS["VAE_scGen"],
    "DESeq2":                COLORS["STATE"],
}
CLASS_COLORS = {"Down": COLORS["1NN_GenePT"], "Up": COLORS["VAE_scGen"],
                "Non-DE (tested)": COLORS["majority_vote"], "Non-DE (untested)": "#D9DEE7"}
AGREEMENT_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "manuscript_blue", ["#F3F7FC", COLORS["majority_vote"], COLORS["10NN_GenePT"], EDGE["1NN_GenePT"]])
SAKURA_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "sakura", ["#FFF8FA", "#FBDCE5", "#F4A7B9", "#E07A98", "#B5446E"])
SAKURA_DIVERGING = matplotlib.colors.LinearSegmentedColormap.from_list(
    "sakura_div", ["#6F9BC7", "#AFCDEB", "#FFF8FA", "#F4A7B9", "#B5446E"])
# Methods whose filtering leaves untested pairs (p_adj NA, label 0)
FILTERING_METHODS = {"edgeR", "DESeq2"}


def label_path(method, ds):
    """Per-(pert, gene) DE label CSV of a label set."""
    if method == "original":
        return os.path.join(DATA_DIR, "csv", "split1", f"DE_DOC_{ds}_splitted.csv")
    return os.path.join(DE_DIR, "labels", method, f"DE_{method}_{ds}.csv")


def splitted_path(method, ds):
    """Label set on the original (pert, gene) grid with split columns, read by the retraining."""
    return os.path.join(SPLITTED_DIR, method, f"DE_{method}_{ds}_splitted.csv")


def set_style():
    matplotlib.rcParams.update({
        "font.size": 18, "axes.titlesize": 20, "axes.labelsize": 20,
        "axes.labelweight": "bold", "axes.titleweight": "bold",
        "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18,
        "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight",
    })


def save_figure(fig, path):
    """Save with bold axis labels, tick labels and figure/axis legends."""
    # Render first so colorbar and log-axis tick labels exist
    fig.canvas.draw()
    for ax in fig.axes:
        ticks = ax.get_xticklabels(which="both") + ax.get_yticklabels(which="both")
        for lbl in ticks + [ax.xaxis.label, ax.yaxis.label]:
            lbl.set_fontweight("bold")
    legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    for legend in legends:
        for label in legend.get_texts() + [legend.get_title()]:
            label.set_fontweight("bold")
    fig.savefig(path)
    # PNG copy for Markdown reports
    png = os.path.splitext(path)[0] + ".png"
    fig.savefig(png, dpi=150)
    print(f"Saved {path} (+ {os.path.basename(png)})")
