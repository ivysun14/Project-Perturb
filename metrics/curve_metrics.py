"""
curve_metrics.py
================
Ranking-quality metrics for 3-class DE prediction (0 = non-DE, 1 = up, 2 = down): PR-AUC (average
precision), AUROC and PR / ROC curves. PR and ROC curves are binary, so the 3-class problem is split
into binary comparisons, each scored by a continuous score that should rank the positive class first:

    up    up vs rest           (all pairs)
    down  down vs rest         (all pairs)
    de    DE vs non-DE         (all pairs)
    dir   up vs down           (truly DE pairs only: is the direction right?)

Scores come from class probabilities (non-DL models) or from DE called on predicted expression
(DL models); build them with scores_from_proba / scores_from_de_stats, then call curve_metrics.

    s = scores_from_proba(p_up, p_down)                # or scores_from_de_stats(log2fc, p_value)
    m, curves = curve_metrics(y_true, s, comparisons=("up", "down"))

For classifiers with class probabilities, class_and_curve_metrics does both steps and adds the class
metrics; plot_curves draws the PR and ROC curve of each comparison.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve
from .class_metrics import compute_3class_metrics

GRID = np.linspace(0, 1, 201)
COMPARISONS = ("up", "down", "de", "dir")


def scores_from_proba(p_up, p_down):
    """Scores from predicted class probabilities P(up), P(down)."""
    p_up, p_down = np.asarray(p_up, float), np.asarray(p_down, float)
    return {"up": p_up, "down": p_down, "de": p_up + p_down, "dir": p_up - p_down}


def scores_from_de_stats(log2fc, p_value):
    """Scores from DE statistics of predicted expression: signed significance sign(log2FC) * -log10(p)."""
    signif = -np.log10(np.clip(np.asarray(p_value, float), 1e-300, 1.0))
    signed = np.sign(np.asarray(log2fc, float)) * signif
    return {"up": signed, "down": -signed, "de": signif, "dir": signed}


def pr_on_grid(y, s):
    """Interpolated precision (best precision at recall >= r) on the recall grid."""
    p, r, _ = precision_recall_curve(y, s)
    p_interp = np.maximum.accumulate(p)[::-1]   # recall now increasing
    idx = np.searchsorted(r[::-1], GRID, side="left").clip(max=len(r) - 1)
    return p_interp[idx]


def roc_on_grid(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    return np.interp(GRID, fpr, tpr)


def _binary(y_true, scores, comparison):
    if comparison == "up":
        return y_true == 1, scores["up"]
    if comparison == "down":
        return y_true == 2, scores["down"]
    if comparison == "de":
        return y_true != 0, scores["de"]
    keep = y_true != 0
    return y_true[keep] == 1, scores["dir"][keep]


def curve_metrics(y_true, scores, comparisons=COMPARISONS, curves=True):
    """PR-AUC, AUROC and positive-class prevalence (the PR-AUC chance level) per comparison, plus
    pr_auc_de_macro (mean of up and down PR-AUC) when both are computed; with curves=True also
    {(comparison, "PR" | "ROC"): y values on GRID}."""
    y_true = np.asarray(y_true)
    m, cv = {}, {}
    for c in comparisons:
        y, s = _binary(y_true, scores, c)
        m[f"pr_auc_{c}"] = average_precision_score(y, s)
        m[f"auroc_{c}"] = roc_auc_score(y, s)
        m[f"prevalence_{c}"] = y.mean()
        if curves:
            cv[(c, "PR")] = pr_on_grid(y, s)
            cv[(c, "ROC")] = roc_on_grid(y, s)
    if "up" in comparisons and "down" in comparisons:
        m["pr_auc_de_macro"] = (m["pr_auc_up"] + m["pr_auc_down"]) / 2
    return m, cv


def class_and_curve_metrics(y_true, y_pred, y_proba):
    """Class metrics plus PR-AUC / AUROC of every comparison, from (n, 3) class probabilities.
    Returns (metrics, curves); curves feed plot_curves."""
    y_true = np.asarray(y_true)
    m_curve, curves = curve_metrics(y_true, scores_from_proba(y_proba[:, 1], y_proba[:, 2]))
    return {**compute_3class_metrics(y_true, y_pred, y_proba), **m_curve}, curves


TITLES = {"up": "Up vs rest", "down": "Down vs rest", "de": "DE vs non-DE", "dir": "Up vs down (DE pairs)"}
STYLE = {"font.size": 18, "axes.titlesize": 20, "axes.labelsize": 20, "axes.labelweight": "bold",
         "axes.titleweight": "bold", "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18,
         "figure.titlesize": 22, "figure.titleweight": "bold", "pdf.fonttype": 42}


def plot_curves(metrics, curves, title, path, color="#2F6DB3"):
    """PR (top) and ROC (bottom) curve per comparison; dashed grey = chance (prevalence for PR,
    diagonal for ROC). Saves <path>.pdf (400 dpi) and <path>.png."""
    comps = [c for c in COMPARISONS if (c, "PR") in curves]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, len(comps), figsize=(7 * len(comps), 13), squeeze=False)
        for j, c in enumerate(comps):
            ax = axes[0, j]
            ax.plot(GRID, curves[(c, "PR")], color=color, lw=3, label=f"PR-AUC = {metrics[f'pr_auc_{c}']:.3f}")
            ax.axhline(metrics[f"prevalence_{c}"], color="grey", ls="--", lw=2,
                       label=f"Chance = {metrics[f'prevalence_{c}']:.3f}")
            ax.set(title=TITLES[c], xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
            ax = axes[1, j]
            ax.plot(GRID, curves[(c, "ROC")], color=color, lw=3, label=f"AUROC = {metrics[f'auroc_{c}']:.3f}")
            ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=2, label="Chance = 0.5")
            ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
            for ax in axes[:, j]:
                ax.legend(loc="lower right" if ax is axes[1, j] else "best", frameon=False)
        fig.suptitle(title)
        fig.tight_layout()
        fig.canvas.draw()
        for ax in fig.axes:
            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                lbl.set_fontweight("bold")
        stem = os.path.splitext(path)[0]
        fig.savefig(f"{stem}.pdf", dpi=400, bbox_inches="tight")
        fig.savefig(f"{stem}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print(f"Curves saved to {stem}.pdf/.png")
