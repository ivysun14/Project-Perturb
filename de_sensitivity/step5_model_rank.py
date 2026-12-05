"""Compare original and edgeR model rankings from saved prediction CSVs.

Each compute task validates prediction coverage and truth labels, then recomputes
class and curve metrics on calibration + test. Cross evaluation filters both truth
and predictions to common genes and excludes split1 dropped perturbations. Native
model metric files are neither read nor modified.

Intermediate metrics_{task}_{dataset}.csv and curves_{task}_{dataset}.csv, consolidated
tables, and PDF/PNG figures all go to de_sensitivity/results/edgeR/.

Usage:
    python de_sensitivity/step5_model_rank.py --task cross --dataset K562
    python de_sensitivity/step5_model_rank.py --check-inputs --task cross --dataset K562
    python de_sensitivity/step5_model_rank.py --plot
"""

import os
import sys
import json
import glob
import argparse
import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import kendalltau

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from metrics.curve_metrics import GRID, class_and_curve_metrics

from de_config import DATA_DIR, RETRAIN_DIR, RESULTS_DIR as RESULTS_ROOT, DATASETS, splitted_path, set_style, save_figure
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plotting_scripts"))
from viz_config import DISPLAY_NAME, COLORS, EDGE

PRED_DIR = os.path.join(DATA_DIR, "split1_predictions")
RESULTS_DIR = os.path.join(RESULTS_ROOT, "edgeR")
# Manuscript plotting order (viz_config MODEL_GROUPS)
NON_DL = ["1NN_GenePT", "10NN_GenePT", "majority_vote", "logistic_reg"]
RETRAIN_MODEL = {"majority_vote": "MV", "1NN_GenePT": "KNN1", "10NN_GenePT": "KNN10", "logistic_reg": "LogReg"}
METHOD = "edgeR"
REFERENCES = ["original", METHOD]
REF_DISPLAY = {"original": "Original (Wilcoxon) labels", "edgeR": "edgeR labels"}


# ---------------------------------------------------------------- loading

def nondl_pred_file(model, task, ds, method):
    """Predictions (calibration + test perturbations) of a non-DL baseline."""
    if method == "original":
        sub = {"majority_vote": "MV", "1NN_GenePT": "1NN", "10NN_GenePT": "10NN", "logistic_reg": "LogReg"}[model]
        pattern = os.path.join(PRED_DIR, f"{task}_full", sub, f"{ds}_*predictions_combined.csv")
    else:
        pattern = os.path.join(RETRAIN_DIR, method, f"{RETRAIN_MODEL[model]}_{task}", "results",
                               f"{ds}_*predictions_combined.csv")
    files = [f for f in glob.glob(pattern) if model not in ("1NN_GenePT", "10NN_GenePT")
             or f"_k{model.split('NN')[0]}_" in os.path.basename(f)]
    assert len(files) == 1, (pattern, files)
    return files[0]


def load_reference(method, ds):
    """Reference labels of the evaluation perturbations (calibration + test)."""
    path = os.path.join(DATA_DIR, "csv", "split1", f"DE_DOC_{ds}_splitted.csv") \
        if method == "original" else splitted_path(method, ds)
    return pl.scan_csv(path).filter(pl.col("split_calib").is_in(["calibration", "test"])) \
        .select("pert", "gene", pl.col("label").alias("label_real")).collect()


def evaluation_reference(method, task, ds):
    ref = load_reference(method, ds)
    if task == "cross":
        universe = set(pd.read_csv(os.path.join(DATA_DIR, "common_gene_universe.csv"))["gene_name"])
        with open(os.path.join(DATA_DIR, "split1_metrics", "dropped_test_perts.json")) as handle:
            dropped = set(json.load(handle)[ds.lower()])
        ref = ref.filter(pl.col("gene").is_in(universe) & ~pl.col("pert").is_in(dropped))
    return ref


def checked_predictions(ref, path, scores=True):
    """Subset to the reference cohort, then require exact, unique, label-matched coverage."""
    if ref.select(pl.struct("pert", "gene").n_unique()).item() != ref.height:
        raise ValueError("Duplicate perturbation-gene pairs in reference labels")
    columns = ["pert", "gene", pl.col("label").alias("label_saved")]
    if scores:
        columns += ["prediction", "prob_class_0", "prob_class_1", "prob_class_2"]
    pred = pl.scan_csv(path).select(*columns).collect()
    raw_count = pred.height
    pred = pred.join(ref.select("pert", "gene"), on=["pert", "gene"], how="semi")
    if pred.select(pl.struct("pert", "gene").n_unique()).item() != pred.height:
        raise ValueError(f"Duplicate evaluation pairs in {path}")
    if pred.height != ref.height:
        raise ValueError(f"Prediction coverage mismatch in {path}: {pred.height} pairs, expected {ref.height}")
    merged = ref.join(pred, on=["pert", "gene"], how="inner", validate="1:1")
    if merged["label_saved"].null_count() or not (merged["label_real"] == merged["label_saved"]).all():
        raise ValueError(f"Prediction truth labels disagree with reference in {path}")
    if scores:
        probabilities = merged.select("prob_class_0", "prob_class_1", "prob_class_2").to_numpy()
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6)):
            raise ValueError(f"Invalid class probabilities in {path}")
        if merged["prediction"].null_count() or not merged["prediction"].is_in([0, 1, 2]).all():
            raise ValueError(f"Invalid predicted classes in {path}")
    print(f"Checked {path}: {raw_count} -> {merged.height} pairs, "
          f"{ref['gene'].n_unique()} genes, {ref['pert'].n_unique()} perturbations", flush=True)
    return merged


def check_inputs(task, ds):
    # Run every cohort check before computing metrics or writing output files.
    for method in REFERENCES:
        ref = evaluation_reference(method, task, ds)
        for model in NON_DL:
            checked_predictions(ref, nondl_pred_file(model, task, ds, method), scores=False)


def compute_chunk(task, ds):
    check_inputs(task, ds)
    rows, curve_rows = [], []
    for method in REFERENCES:
        ref = evaluation_reference(method, task, ds)
        for model in NON_DL:
            path = nondl_pred_file(model, task, ds, method)
            merged = checked_predictions(ref, path)
            metrics, curves = class_and_curve_metrics(
                merged["label_real"].to_numpy(), merged["prediction"].to_numpy(),
                merged.select("prob_class_0", "prob_class_1", "prob_class_2").to_numpy())
            key = {"task": task, "dataset": ds, "reference": method, "model": model}
            rows.append({**key, "n_pairs": ref.height, "prediction_source": path, **metrics})
            for (comparison, kind), y in curves.items():
                curve_rows.append(pd.DataFrame({**key, "cls": comparison, "curve": kind, "x": GRID, "y": y}))
            del merged
    metrics, curves = pd.DataFrame(rows), pd.concat(curve_rows, ignore_index=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics.to_csv(os.path.join(RESULTS_DIR, f"metrics_{task}_{ds}.csv"), index=False)
    curves.to_csv(os.path.join(RESULTS_DIR, f"curves_{task}_{ds}.csv"), index=False)
    return metrics, curves


# ---------------------------------------------------------------- tables

RANK_METRICS = {
    "balanced_accuracy": "Balanced accuracy", "f1_macro": "Macro-F1",
    "precision_class_1": "Precision (up)", "recall_class_1": "Recall (up)",
    "precision_class_2": "Precision (down)", "recall_class_2": "Recall (down)",
    "pr_auc_up": "PR-AUC (up)", "pr_auc_down": "PR-AUC (down)",
    "auroc_up": "AUROC (up)", "auroc_down": "AUROC (down)", "pr_auc_de_macro": "PR-AUC (mean of up, down)",
}
BAR_METRICS = {
    "balanced_accuracy": "Balanced accuracy", "f1_macro": "Macro-F1",
    "precision_class_1": "Precision (up)", "recall_class_1": "Recall (up)",
    "precision_class_2": "Precision (down)", "recall_class_2": "Recall (down)",
    "pr_auc_de_macro": "PR-AUC (mean of up, down)",
}
TASKS = {"within": "Within cell line", "cross": "Cross cell line"}


def kendall_table(metrics):
    """Kendall tau between the original and selected reference's model orderings."""
    rows = []
    for (task, ds), g in metrics.groupby(["task", "dataset"]):
        for metric in RANK_METRICS:
            base = g[g.reference == "original"].set_index("model")[metric].reindex(NON_DL)
            other = g[g.reference == METHOD].set_index("model")[metric].reindex(NON_DL)
            rows.append({"task": task, "dataset": ds, "metric": metric,
                         "kendall_tau": kendalltau(base.values, other.values).statistic})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def ref_legend():
    return [Patch(facecolor="#BBBBBB", edgecolor="#555555", label=REF_DISPLAY["original"]),
            Patch(facecolor="#BBBBBB", edgecolor="#555555", alpha=0.45, hatch="//", label=REF_DISPLAY[METHOD])]


def model_legend():
    return [Patch(facecolor=COLORS[m], edgecolor=EDGE[m], label=DISPLAY_NAME[m]) for m in NON_DL]


def plot_rank_bars(metrics, tau, task, refs, out):
    """Metric value per model under each reference, models ordered by the selected method's score;
    rank (1 = best among the four) above each bar."""
    fig, axes = plt.subplots(len(BAR_METRICS), len(DATASETS), figsize=(30, 6.5 * len(BAR_METRICS)))
    x = np.arange(len(NON_DL))
    w = 0.76 / len(refs)
    for ri, (metric, metric_name) in enumerate(BAR_METRICS.items()):
        ymax = metrics.loc[(metrics.task == task) & metrics.reference.isin(refs), metric].max() * 1.2
        for ci, ds in enumerate(DATASETS):
            ax = axes[ri, ci]
            g = metrics[(metrics.task == task) & (metrics.dataset == ds)]
            order = g[g.reference == METHOD].set_index("model")[metric].reindex(NON_DL) \
                .sort_values(ascending=False, kind="stable").index
            for k, ref in enumerate(refs):
                vals = g[g.reference == ref].set_index("model")[metric].reindex(NON_DL)
                ranks = vals.rank(ascending=False, method="min").astype(int)
                hatched = len(refs) > 1 and ref == METHOD
                for i, m in enumerate(order):
                    xb = x[i] + (k - (len(refs) - 1) / 2) * w
                    ax.bar(xb, vals[m], w, color=COLORS[m], edgecolor=EDGE[m], linewidth=2,
                           alpha=0.45 if hatched else 1.0, hatch="//" if hatched else None)
                    ax.text(xb, vals[m], f"{ranks[m]}", ha="center", va="bottom", fontsize=18, fontweight="bold")
            if len(refs) > 1:
                t = tau[(tau.task == task) & (tau.dataset == ds) & (tau.metric == metric)].kendall_tau.iloc[0]
                ax.text(0.03, 0.95, f"Kendall τ = {t:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=18)
            ax.set_ylim(0, ymax)
            ax.set_xticks(x, [DISPLAY_NAME[m] for m in order], rotation=30, ha="right")
            ax.set_title(f"{ds}: {metric_name}", fontweight="bold")
            if ci == 0:
                ax.set_ylabel(metric_name)
            ax.grid(axis="y", alpha=0.3)
    what = f"original vs {METHOD} labels" if len(refs) > 1 else f"trained and evaluated on {METHOD} labels"
    fig.suptitle(f"{TASKS[task]}: non-DL model performance and rank (number on bar), {what}",
                 fontsize=24, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    handles = model_legend() + (ref_legend() if len(refs) > 1 else [])
    fig.legend(handles=handles, ncol=len(handles), loc="lower center", frameon=False, fontsize=18)
    save_figure(fig, os.path.join(RESULTS_DIR, out))
    plt.close(fig)


def plot_curves(metrics, curves, task, refs, out):
    """PR and ROC curves per dataset; dashed lines use the selected DE method."""
    panels = [("up", "PR"), ("down", "PR"), ("up", "ROC"), ("down", "ROC")]
    fig, axes = plt.subplots(len(panels), len(DATASETS), figsize=(30, 30))
    for ri, (cls, kind) in enumerate(panels):
        for ci, ds in enumerate(DATASETS):
            ax = axes[ri, ci]
            c = curves[(curves.task == task) & (curves.dataset == ds) & (curves.cls == cls) & (curves.curve == kind)]
            for ref, ls in zip(refs, ["-", "--"] if len(refs) > 1 else ["-"]):
                for m in NON_DL:
                    d = c[(c.reference == ref) & (c.model == m)]
                    ax.plot(d.x, d.y, color=COLORS[m], linestyle=ls, linewidth=3)
                if kind == "PR":
                    # PR chance level: share of positives
                    prev = metrics[(metrics.task == task) & (metrics.dataset == ds)
                                   & (metrics.reference == ref)][f"prevalence_{cls}"].iloc[0]
                    ax.axhline(prev, color="#777777", linestyle=ls, linewidth=1.5)
            if kind == "ROC":
                ax.plot([0, 1], [0, 1], color="#777777", linestyle=":", linewidth=1.5)
            ax.set_xlabel("Recall" if kind == "PR" else "False positive rate")
            ax.set_ylabel("Precision" if kind == "PR" else "True positive rate")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title(f"{ds}: {kind} curve, {cls} vs rest", fontweight="bold")
            ax.grid(alpha=0.3)
    what = f"original vs {METHOD} labels" if len(refs) > 1 else f"trained and evaluated on {METHOD} labels"
    fig.suptitle(f"{TASKS[task]}: PR and ROC curves of non-DL models, {what}", fontsize=24, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    style = ([Line2D([], [], color="#555555", linestyle="-", linewidth=3, label=REF_DISPLAY["original"]),
              Line2D([], [], color="#555555", linestyle="--", linewidth=3, label=REF_DISPLAY[METHOD])]
             if len(refs) > 1 else [])
    style.append(Line2D([], [], color="#777777", linewidth=1.5, label="Chance (PR: share of positives; ROC: diagonal)"))
    lines = [Line2D([], [], color=COLORS[m], linewidth=3, label=DISPLAY_NAME[m]) for m in NON_DL]
    fig.legend(handles=lines + style, ncol=4, loc="lower center", frameon=False, fontsize=18)
    save_figure(fig, os.path.join(RESULTS_DIR, out))
    plt.close(fig)


def plot_all():
    metric_chunks, curve_chunks = [], []
    for task in TASKS:
        for ds in DATASETS:
            metrics = pd.read_csv(os.path.join(RESULTS_DIR, f"metrics_{task}_{ds}.csv"))
            curves = pd.read_csv(os.path.join(RESULTS_DIR, f"curves_{task}_{ds}.csv"))
            expected = {(reference, model) for reference in REFERENCES for model in NON_DL}
            if (len(metrics) != len(expected) or set(zip(metrics.reference, metrics.model)) != expected
                    or set(metrics.task) != {task} or set(metrics.dataset) != {ds}):
                raise ValueError(f"Incomplete or mismatched metric chunk: {task} {ds}")
            expected_curves = {(reference, model, comparison, kind)
                               for reference, model in expected
                               for comparison in ("up", "down", "de", "dir") for kind in ("PR", "ROC")}
            if (set(zip(curves.reference, curves.model, curves.cls, curves.curve)) != expected_curves
                    or set(curves.task) != {task} or set(curves.dataset) != {ds}):
                raise ValueError(f"Incomplete or mismatched curve chunk: {task} {ds}")
            for _, group in curves.groupby(["reference", "model", "cls", "curve"]):
                if len(group) != len(GRID) or not np.allclose(group.x.to_numpy(), GRID, rtol=0, atol=1e-12):
                    raise ValueError(f"Invalid curve grid: {task} {ds}")
            metric_chunks.append(metrics)
            curve_chunks.append(curves)
    metrics = pd.concat(metric_chunks, ignore_index=True)
    curves = pd.concat(curve_chunks, ignore_index=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics.to_csv(os.path.join(RESULTS_DIR, "step5_model_metrics.csv"), index=False)
    metrics[metrics.reference == METHOD].to_csv(
        os.path.join(RESULTS_DIR, f"step5_model_metrics_{METHOD}.csv"), index=False)
    tau = kendall_table(metrics)
    tau.round(4).to_csv(os.path.join(RESULTS_DIR, "step5_rank_kendall.csv"), index=False)
    set_style()
    for task in metrics.task.unique():
        plot_rank_bars(metrics, tau, task, REFERENCES, f"step5_rank_bars_{task}.pdf")
        if not curves.empty:
            plot_curves(metrics, curves, task, REFERENCES, f"step5_curves_{task}.pdf")
        plot_rank_bars(metrics, tau, task, [METHOD], f"step5_rank_bars_{METHOD}_{task}.pdf")
        if not curves.empty:
            plot_curves(metrics, curves, task, [METHOD], f"step5_curves_{METHOD}_{task}.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["edgeR"], default="edgeR")
    parser.add_argument("--task", choices=list(TASKS))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--check-inputs", action="store_true", help="Validate prediction cohorts without computing metrics or writing files")
    parser.add_argument("--plot", action="store_true", help="Read all eight chunks and produce consolidated tables and figures")
    args = parser.parse_args()
    if args.plot:
        if args.task or args.dataset or args.check_inputs:
            parser.error("--plot cannot be combined with --task, --dataset or --check-inputs")
        plot_all()
    else:
        if not args.task or not args.dataset:
            parser.error("Compute and check modes require --task and --dataset")
        if args.check_inputs:
            check_inputs(args.task, args.dataset)
        else:
            compute_chunk(args.task, args.dataset)


if __name__ == "__main__":
    main()
