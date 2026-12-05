#!/usr/bin/env python3
"""Save truth on the exact gene IDs and perturbations of a prediction.

Within predictions retain their cell-line gene space; cross predictions retain
their common gene space. scVI truth stays counts; VAE truth is CP10k/log1p.
Keep all real cells for the predicted perturbations, including controls when
present in the prediction. Do not resample cells or apply a drop JSON here.
Model inputs and prediction matrices are not changed.
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp

TRUTH_SCALE = "log1p_cp10k"


def require_counts(adata):
    if "log1p" in adata.uns or adata.uns.get("truth_scale") == TRUTH_SCALE:
        raise ValueError("Source is marked as log1p; use raw counts to generate truth.")


def normalize_log1p(adata):
    """Normalize counts on the already selected genes; keep empty rows zero."""
    require_counts(adata)
    result = adata.copy()
    x = result.X.astype(np.float32, copy=True)
    values = x.data if sp.issparse(x) else x
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Truth counts must be finite and nonnegative.")
    totals = np.asarray(x.sum(axis=1)).ravel()
    factors = np.ones(totals.shape, dtype=np.float32)
    np.divide(np.float32(1e4), totals, out=factors, where=totals != 0)
    if sp.issparse(x):
        x = x.tocsr()
        x.data *= np.repeat(factors, np.diff(x.indptr))
        np.log1p(x.data, out=x.data)
    else:
        x *= factors[:, None]
        np.log1p(x, out=x)
    result.X = x
    result.uns["log1p"] = {"base": None}
    return result


def truth_path(prediction_path, model):
    path = Path(prediction_path)
    if model == "scvi":
        stem = path.stem.removesuffix("_sparsity")
        for method in ("sampling", "mean"):
            token = "_" + method + "_"
            if token in stem:
                prefix, suffix = stem.rsplit(token, 1)
                _, separator, scope = suffix.partition("_")
                return path.with_name(prefix + separator + scope + "_true.h5ad")
        return path.with_name(stem + "_true.h5ad")
    return path.with_name(path.stem + "_true.h5ad")


def prediction_selection(source, prediction, pert_col):
    """Validate coverage without loading expression matrices."""
    if not prediction.n_vars or not prediction.n_obs:
        raise ValueError("Prediction must contain cells and genes.")
    if pert_col not in source.obs or pert_col not in prediction.obs:
        raise ValueError(f"Both source and prediction need obs[{pert_col!r}].")
    if not source.var_names.is_unique or not prediction.var_names.is_unique:
        raise ValueError("Source and prediction gene IDs must be unique.")
    genes = source.var_names.get_indexer(prediction.var_names)
    if np.any(genes < 0):
        raise ValueError("Prediction gene IDs are absent from the truth source: "
                         + str(prediction.var_names[genes < 0].tolist()[:10]))
    expected = set(prediction.obs[pert_col].astype(str))
    mask = source.obs[pert_col].astype(str).isin(expected).to_numpy()
    if set(source.obs.loc[mask, pert_col].astype(str)) != expected:
        raise ValueError("Some predicted perturbations are absent from the truth source.")
    return genes, mask


def select_truth(source, prediction, pert_col="gene", already_log1p=False, output_scale="log1p"):
    """Match exact gene IDs/order, then select all real cells; never resample."""
    if output_scale not in {"counts", "log1p"}:
        raise ValueError(f"Unknown truth scale: {output_scale}")
    if output_scale == "counts" and already_log1p:
        raise ValueError("Counts truth must come from counts, not normalized input.")
    if not already_log1p:
        require_counts(source)
    elif set(source.var_names) != set(prediction.var_names):
        raise ValueError("Already normalized truth must use the prediction gene space; regenerate from counts.")
    genes, mask = prediction_selection(source, prediction, pert_col)
    view = source[mask, genes]
    result = view.to_memory() if source.isbacked else view.copy()
    result.var = prediction.var.copy()
    if output_scale == "log1p" and not already_log1p:
        result = normalize_log1p(result)
    if output_scale == "log1p":
        result.uns["log1p"] = {"base": None}
    else:
        values = result.X.data if sp.issparse(result.X) else result.X
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Truth counts must be finite and nonnegative.")
        result.uns.pop("log1p", None)
    result.uns["truth_scale"] = TRUTH_SCALE if output_scale == "log1p" else "counts"
    result.uns["truth_gene_space"] = "prediction_var_names"
    return result


def write_log1p_truth(source, prediction, output_path, *, pert_col="gene", already_log1p=False):
    result = select_truth(source, prediction, pert_col, already_log1p)
    result.write_h5ad(output_path)
    return result.shape


def write_counts_truth(source, prediction, output_path, *, pert_col="gene", already_log1p=False):
    result = select_truth(source, prediction, pert_col, already_log1p, output_scale="counts")
    result.write_h5ad(output_path)
    return result.shape
