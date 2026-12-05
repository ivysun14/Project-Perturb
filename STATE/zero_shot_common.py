"""
zero_shot_common.py
===================

Shared logic for the zero-shot STATE pipelines (zero_shot/ and perturbQA_zero_shot/).

The held-out cell line is kept out of training entirely, control cells included, matching
TranScouter, scVI and VAE_scGen (see revisions/target_control_cells_in_training.md):
  - curation writes two files: training lines (perturbed + control cells) and held-out line;
  - the training TOML references only the training-lines file;
  - a separate prediction TOML references both files with the held-out line as zeroshot "test",
    so its control cells are used only as the input STATE perturbs.
Batch handling mirrors scVI: batch encoder on, original numeric gem_group IDs.

Before training, check_coverage() confirms every held-out cell's gem_group occurs among training
cells, so its batch embedding is trained (each cell, perturbed or control, is predicted with the
embedding of its own gem_group). Before predicting, check_maps() confirms the
perturbation and batch maps rebuilt from the prediction TOML equal the ones saved at training
(state tx predict --toml rebuilds them; any difference would misalign the trained embeddings).
"""

import os
import json
import pickle
import subprocess
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
import anndata as ad
import toml
import torch

CONTROL = "non-targeting"
DATA_KWARGS = dict(pert_col="gene", batch_col="gem_group", cell_type_key="cell_line", control_pert=CONTROL)


def write_curated(train_ads, heldout_ad, var, train_path, heldout_path):
    """Write the training-lines and held-out files (CP10k + log1p, sparse float32)."""
    for ads, path in [(train_ads, train_path), (heldout_ad, heldout_path)]:
        adata = sc.concat(ads, axis=0, join="inner") if isinstance(ads, list) else ads.copy()
        adata.var = var.copy()
        adata.obs_names_make_unique()
        adata.obs.index.name = "cell_id"
        adata.obs["cell_barcode"] = adata.obs_names
        # cell_load builds its maps from obs category lists; drop categories without cells so
        # the maps reflect only cells actually present
        for col in ("gene", "cell_line"):
            adata.obs[col] = adata.obs[col].astype("category").cat.remove_unused_categories()
        sc.pp.normalize_total(adata, target_sum=1e4, key_added="size_factors")
        sc.pp.log1p(adata)
        adata.X = sp.csr_matrix(adata.X).astype(np.float32)
        adata.write_h5ad(path)
        print(f"  Saved {path}: {adata.shape}", flush=True)


def write_tomls(train_path, heldout_path, pred_ds, val_perts, train_toml, predict_toml):
    train_cfg = {
        "datasets": {"train_lines": train_path},
        "training": {"train_lines": "train"},
        "zeroshot": {},
        "fewshot": {f"train_lines.{td}": {"val": perts} for td, perts in val_perts.items()},
    }
    predict_cfg = {
        "datasets": {"train_lines": train_path, "heldout": heldout_path},
        "training": {"train_lines": "train"},
        "zeroshot": {f"heldout.{pred_ds}": "test"},
        "fewshot": {},
    }
    for cfg, path in [(train_cfg, train_toml), (predict_cfg, predict_toml)]:
        with open(path, "w") as f:
            toml.dump(cfg, f)
        print(f"  TOML -> {path}")


def check_coverage(train_path, heldout_path, val_perts, report_path):
    """Every held-out gem_group and every held-out perturbation must occur among cells used for
    training (validation cells excluded), so their embeddings are trained."""
    tr = ad.read_h5ad(train_path, backed="r").obs[["gene", "gem_group", "cell_line"]].copy()
    ho = ad.read_h5ad(heldout_path, backed="r").obs[["gene", "gem_group"]].copy()
    val = set((td, p) for td, perts in val_perts.items() for p in perts)
    is_val = np.array([(cl, g) in val for cl, g in zip(tr.cell_line.astype(str), tr.gene.astype(str))])
    trained = tr[~is_val]

    trained_batches = set(trained.gem_group)
    ho_ctrl = ho[ho.gene.astype(str) == CONTROL]
    missing_batches = sorted(set(ho.gem_group) - trained_batches)
    trained_perts = set(trained.gene.astype(str))
    ho_perts = set(ho.gene.astype(str)) - {CONTROL}
    absent_perts = sorted(ho_perts - set(tr.gene.astype(str)))
    val_only_perts = sorted((ho_perts & set(tr.gene.astype(str))) - trained_perts)
    report = {
        "heldout_control_cells": int(len(ho_ctrl)),
        "heldout_gem_groups": sorted(int(b) for b in set(ho.gem_group)),
        "heldout_control_gem_groups": sorted(int(b) for b in set(ho_ctrl.gem_group)),
        "trained_gem_groups": sorted(int(b) for b in trained_batches),
        "heldout_gem_groups_without_training_cells": [int(b) for b in missing_batches],
        "heldout_perturbations": len(ho_perts),
        "heldout_perturbations_absent_from_training_lines": absent_perts,
        "heldout_perturbations_only_in_validation": val_only_perts,
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=1)
    print(f"  Held-out cells in {len(set(ho.gem_group))} gem groups ({len(ho_ctrl)} control cells in "
          f"{len(set(ho_ctrl.gem_group))}); gem groups without training cells: {missing_batches or 'none'}")
    print(f"  Held-out perturbations: {len(ho_perts)}; absent from training lines: {len(absent_perts)}; "
          f"only in training validation: {len(val_only_perts)} -> {report_path}", flush=True)
    assert not missing_batches, f"Held-out gem groups with no training cells: {missing_batches}"
    assert not absent_perts, f"Held-out perturbations absent from the training lines: {absent_perts[:10]}"
    assert not val_only_perts, f"Held-out perturbations seen only in training validation: {val_only_perts[:10]}"
    return report


def check_maps(run_dir, predict_toml):
    """Maps rebuilt from the prediction TOML must equal the ones saved at training."""
    from cell_load.data_modules import PerturbationDataModule
    dm = PerturbationDataModule(toml_config_path=predict_toml, embed_key=None, output_space="all", **DATA_KWARGS)
    # our own training output; STATE loads it the same way (numpy keys need weights_only=False)
    saved_pert = torch.load(os.path.join(run_dir, "pert_onehot_map.pt"), weights_only=False)
    with open(os.path.join(run_dir, "batch_onehot_map.pkl"), "rb") as f:
        saved_batch = pickle.load(f)
    for name, saved, rebuilt in [("perturbation", saved_pert, dm.pert_onehot_map),
                                 ("batch", saved_batch, dm.batch_onehot_map)]:
        same = saved.keys() == rebuilt.keys() and all(torch.equal(saved[k], rebuilt[k]) for k in saved)
        print(f"  {name} map: {len(saved)} entries at training, {len(rebuilt)} at prediction, identical: {same}",
              flush=True)
        assert same, f"{name} map differs between training and prediction"


def train_and_predict(train_toml, predict_toml, output_dir, name, test_run):
    env = os.environ.copy()
    env["WANDB_MODE"] = "disabled"
    # Lightning resumes from last.ckpt with torch.load defaults; PyTorch >= 2.6 then rejects the numpy
    # objects in STATE's own checkpoints. Applies only where the call site leaves weights_only unset.
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    # Lightning's CSV logger deletes an existing metrics.csv when a run resumes, so keep earlier
    # losses as numbered parts (concatenate metrics_part*.csv + metrics.csv for the full curve)
    log_dir = os.path.join(output_dir, name, "version_0")
    if os.path.exists(os.path.join(log_dir, "metrics.csv")):
        n_parts = len([f for f in os.listdir(log_dir) if f.startswith("metrics_part")])
        os.rename(os.path.join(log_dir, "metrics.csv"), os.path.join(log_dir, f"metrics_part{n_parts + 1}.csv"))
    subprocess.run([
        "state", "tx", "train",
        # supplies wandb/default, which the installed arc_state does not ship
        f"hydra.searchpath=[file://{os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs')}]",
        f"data.kwargs.toml_config_path={train_toml}",
        "data.kwargs.embed_key=null",
        "data.kwargs.num_workers=8",
        "data.kwargs.output_space=all",
        "data.kwargs.batch_col=gem_group",
        "data.kwargs.pert_col=gene",
        "data.kwargs.cell_type_key=cell_line",
        f"data.kwargs.control_pert={CONTROL}",
        f"training.max_steps={10 if test_run else 50000}",
        f"training.ckpt_every_n_steps={5 if test_run else 2000}",
        "training.batch_size=32",
        "training.lr=1e-3",
        "model.kwargs.cell_set_len=64",
        "model.kwargs.hidden_dim=672",
        "model.kwargs.batch_encoder=True",
        "model=state",
        f"output_dir={output_dir}",
        f"name={name}",
    ], check=True, env=env)

    run_dir = os.path.join(output_dir, name)
    ckpt = "final.ckpt" if test_run else "best.ckpt"
    check_maps(run_dir, predict_toml)
    subprocess.run([
        "state", "tx", "predict",
        "--output-dir", run_dir,
        "--toml", predict_toml,
        # best.ckpt is written only at validation (every 2000 steps), never within a 10-step test run
        "--checkpoint", ckpt,
        "--profile", "anndata",
        "--predict-only",
    ], check=True, env=env)
    print(f"\nPredictions saved -> {run_dir}/eval_{ckpt}/")


def subsample_for_test_run(train_path, heldout_path, out_prefix, n_perts=10):
    """Small subset for a pipeline test: n_perts held-out perturbations that also occur in the
    training lines, those plus n_perts others per training line, and all control cells.
    Validation perturbations are taken from the 'others' so no held-out perturbation is val-only."""
    tr, ho = ad.read_h5ad(train_path), ad.read_h5ad(heldout_path)
    tr_gene, ho_gene = tr.obs.gene.astype(str), ho.obs.gene.astype(str)
    shared = [p for p in pd.unique(ho_gene) if p != CONTROL and p in set(tr_gene)][:n_perts]
    keep_tr, val_perts = (tr_gene == CONTROL).to_numpy(), {}
    for cl in tr.obs.cell_line.astype(str).unique():
        in_cl = (tr.obs.cell_line.astype(str) == cl).to_numpy()
        others = [p for p in pd.unique(tr_gene[in_cl]) if p != CONTROL and p not in shared][:n_perts]
        keep_tr |= in_cl & tr_gene.isin(shared + others).to_numpy()
        val_perts[cl] = others[:2]
    keep_ho = ho_gene.isin(shared + [CONTROL]).to_numpy()
    paths = []
    for adata, keep, suffix in [(tr, keep_tr, "train_lines"), (ho, keep_ho, "heldout")]:
        sub = adata[keep].copy()
        for col in ("gene", "cell_line"):
            sub.obs[col] = sub.obs[col].astype("category").cat.remove_unused_categories()
        out = f"{out_prefix}_{suffix}_testrun.h5ad"
        sub.write_h5ad(out)
        print(f"  Test run subset -> {out}: {sub.shape}")
        paths.append(out)
    return paths[0], paths[1], val_perts
