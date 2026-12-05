"""Evaluate split2 target perturbations with a saved split1 cross-cell scVI model."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def prepare(args):
    import anndata as ad
    import pandas as pd
    import yaml
    from scVI_src.train.get_predictions import (
        _parse_simple_cell_load_toml, _write_simple_cell_load_toml,
        resolve_checkpoint_path,
    )

    old, run, data, cell = args.old_run, args.output_dir, args.data_root, args.cell_line
    if run == old or old in run.parents:
        raise ValueError("Use an output directory outside the saved split1 run.")
    if run.exists():
        raise FileExistsError(f"Use a new output directory: {run}")
    cfg = yaml.safe_load((old / "config.yaml").read_text())
    model = cfg["model"]["kwargs"]
    if model.get("mode") != "cross" or model.get("cell_line") != cell:
        raise ValueError("The saved run must be cross mode for the requested cell line.")
    if model.get("input_is_log1p", False) or cfg["data"]["kwargs"].get("use_split_gene_space", False):
        raise ValueError("Use a full-data split1 counts checkpoint, not a QA checkpoint.")
    checkpoint = Path(resolve_checkpoint_path(str(old / "checkpoints"), args.checkpoint)).resolve()
    # Runtime files are part of the saved run; allow the complete run to be relocated.
    toml = old / "cell_load_cross_split.toml"
    if not toml.is_file():
        toml = Path(cfg["data"]["kwargs"]["toml_config_path"])
    spec = _parse_simple_cell_load_toml(str(toml))
    for name, path in spec["datasets"].items():
        local = old / ".cross_cell_load_runtime" / Path(path).name
        spec["datasets"][name] = str(local if local.is_file() else Path(path).resolve())
    active = set(spec["training"]) | {key.split(".")[0] for key in spec["zeroshot"]}
    vocab = {key: set() for key in ("gene", "gem_group", "cell_type")}
    var = None
    for name, path in spec["datasets"].items():
        if name not in active:
            continue
        a = ad.read_h5ad(path, backed="r")
        try:
            for key in vocab:
                series = a.obs[key]
                values = series.cat.categories if isinstance(series.dtype, pd.CategoricalDtype) else series.unique()
                vocab[key].update(map(str, values))
            if name == cell + "_test":
                var = a.var.copy()
            if "log1p" in a.uns:
                raise ValueError(f"Expected raw-count runtime data: {path}")
        finally:
            a.file.close()
    if var is None or not var.index.is_unique:
        raise ValueError("Saved target runtime must have unique gene IDs.")
    for key, count in zip(vocab, ("n_perts", "n_batches", "n_cell_types")):
        if len(vocab[key]) != model[count]:
            raise ValueError(f"Saved runtime {key} vocabulary does not match {count}.")

    split = pd.read_csv(args.split2_csv)
    allowed = set(split.loc[split.split_calib.isin(["test", "calibration"]), "pert"].astype(str))
    raw = ad.read_h5ad(data / "h5ad_objects" / f"{cell}_raw.h5ad", backed="r")
    try:
        target = raw[raw.obs.gene.astype(str).isin(allowed | {"non-targeting"}).to_numpy(), var.index].to_memory()
    finally:
        raw.file.close()
    target.var = var
    if set(target.obs.gene.astype(str)) != allowed | {"non-targeting"}:
        raise ValueError("Raw target data does not cover all split2 evaluation perturbations and controls.")
    for key in vocab:
        values = [cell] * target.n_obs if key == "cell_type" else target.obs[key].astype(str)
        if not set(values) <= vocab[key]:
            raise ValueError(f"Split2 contains {key} values absent from the split1 checkpoint vocabulary.")
        target.obs[key] = pd.Categorical(values, categories=sorted(vocab[key]))
    target.uns.pop("log1p", None)
    paths = args.pert_embedding_path or model.get("pert_embedding_paths") or []
    if isinstance(paths, str):
        paths = [paths]
    resolved_embeddings = []
    for path in paths:
        path = Path(path).expanduser()
        if not path.is_file() and not args.pert_embedding_path:
            path = data / "embedding" / path.name
        if not path.is_file():
            raise FileNotFoundError(path)
        resolved_embeddings.append(str(path.resolve()))
    if resolved_embeddings:
        model["pert_embedding_paths"] = resolved_embeddings

    runtime = run / ".cross_cell_load_runtime"
    runtime.mkdir(parents=True)
    target_path = runtime / f"{cell}_test.h5ad"
    target.write_h5ad(target_path)
    spec["datasets"][cell + "_test"] = str(target_path)
    toml = run / "cell_load_cross_split.toml"
    _write_simple_cell_load_toml(str(toml), spec)
    cfg["data"]["kwargs"].update(
        toml_config_path=str(toml), dataset_dir=str(runtime), dataset_name=cell + "_test",
        is_log1p=False, use_split_gene_space=False, split_csv_path=str(args.split2_csv),
        split_column="split_calib", test_split_groups="test,calibration",
        calib_split_groups=None, dropped_test_perts_json=None,
    )
    cfg["model"]["checkpoint"] = str(checkpoint)
    model.update(dataset_dir=str(runtime), dataset_name=cell + "_test",
                 model_path=str(old / "checkpoints"), prediction_output_dir=str(run / "predictions"))
    cfg["output_dir"] = str(run.parent)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("FROZEN_CHECKPOINT", checkpoint, flush=True)
    print("TARGET", cell, "full_eval_perts", len(allowed), "cells", target.n_obs, flush=True)
    return checkpoint, allowed


def predict(args, checkpoint):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    for sampling in ("true", "false"):
        subprocess.run([
            sys.executable, "-B", "-u", str(REPO_ROOT / "scVI_src/train/get_predictions.py"),
            "--output_dir", str(args.output_dir), "--checkpoint", str(checkpoint),
            "--prediction_sample_multiplier", "1", "--split_csv_path", str(args.split2_csv),
            "--split_column", "split_calib", "--test_split_groups", "test,calibration",
            "--use_split_gene_space", "false", "--prediction_use_sampling", sampling,
        ], cwd=REPO_ROOT, env=env, check=True)


def save_truth(args, allowed):
    import anndata as ad
    from scVI_src.truth import select_truth, truth_path

    raw = ad.read_h5ad(args.data_root / "h5ad_objects" / f"{args.cell_line}_raw.h5ad", backed="r")
    genes = None
    try:
        for method in ("sampling", "mean"):
            path = args.output_dir / "predictions" / f"{args.cell_line}_cross_{method}_1.h5ad"
            pred = ad.read_h5ad(path, backed="r")
            try:
                if set(pred.obs.gene.astype(str)) != allowed | {"non-targeting"}:
                    raise ValueError("Prediction does not cover the full split2 evaluation set.")
                if not pred.obs.gem_group.notna().all() or not pred.var_names.is_unique:
                    raise ValueError("Prediction must preserve batch IDs and unique genes.")
                if genes is None:
                    real = select_truth(raw, pred, output_scale="counts")
                    real.write_h5ad(truth_path(path, "scvi"))
                    shape, genes = real.shape, pred.var_names.copy()
                    del real
                elif not pred.var_names.equals(genes):
                    raise ValueError("Mean and sampling predictions have different gene order.")
                print("VERIFIED", path.name, "full_eval_perts", len(allowed), "true", shape, "counts", flush=True)
            finally:
                pred.file.close()
    finally:
        raw.file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell_line", choices=("RPE1", "K562", "Jurkat", "HepG2"), required=True)
    parser.add_argument("--old_run", type=Path, required=True, help="Saved split1 cross run, including config and runtime files.")
    parser.add_argument("--output_dir", type=Path, required=True, help="New output run directory.")
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--split2_csv", type=Path, help="Defaults to <data_root>/csv/split2/DE_DOC_<CELL_LINE>_splitted.csv.")
    parser.add_argument("--checkpoint", default="best", help="Lowest-validation-loss checkpoint by default, or an explicit path/name.")
    parser.add_argument("--pert-embedding-path", action="append", help="Override relocated embedding files; repeat for supplemental embeddings.")
    args = parser.parse_args()
    for key in ("old_run", "output_dir", "data_root"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    args.split2_csv = (args.split2_csv or args.data_root / "csv/split2" / f"DE_DOC_{args.cell_line}_splitted.csv").expanduser().resolve()
    checkpoint, allowed = prepare(args)
    predict(args, checkpoint)
    save_truth(args, allowed)


if __name__ == "__main__":
    main()
