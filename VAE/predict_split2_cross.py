"""Evaluate split2 target perturbations with a saved split1 cross-cell VAE."""
import argparse
from pathlib import Path


def predict(args):
    import anndata as ad
    import pandas as pd
    import torch
    import utils
    from main import main as run_experiment
    from truth import select_truth

    old = args.old_run.expanduser().resolve()
    run = args.output_dir.expanduser().resolve()
    data = args.data_root.expanduser().resolve()
    cell = args.cell_line
    source_dir = (args.split1_csv_dir or data / "csv").expanduser().resolve()
    target_csv = (args.split2_csv or data / "csv/split2" / f"DE_DOC_{cell}_splitted.csv").expanduser().resolve()
    embedding = (args.embedding_path or data / "embedding/GenePT_gene_protein_embedding_model_3_text.pickle.").expanduser().resolve()
    extra = (args.missing_embedding_path or data / "embedding/additional_genePT_embeddings.pkl").expanduser().resolve()
    checkpoint = old / "models/best_model.pt"
    if run == old or old in run.parents:
        raise ValueError("Use an output directory outside the saved split1 run.")
    if run.name != f"{cell}_cross":
        raise ValueError(f"--output_dir must end in {cell}_cross.")
    if run.exists():
        raise FileExistsError(f"Use a new output directory: {run}")
    split_paths = {
        c: target_csv if c == cell else source_dir / f"DE_DOC_{c}_splitted.csv"
        for c in ("K562", "RPE1", "Jurkat", "HepG2")
    }
    for path in [checkpoint, embedding, extra, *split_paths.values(),
                 *(data / "h5ad_objects" / f"{c}_raw.h5ad" for c in split_paths)]:
        if not path.is_file():
            raise FileNotFoundError(path)
    split = pd.read_csv(target_csv)
    expected = set(split.loc[split.split_calib.isin(["test", "calibration"]), "pert"].astype(str)) | {"non-targeting"}
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    z_dim = state["fc_mu.weight"].shape[0]
    gene_dim = state["encoder1.0.weight"].shape[1]
    del state

    run.mkdir(parents=True)
    (run / "models").symlink_to(old / "models", target_is_directory=True)
    # As in the reference split2 runner, donors retain their split1 pools.
    original_resolver = utils.resolve_split_csv_path_for_cell
    utils.resolve_split_csv_path_for_cell = lambda template, c, expected_cells=None: str(split_paths[c])
    print("FROZEN_CHECKPOINT", checkpoint, flush=True)
    try:
        run_experiment(
            z_dim=z_dim, alpha=0.1, cell_line=cell, mode="cross",
            n_epochs=100, batch_size=256, dropout_rate=0.05, learning_rate=0.0001,
            stage="test", seed=42, log="test.log",
            split_set_train="train,test", split_set_test="test,calibration",
            split_set_calibration="calibration", split_column="split_calib",
            split_csv_path=str(target_csv), dataset_dir=str(data / "h5ad_objects"),
            embedding_path=str(embedding), missing_embedding_path=str(extra),
            output_root=str(run.parent), use_split_gene_space=False,
        )
    finally:
        utils.resolve_split_csv_path_for_cell = original_resolver

    path = run / "prediction" / f"{cell}_cross_test,calibration.h5ad"
    pred = ad.read_h5ad(path, backed="r")
    raw = ad.read_h5ad(data / "h5ad_objects" / f"{cell}_raw.h5ad", backed="r")
    try:
        if pred.n_vars != gene_dim or not pred.var_names.is_unique:
            raise ValueError("Prediction gene space does not match the checkpoint.")
        if set(pred.obs.gene.astype(str)) != expected:
            raise ValueError("Prediction does not cover the full split2 evaluation set.")
        # Match the reference: build truth from all real target cells on prediction genes.
        real = select_truth(raw, pred, output_scale="log1p")
        real.write_h5ad(path.with_name(path.stem + "_true.h5ad"))
        print("VERIFIED", path.name, "full_eval_perts", len(expected) - 1,
              "true", real.shape, "log1p_cp10k", flush=True)
    finally:
        raw.file.close()
        pred.file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell_line", choices=("RPE1", "K562", "Jurkat", "HepG2"), required=True)
    parser.add_argument("--old_run", type=Path, required=True, help="Saved split1 <CELL_LINE>_cross run.")
    parser.add_argument("--output_dir", type=Path, required=True, help="New run directory ending in <CELL_LINE>_cross.")
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--split1_csv_dir", type=Path, help="Original donor split CSV directory; defaults to <data_root>/csv.")
    parser.add_argument("--split2_csv", type=Path, help="Target split2 CSV; defaults to <data_root>/csv/split2/DE_DOC_<CELL_LINE>_splitted.csv.")
    parser.add_argument("--embedding_path", type=Path)
    parser.add_argument("--missing_embedding_path", type=Path)
    predict(parser.parse_args())


if __name__ == "__main__":
    main()
