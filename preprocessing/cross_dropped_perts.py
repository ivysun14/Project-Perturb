"""
cross_dropped_perts.py
======================

Perturbations dropped from the cross-cell-line evaluation: for each held-out cell line, its
evaluation perturbations (split_calib in {calibration, test} of --eval_split_dir) that occur in none
of the other three lines' training perturbations (split_calib in {train, test} of --train_split_dir,
the set the cross-cell-line models were trained on).

split2 reuses the models trained on split1, so its evaluation set is checked against split1 training:
    python preprocessing/cross_dropped_perts.py \
        --eval_split_dir /projects/ychen756/project_perturb_data/csv/split2 \
        --train_split_dir /projects/ychen756/project_perturb_data/csv/split1 \
        --out /projects/ychen756/project_perturb_data/dropped_test_perts_split2.json
"""

import os
import json
import argparse
import pandas as pd

DATASETS = {"k562": "K562", "rpe1": "RPE1", "hepg2": "HepG2", "jurkat": "Jurkat"}


def load_splits(split_dir):
    return {ds: pd.read_csv(os.path.join(split_dir, f"DE_DOC_{name}_splitted.csv"), usecols=["pert", "split_calib"])
            .drop_duplicates("pert").set_index("pert")["split_calib"] for ds, name in DATASETS.items()}


def dropped_perts(eval_split_dir, train_split_dir):
    eval_splits, train_splits = load_splits(eval_split_dir), load_splits(train_split_dir)
    out = {}
    for ds, s in eval_splits.items():
        trained = set().union(*[set(o.index[o.isin(["train", "test"])]) for d, o in train_splits.items() if d != ds])
        out[ds] = sorted(p for p in s.index[s.isin(["calibration", "test"])] if p not in trained)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_split_dir", required=True)
    parser.add_argument("--train_split_dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = dropped_perts(args.eval_split_dir, args.train_split_dir)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print({ds: len(p) for ds, p in out.items()}, "->", args.out)


if __name__ == "__main__":
    main()
