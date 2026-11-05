# Perturbation Majority Vote

Assign the most frequent label (up / down / non-DE) to a gene based on its dominant behavior in the training set. Ignore perturbation identity.

## Experiments

### 1. Full dataset — within-cell-line

Train on the 60% train split, report performance on the 40% test set within the same cell line.

```
# from majority_vote/; example: K562 on split1 (manuscript); repeat for RPE1, HepG2, Jurkat
# for split2: read csv/split2/DE_DOC_K562_splitted.csv and write to DE_full_within_expr_split2/results
python majority_DE_DOC_file.py \
    --de_doc_file  /projects/ychen756/project_perturb_data/csv/split1/DE_DOC_K562_splitted.csv \
    --dataset_name K562 \
    --output_dir   DE_full_within_expr/results
```

### 2. Full dataset — cross-cell-line

Train using the `train` and `test` splits of 3 non-target cell lines, report performance on the 40% test set of the target cell line. Evaluation is restricted to the common gene universe (`common_gene_universe.csv`) and excludes the dropped perturbations (`dropped_test_perts.json`), so the reported metrics are already on the filtered evaluation set.

```
# from majority_vote/; example: held-out K562 on split1 (manuscript), trained on the other 3; repeat for each held-out line
# for split2: keep the training files on split1, but read the held-out line from csv/split2/, use
# dropped_test_perts_split2.json and write to DE_full_cross_expr_split2/results
CSV=/projects/ychen756/project_perturb_data/csv
python majority_transfer_full.py \
    --de_doc_file_train  ${CSV}/split1/DE_DOC_RPE1_splitted.csv ${CSV}/split1/DE_DOC_HepG2_splitted.csv ${CSV}/split1/DE_DOC_Jurkat_splitted.csv \
    --de_doc_file_test   ${CSV}/split1/DE_DOC_K562_splitted.csv \
    --dataset_name_train RPE1 HepG2 Jurkat \
    --dataset_name_test  K562 \
    --gene_universe      /projects/ychen756/project_perturb_data/common_gene_universe.csv \
    --dropped_perts      /projects/ychen756/project_perturb_data/dropped_test_perts.json \
    --output_dir         DE_full_cross_expr/results
```

- `{TestDS}_transfer_unseen.json` records genes present in the held-out cell line's test set but not in any of the 3 source cell lines' training data.

### 3. PerturbQA — within-cell-line

Train on the PerturbQA train split, report performance on the PerturbQA test split within the same cell line.

```
python majority_perturbQA_DE_file.py \
    --de_file       ${PQADATA}/k562-de.csv \
    --dir_file      ${PQADATA}/k562-dir.csv \
    --dataset_name  K562 \
    --output_dir    DE_PerturbQA_within_expr/results
```

### 4. PerturbQA — cross-cell-line

Train using all (perturbation, gene) pairs from 3 non-target cell lines restricted to the common gene universe, report performance on the PerturbQA test split of the target cell line. Evaluation is restricted to the same gene universe (`common_gene_universe_QA.csv`) and excludes the dropped perturbations (`dropped_test_perts_QA.json`), so the reported metrics are already on the filtered evaluation set.

```
# example: held-out cell line = K562, trained on the other 3
python majority_transfer_perturbQA.py \
    --de_file_train        ${PQADATA}/rpe1-de.csv ${PQADATA}/hepg2-de.csv ${PQADATA}/jurkat-de.csv \
    --dir_file_train       ${PQADATA}/rpe1-dir.csv ${PQADATA}/hepg2-dir.csv ${PQADATA}/jurkat-dir.csv \
    --de_file_test         ${PQADATA}/k562-de.csv \
    --dir_file_test        ${PQADATA}/k562-dir.csv \
    --gene_universe_file   ${GENE_UNIVERSE} \
    --dropped_perts        /projects/ychen756/project_perturb_data/dropped_test_perts_QA.json \
    --dataset_name_train   RPE1 HepG2 Jurkat \
    --dataset_name_test    K562 \
    --output_dir           DE_PerturbQA_cross_expr/results
```

## Utilities

- **`analysis_utility.py`** — `train_gene_majority_vote()`, `predict_from_gene_majority()`, `plot_data_summary()` 
- **`error_utility.py`** — `run_error_analysis_from_results()` and `ErrorAnalyzer` class for per-gene and per-perturbation error analysis