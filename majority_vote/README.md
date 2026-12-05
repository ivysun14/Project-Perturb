# Perturbation Majority Vote

Predicts each gene's DE class (non-DE / up / down) from its most frequent class across training perturbations, ignoring perturbation identity.

Run all commands from `majority_vote/`:

```bash
DATA=/path/to/project_perturb_data
CSV=${DATA}/csv/split1
PQADATA=${DATA}/perturbqa

# 1. Full dataset — within-cell-line (split1; for split2 use csv/split2/)
python majority_DE_DOC_file.py \
    --de_doc_file ${CSV}/DE_DOC_K562_splitted.csv \
    --dataset_name K562 --output_dir DE_full_within_expr/results

# 2. Full dataset — cross-cell-line (split1; for split2 use split2 target CSV & dropped_test_perts_split2.json)
python majority_transfer_full.py \
    --de_doc_file_train ${CSV}/DE_DOC_RPE1_splitted.csv ${CSV}/DE_DOC_HepG2_splitted.csv ${CSV}/DE_DOC_Jurkat_splitted.csv \
    --de_doc_file_test ${CSV}/DE_DOC_K562_splitted.csv \
    --dataset_name_train RPE1 HepG2 Jurkat --dataset_name_test K562 \
    --gene_universe ${DATA}/common_gene_universe.csv \
    --dropped_perts ${DATA}/split1_metrics/dropped_test_perts.json \
    --output_dir DE_full_cross_expr/results

# 3. PerturbQA — within-cell-line
python majority_perturbQA_DE_file.py \
    --de_file ${PQADATA}/k562-de.csv --dir_file ${PQADATA}/k562-dir.csv \
    --dataset_name K562 --output_dir DE_PerturbQA_within_expr/results

# 4. PerturbQA — cross-cell-line
python majority_transfer_perturbQA.py \
    --de_file_train ${PQADATA}/rpe1-de.csv ${PQADATA}/hepg2-de.csv ${PQADATA}/jurkat-de.csv \
    --dir_file_train ${PQADATA}/rpe1-dir.csv ${PQADATA}/hepg2-dir.csv ${PQADATA}/jurkat-dir.csv \
    --de_file_test ${PQADATA}/k562-de.csv --dir_file_test ${PQADATA}/k562-dir.csv \
    --gene_universe_file ${DATA}/perturbqa_metrics/common_gene_universe_QA.csv \
    --dropped_perts ${DATA}/perturbqa_metrics/dropped_test_perts_QA.json \
    --dataset_name_train RPE1 HepG2 Jurkat --dataset_name_test K562 \
    --output_dir DE_PerturbQA_cross_expr/results
```

- **Notes:** Repeat for each cell line (`K562`, `RPE1`, `HepG2`, `Jurkat`). Full-data scripts accept `--label_column` for alternative DE thresholds (`label_padj_0_05`, `label_padj_0_10`, `label_padj_0_05_lfc_0_25`). Shared helpers live in `analysis_utility.py` and `error_utility.py`.
