# Regularized Logistic Regression

Per-gene L2-regularized multinomial logistic regression ($C = 0.01$) predicting 3-class DE labels (non-DE / up / down) from 3072-dimensional GenePT perturbation embeddings.

Run all commands from `logistic_reg/`:

```bash
DATA=/path/to/project_perturb_data
EMBED_DIR=${DATA}/embedding
GENEPT=${EMBED_DIR}/GenePT_gene_protein_embedding_model_3_text.pickle.
GENEPT_ADD=${EMBED_DIR}/additional_genePT_embeddings.pkl
PQADATA=${DATA}/perturbqa

# 1. Full dataset — within-cell-line (split1; for split2 use csv/split2/)
python logistic_reg.py \
    --de_doc_file ${DATA}/csv/split1/DE_DOC_K562_splitted.csv \
    --embedding_file ${GENEPT} --embedding_file2 ${GENEPT_ADD} \
    --dataset_name K562_logreg --output_dir logreg_0.01_full_within_expr/results \
    --Cs 0.01 --max_iter 2000

# 2. Full dataset — cross-cell-line (split1; for split2 use split2 target CSV & dropped_test_perts_split2.json)
python logistic_reg.py \
    --train_de_doc_files ${DATA}/csv/split1/DE_DOC_RPE1_splitted.csv,${DATA}/csv/split1/DE_DOC_HepG2_splitted.csv,${DATA}/csv/split1/DE_DOC_Jurkat_splitted.csv \
    --test_de_doc_file ${DATA}/csv/split1/DE_DOC_K562_splitted.csv \
    --dataset_name_test K562 --gene_universe ${DATA}/common_gene_universe.csv \
    --dropped_perts ${DATA}/split1_metrics/dropped_test_perts.json \
    --embedding_file ${GENEPT} --embedding_file2 ${GENEPT_ADD} \
    --dataset_name K562_logreg_transfer --output_dir logreg_0.01_full_cross_expr/results \
    --Cs 0.01 --max_iter 2000

# 3. PerturbQA — within-cell-line
python logistic_reg_perturbQA.py \
    --de_file ${PQADATA}/k562-de.csv --dir_file ${PQADATA}/k562-dir.csv \
    --dataset_name K562 --embedding_file ${GENEPT} --embedding_file2 ${GENEPT_ADD} \
    --output_dir logreg_0.01_perturbQA_within_expr/results --Cs 0.01 --max_iter 2000

# 4. PerturbQA — cross-cell-line
python logistic_reg_perturbQA.py \
    --de_file_train ${PQADATA}/rpe1-de.csv ${PQADATA}/hepg2-de.csv ${PQADATA}/jurkat-de.csv \
    --dir_file_train ${PQADATA}/rpe1-dir.csv ${PQADATA}/hepg2-dir.csv ${PQADATA}/jurkat-dir.csv \
    --de_file_test ${PQADATA}/k562-de.csv --dir_file_test ${PQADATA}/k562-dir.csv \
    --gene_universe_file ${DATA}/perturbqa_metrics/common_gene_universe_QA.csv \
    --dropped_perts ${DATA}/perturbqa_metrics/dropped_test_perts_QA.json \
    --dataset_name_test K562 --embedding_file ${GENEPT} --embedding_file2 ${GENEPT_ADD} \
    --output_dir logreg_0.01_perturbQA_cross_expr/results --Cs 0.01 --max_iter 2000
```

- **Notes:** Repeat for each cell line (`K562`, `RPE1`, `HepG2`, `Jurkat`). Cross-cell-line evaluation filters to the shared gene universe and drops excluded perturbations before scoring. `logistic_reg.py` also accepts `--label_column` for alternative DE threshold runs (`label_padj_0_05`, `label_padj_0_10`, `label_padj_0_05_lfc_0_25`).
