# Logistic Regression Baseline

Per-gene multinomial logistic regression for 3-class differential expression (DE) prediction (up / down / non-DE) in perturb-seq experiments.

Each perturbation is represented as a GenePT embedding vector (3072-d). A separate `LogisticRegression` model is trained for each gene independently, using the perturbation embeddings as features and that gene's DE labels as targets. To predict the label for a test (perturbation, gene) pair, the perturbation's embedding is passed through the gene's model, which outputs a 3-class probability via softmax.

All experiments use a fixed regularisation strength C = 0.01 (L2 penalty).

## Experiments

### 1. Full dataset — within-cell-line

Train on the 60% train split, report performance on the 40% test set within the same cell line.

```
# from logistic_reg/; example: K562 on split1 (manuscript); repeat for RPE1, HepG2, Jurkat
# for split2: read csv/split2/DE_DOC_K562_splitted.csv and write to logreg_0.01_full_within_expr_split2/results
DATA=/projects/ychen756/project_perturb_data
GENEPT=${DATA}/embedding/GenePT_gene_protein_embedding_model_3_text.pickle.
GENEPT_ADD=${DATA}/embedding/additional_genePT_embeddings.pkl
python logistic_reg.py \
    --de_doc_file     ${DATA}/csv/split1/DE_DOC_K562_splitted.csv \
    --embedding_file  ${GENEPT} \
    --embedding_file2 ${GENEPT_ADD} \
    --dataset_name    K562_logreg \
    --output_dir      logreg_0.01_full_within_expr/results \
    --Cs 0.01 \
    --max_iter 2000
```

### 2. Full dataset — cross-cell-line

Train using the `train` and `test` splits of 3 non-target cell lines, report performance on the 40% test set of the target cell line.

Evaluation keeps only `common_gene_universe.csv` genes and excludes the held-out line's dropped
perturbations before prediction. Calibration, test, and combined predictions and metrics, plus the
combined PR/ROC plots, are saved directly in `results/` on this filtered evaluation set.

```
# from logistic_reg/; example: held-out K562 on split1 (manuscript), trained on the other 3; repeat for each held-out line
# for split2: keep the training files on split1, but read the held-out line from csv/split2/ and write to
# logreg_0.01_full_cross_expr_split2/results (fitted models are not saved; refitting on split1 gives the same model)
# also change --dropped_perts to dropped_test_perts_split2.json
DATA=/projects/ychen756/project_perturb_data
GENEPT=${DATA}/embedding/GenePT_gene_protein_embedding_model_3_text.pickle.
GENEPT_ADD=${DATA}/embedding/additional_genePT_embeddings.pkl
python logistic_reg.py \
    --train_de_doc_files ${DATA}/csv/split1/DE_DOC_RPE1_splitted.csv,${DATA}/csv/split1/DE_DOC_HepG2_splitted.csv,${DATA}/csv/split1/DE_DOC_Jurkat_splitted.csv \
    --test_de_doc_file   ${DATA}/csv/split1/DE_DOC_K562_splitted.csv \
    --dataset_name_test  K562 \
    --gene_universe      ${DATA}/common_gene_universe.csv \
    --dropped_perts      ${DATA}/dropped_test_perts.json \
    --embedding_file     ${GENEPT} \
    --embedding_file2    ${GENEPT_ADD} \
    --dataset_name       K562_logreg_transfer \
    --output_dir         logreg_0.01_full_cross_expr/results \
    --Cs 0.01 \
    --max_iter 2000

```

### 3. PerturbQA — within-cell-line

Train on the PerturbQA train split, report performance on the PerturbQA test split within the same cell line.

```
python logistic_reg_perturbQA.py \
    --de_file         ${PQADATA}/k562-de.csv \
    --dir_file        ${PQADATA}/k562-dir.csv \
    --dataset_name    K562 \
    --embedding_file  ${EMBED_DIR}/GenePT_gene_protein_embedding_model_3_text.pickle. \
    --embedding_file2 ${EMBED_DIR}/additional_genePT_embeddings.pkl \
    --output_dir      logreg_0.01_perturbQA_within_expr/results \
    --Cs 0.01 \
    --max_iter 2000
```

### 4. PerturbQA — cross-cell-line

Train using all (perturbation, gene) pairs from 3 non-target cell lines restricted to the common gene universe, report performance on the PerturbQA test split of the target cell line.

Evaluation retains only existing PerturbQA test pairs in the common gene universe and excludes
the held-out line's dropped perturbations. Filtered predictions, metrics, and PR/ROC plots are
saved directly in `results/`.

```
# example: held-out cell line = K562, trained on the other 3
python logistic_reg_perturbQA.py \
    --de_file_train        ${PQADATA}/rpe1-de.csv ${PQADATA}/hepg2-de.csv ${PQADATA}/jurkat-de.csv \
    --dir_file_train       ${PQADATA}/rpe1-dir.csv ${PQADATA}/hepg2-dir.csv ${PQADATA}/jurkat-dir.csv \
    --de_file_test         ${PQADATA}/k562-de.csv \
    --dir_file_test        ${PQADATA}/k562-dir.csv \
    --gene_universe_file   ${GENE_UNIVERSE} \
    --dropped_perts        /projects/ychen756/project_perturb_data/dropped_test_perts_QA.json \
    --dataset_name_test    K562 \
    --embedding_file       ${EMBED_DIR}/GenePT_gene_protein_embedding_model_3_text.pickle. \
    --embedding_file2      ${EMBED_DIR}/additional_genePT_embeddings.pkl \
    --output_dir           logreg_0.01_perturbQA_cross_expr/results \
    --Cs 0.01 \
    --max_iter 2000

```
