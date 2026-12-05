# Weighted KNN Classifier

Distance-weighted $K$-nearest neighbors ($K \in \{1, 10\}$) for 3-class DE prediction (non-DE / up / down) using cosine similarity over perturbation embeddings (`genept`, `esm2`, `wikicrow`) or Jaccard similarity over shared pathways (`copath`). Pairs with zero valid neighbors default to class 0 (`zero_neighbor=True`).

Run all commands from `KNN_vote/`:

```bash
DATA=/path/to/project_perturb_data
EMBED_DIR=${DATA}/embedding
GENEPT=${EMBED_DIR}/GenePT_gene_protein_embedding_model_3_text.pickle.
GENEPT_ADD=${EMBED_DIR}/additional_genePT_embeddings.pkl
PQADATA=${DATA}/perturbqa
```

## Main Benchmark Runs (GenePT, K562 example)

Repeat for each target cell line (`K562`, `RPE1`, `HepG2`, `Jurkat`) and `--k` in `{1, 10}`:

```bash
# 1. Full dataset — within-cell-line (split1; for split2 use csv/split2/)
python knn_classifier.py \
    --de_doc_file ${DATA}/csv/split1/DE_DOC_K562_splitted.csv \
    --embedding_file ${GENEPT} --embedding_file2 ${GENEPT_ADD} \
    --embedding_mode genept --dataset_name K562_GenePT_k1 \
    --output_dir KNN_full_within_expr/results --skip_cv --k 1

# 2. Full dataset — cross-cell-line (split1; for split2 use split2 target CSV & dropped_test_perts_split2.json)
python knn_classifier_transfer.py \
    --train_de_doc_file ${DATA}/csv/split1/DE_DOC_RPE1_splitted.csv ${DATA}/csv/split1/DE_DOC_HepG2_splitted.csv ${DATA}/csv/split1/DE_DOC_Jurkat_splitted.csv \
    --test_de_doc_file ${DATA}/csv/split1/DE_DOC_K562_splitted.csv \
    --gene_universe ${DATA}/common_gene_universe.csv \
    --dropped_perts ${DATA}/split1_metrics/dropped_test_perts.json \
    --embedding_file ${GENEPT} --embedding_file2 ${GENEPT_ADD} \
    --embedding_mode genept --train_dataset_name RPE1 HepG2 Jurkat --test_dataset_name K562 \
    --k 1 --output_dir KNN_full_cross_expr/results

# 3. PerturbQA — within-cell-line
python knn_classifier_perturbQA.py \
    --de_file ${PQADATA}/k562-de.csv --doc_file ${PQADATA}/k562-dir.csv \
    --embedding_file ${GENEPT} --embedding_file2 ${GENEPT_ADD} \
    --dataset_name K562_GenePT_k10 --output_dir KNN_perturbQA_within_expr/results --skip_cv --k 10

# 4. PerturbQA — cross-cell-line
python knn_classifier_transfer_perturbQA.py \
    --train_de_file ${PQADATA}/rpe1-de.csv ${PQADATA}/hepg2-de.csv ${PQADATA}/jurkat-de.csv \
    --train_dir_file ${PQADATA}/rpe1-dir.csv ${PQADATA}/hepg2-dir.csv ${PQADATA}/jurkat-dir.csv \
    --train_dataset_name RPE1 HepG2 Jurkat \
    --test_de_file ${PQADATA}/k562-de.csv --test_dir_file ${PQADATA}/k562-dir.csv --test_dataset_name K562 \
    --gene_universe_file ${DATA}/perturbqa_metrics/common_gene_universe_QA.csv \
    --dropped_perts ${DATA}/perturbqa_metrics/dropped_test_perts_QA.json \
    --embedding_file ${GENEPT} --embedding_file2 ${GENEPT_ADD} \
    --embedding_mode genept --output_dir KNN_perturbQA_cross_expr/results --k 10
```

## Embedding Sensitivity & Utilities

- **Alternative embeddings (`genept`, `esm2`, `wikicrow`, `copath`):** add `--coverage_filter` to the commands above (evaluating on perturbations covered by all four representations), swap `--embedding_mode` and the corresponding embedding/co-path path, then aggregate results with:
  ```bash
  python collect_within_sensitivity_metrics.py
  python collect_cross_sensitivity_metrics.py
  python collect_within_sensitivity_metrics_perturbQA.py
  python collect_cross_sensitivity_metrics_perturbQA.py
  ```
- **Alternative DE thresholds:** `knn_classifier.py` and `knn_classifier_transfer.py` accept `--label_column` (`label_padj_0_05`, `label_padj_0_10`, `label_padj_0_05_lfc_0_25`).
- **Helper scripts:** `fetch_gene_descriptions.py` + `generate_embeddings.py` (build missing GenePT embeddings), `precompute_pathways.py` (build co-pathway Jaccard neighbors), `check_coverage.py` (embedding coverage summary), `compute_zero_neighbor_pcts.py` (zero-neighbor fallback rates), and `analysis_utility.py` (shared helpers).
