# Differential Expression Sensitivity Analyses

Sensitivity of reference DE labels and model rankings to (1) alternative DE statistical tests (this directory) and (2) alternative significance and fold-change thresholds ([`de_threshold/README.md`](de_threshold/README.md)).

## Alternative DE Methods (Full-Data `split1`)

Shared configuration is in `de_config.py`. Run commands from the repository root (`DATASET`: `K562`, `RPE1`, `HepG2`, or `Jurkat`; pass `--test_run` for a 3-perturbation smoke check).

### 1. Call DE with alternative statistical tests

```bash
# Pseudobulk counts (per gem_group) for edgeR and DESeq2
python de_sensitivity/pseudobulk.py --dataset K562
Rscript de_sensitivity/edgeR.R K562
Rscript de_sensitivity/DESeq2.R K562

# Single-cell parametric and Wilcoxon variants
python de_sensitivity/ttest.py --dataset K562 --variance pooled
python de_sensitivity/ttest.py --dataset K562 --variance welch
python de_sensitivity/wilcoxon_tiecorrected.py --dataset K562
python de_sensitivity/wilcoxon_stratified.py --dataset K562
```

### 2. Label agreement and edgeR benchmark re-evaluation

```bash
# Compare DE call rates, direction concordance, and label agreement across methods
python de_sensitivity/step1_label_agreement.py

# Build split1 truth CSVs with edgeR reference labels for retraining non-DL baselines
python de_sensitivity/step2_build_retrain_labels.py

# Call pseudobulk edgeR DE on DL model predictions and evaluate against edgeR truth
# (--model: Scouter, TranScouter, STATE, VAE_scGen, scVI_mean, scVI_sampling)
python de_sensitivity/step4_dl_edger.py --model Scouter --dataset K562 --stage all

# Compute edgeR model rank correlations (within and cross) and summary plots
python de_sensitivity/step5_model_rank.py --method edgeR --task within --dataset K562
python de_sensitivity/step5_model_rank.py --method edgeR --plot
```

## DE Threshold Sensitivity

See [`de_threshold/README.md`](de_threshold/README.md) for the adjusted $p$-value and $|\log_2\text{FC}|$ threshold sensitivity workflow.
