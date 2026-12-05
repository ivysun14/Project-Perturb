# edgeR.R
# =======
#
# Pseudobulk DE calling with the edgeR quasi-likelihood (QL) pipeline. Same per-perturbation
# design as DESeq2.R (per-gem-group pseudobulks, ~ gem_group + condition).
#
# Input: pseudobulk files from pseudobulk.py
# Output: DE_edgeR_{dataset}.csv with columns pert, gene, label, p_value (raw), p_adj (BH), log2FC
#   label: 0 non-DE, 1 up, 2 down. Genes removed by filterByExpr have p_value/p_adj NA and label 0.
#
# Usage: Rscript edgeR.R K562 [--test_run]   (--test_run: first 3 perturbations only)

suppressPackageStartupMessages({
  library(edgeR)
  library(rhdf5)
  library(data.table)
  library(parallel)
})

args <- commandArgs(trailingOnly = TRUE)
dataset <- args[1]
test_run <- "--test_run" %in% args
alpha <- 0.01
control <- "non-targeting"
data_dir <- "/projects/ychen756/project_perturb_data/de_sensitivity"
n_cores <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "1"))

prefix <- file.path(data_dir, "pseudobulk", paste0(dataset, "_pseudobulk"))
counts <- h5read(paste0(prefix, ".h5"), "counts")  # h5 is row-major, so this arrives genes x samples
samples <- fread(paste0(prefix, "_samples.csv"), colClasses = list(character = c("pert", "gem_group")))
genes <- fread(paste0(prefix, "_genes.csv"))$gene
rownames(counts) <- genes
perts <- setdiff(unique(samples$pert), control)
if (test_run) perts <- head(perts, 3)
cat(sprintf("%s: %d genes x %d pseudobulk samples, %d perturbations, %d cores\n",
            dataset, nrow(counts), ncol(counts), length(perts), n_cores))

run_pert <- function(p) {
  is_pert <- samples$pert == p
  gg <- samples$gem_group[is_pert]
  # Controls only from gem groups containing this perturbation
  keep <- is_pert | (samples$pert == control & samples$gem_group %in% gg)
  if (length(gg) < 2) {
    message(sprintf("Skipping %s: present in %d gem group(s), no residual df", p, length(gg)))
    return(NULL)
  }
  gem_group <- factor(samples$gem_group[keep])
  condition <- factor(ifelse(is_pert[keep], "pert", "ctrl"), levels = c("ctrl", "pert"))
  design <- model.matrix(~ gem_group + condition)

  # edgeR fit for one perturbation
  # wrap the raw count matrix (genes × samples) in edgeR's container
  y <- DGEList(counts[, keep])
  # filter genes with too few counts to test
  y <- y[filterByExpr(y, design), , keep.lib.sizes = FALSE]
  
  # Library-size normalization only (no TMM: unreliable for 1-3 cell libraries)
  
  # fit a negative binomial GLM to each gene
  fit <- glmQLFit(y, design)
  tt <- topTags(glmQLFTest(fit, coef = "conditionpert"), n = Inf, sort.by = "none")$table
  pval <- setNames(rep(NA_real_, length(genes)), genes)
  padj <- pval
  lfc <- pval
  pval[rownames(tt)] <- tt$PValue
  padj[rownames(tt)] <- tt$FDR
  lfc[rownames(tt)] <- tt$logFC
  sig <- !is.na(padj) & padj < alpha
  data.table(pert = p, gene = genes,
             label = ifelse(sig, ifelse(lfc > 0, 1L, 2L), 0L),
             p_value = pval, p_adj = padj, log2FC = lfc)
}

res <- rbindlist(mclapply(perts, run_pert, mc.cores = n_cores))
cat("Label counts:\n"); print(table(res$label))
out_path <- file.path(data_dir, "labels", "edgeR", paste0("DE_edgeR_", dataset, if (test_run) "_testrun", ".csv"))
fwrite(res, out_path)
cat("Saved to", out_path, "\n")
