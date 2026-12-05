# DESeq2.R
# ========
#
# Pseudobulk DE calling with DESeq2, following Nadig et al. (2025, Nat Genet): for each
# perturbation, per-gem-group pseudobulks of perturbed and non-targeting cells are fit with a
# negative binomial GLM ~ gem_group + condition, and condition is tested with a likelihood
# ratio test against ~ gem_group.
#
# Input: pseudobulk files from pseudobulk.py
# Output: DE_DESeq2_{dataset}.csv with columns pert, gene, label, p_value (raw), p_adj (BH), log2FC
#   label: 0 non-DE, 1 up, 2 down; p_adj NA (label 0) for genes removed by independent filtering
#
# Usage: Rscript DESeq2.R K562 [--test_run]   (--test_run: first 3 perturbations only)

suppressPackageStartupMessages({
  library(DESeq2)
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
  col_data <- data.frame(
    gem_group = factor(samples$gem_group[keep]),
    condition = factor(ifelse(is_pert[keep], "pert", "ctrl"), levels = c("ctrl", "pert"))
  )
  dds <- DESeqDataSetFromMatrix(counts[, keep], col_data, design = ~ gem_group + condition)
  dds <- DESeq(dds, test = "LRT", reduced = ~ gem_group, quiet = TRUE)
  res <- results(dds, name = "condition_pert_vs_ctrl", alpha = alpha)
  sig <- !is.na(res$padj) & res$padj < alpha
  data.table(pert = p, gene = genes,
             label = ifelse(sig, ifelse(res$log2FoldChange > 0, 1L, 2L), 0L),
             p_value = res$pvalue, p_adj = res$padj, log2FC = res$log2FoldChange)
}

# One fork per perturbation to bound worker memory
res <- rbindlist(mclapply(perts, run_pert, mc.cores = n_cores, mc.preschedule = FALSE))
cat("Label counts:\n"); print(table(res$label))
out_path <- file.path(data_dir, "labels", "DESeq2", paste0("DE_DESeq2_", dataset, if (test_run) "_testrun", ".csv"))
fwrite(res, out_path)
cat("Saved to", out_path, "\n")
