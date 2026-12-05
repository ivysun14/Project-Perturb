# Exploratory use of normalized model predictions as count inputs.
# Same edgeR QL design and filter as edgeR.R; clipping/metadata assignment happen in Python.
suppressPackageStartupMessages({
  library(edgeR)
  library(rhdf5)
  library(data.table)
  library(parallel)
})
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop('Usage: Rscript step4_dl_edger.R input_prefix output_csv')
prefix <- args[1]
counts <- h5read(paste0(prefix, '.h5'), 'counts')
samples <- fread(paste0(prefix, '_samples.csv'), colClasses = list(character = c('pert', 'gem_group')))
genes <- fread(paste0(prefix, '_genes.csv'))$gene
if (nrow(counts) != length(genes) || ncol(counts) != nrow(samples)) stop('Count axes do not match metadata')
if (any(!is.finite(counts)) || any(counts < 0)) stop('Nonfinite or negative edgeR inputs')
rownames(counts) <- genes
alpha <- 0.01
n_cores <- as.integer(Sys.getenv('SLURM_CPUS_PER_TASK', '1'))
run_pert <- function(p) {
  result <- data.table(pert = p, gene = genes, label = 0L, p_value = NA_real_,
                       p_adj = NA_real_, log2FC = NA_real_, tested = FALSE,
                       status = 'insufficient_gem_groups')
  is_pert <- samples$pert == p
  gg <- samples$gem_group[is_pert]
  if (length(unique(gg)) < 2) return(result)
  keep <- is_pert | (samples$pert == 'non-targeting' & samples$gem_group %in% gg)
  gem_group <- factor(samples$gem_group[keep])
  condition <- factor(ifelse(is_pert[keep], 'pert', 'ctrl'), levels = c('ctrl', 'pert'))
  design <- model.matrix(~ gem_group + condition)
  if (qr(design)$rank != ncol(design) || nrow(design) <= ncol(design)) stop(paste('Non-estimable design:', p))
  y <- DGEList(counts[, keep, drop = FALSE])
  selected <- filterByExpr(y, design)
  if (!any(selected)) {
    result[, status := 'no_genes_pass_filter']
    return(result)
  }
  y <- y[selected, , keep.lib.sizes = FALSE]
  fit <- glmQLFit(y, design)
  table <- topTags(glmQLFTest(fit, coef = 'conditionpert'), n = Inf, sort.by = 'none')$table
  index <- match(rownames(table), genes)
  result[, status := 'filtered_by_expression']
  result[index, `:=`(p_value = table$PValue, p_adj = table$FDR,
                     log2FC = table$logFC, tested = TRUE, status = 'tested')]
  result[, label := ifelse(!is.na(p_adj) & p_adj < alpha, ifelse(log2FC > 0, 1L, 2L), 0L)]
  result
}
perts <- setdiff(unique(samples$pert), 'non-targeting')
results <- mclapply(perts, run_pert, mc.cores = n_cores)
failed <- vapply(results, function(x) inherits(x, 'try-error') || is.null(x), logical(1))
if (any(failed)) stop(paste('edgeR failed for:', paste(perts[failed], collapse = ', ')))
result <- rbindlist(results)
if (nrow(result) != length(perts) * length(genes)) stop('Incomplete edgeR output grid')
fwrite(result, args[2])
cat('Saved exploratory edgeR DE:', args[2], '\n')
