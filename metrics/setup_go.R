#!/usr/bin/env Rscript
# Install GO dependencies in a project-local library without changing the conda library.
args <- commandArgs(trailingOnly = FALSE)
script <- sub('^--file=', '', args[grepl('^--file=', args)][1])
lib <- file.path(dirname(normalizePath(script)), '.go_R', 'library')
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(lib, .libPaths()))
options(repos = c(CRAN = 'https://cloud.r-project.org'), timeout = 1200)
if (!requireNamespace('BiocManager', quietly = TRUE)) install.packages('BiocManager', lib = lib)
# Avoid mixing system ICU headers with conda ICU, and avoid a new CMake dependency.
if (!requireNamespace('stringi', quietly = TRUE)) {
    install.packages('stringi', lib = lib, configure.args = '--disable-pkg-config')
}
if (!requireNamespace('fs', quietly = TRUE)) {
    install.packages('https://cloud.r-project.org/src/contrib/Archive/fs/fs_1.6.6.tar.gz',
                     lib = lib, repos = NULL, type = 'source')
}
# Bioconductor 3.20's ggtree needs the ggplot2 3.x API. Keep this local to GO.
if (getRversion() >= '4.4' && getRversion() < '4.5' && !requireNamespace('mgcv', quietly = TRUE)) {
    install.packages('https://cloud.r-project.org/src/contrib/Archive/mgcv/mgcv_1.9-3.tar.gz',
                     lib = lib, repos = NULL, type = 'source')
}
if (getRversion() >= '4.4' && getRversion() < '4.5' &&
    (!file.exists(file.path(lib, 'ggplot2', 'DESCRIPTION')) ||
     as.character(utils::packageVersion('ggplot2', lib.loc = lib)) != '3.5.2')) {
    install.packages('https://cloud.r-project.org/src/contrib/Archive/ggplot2/ggplot2_3.5.2.tar.gz',
                     lib = lib, repos = NULL, type = 'source')
}
needed <- c('clusterProfiler', 'org.Hs.eg.db', 'GO.db', 'AnnotationDbi', 'data.table', 'jsonlite')
missing <- needed[!vapply(needed, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) BiocManager::install(missing, lib = lib, ask = FALSE, update = FALSE, Ncpus = 2)
stopifnot(all(vapply(needed, requireNamespace, logical(1), quietly = TRUE)))
for (package in needed) cat(package, as.character(packageVersion(package)), '\n')
