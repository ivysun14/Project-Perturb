#!/usr/bin/env Rscript
# GO recovery using clusterProfiler and human OrgDb annotations; no expression or DE calling.

activate_go_library <- function() {
    arg <- commandArgs(FALSE)
    script <- sub('^--file=', '', arg[grepl('^--file=', arg)][1])
    if (!is.na(script)) {
        base <- dirname(normalizePath(script))
        if (basename(base) == 'tests') base <- file.path(dirname(base), 'metrics')
        lib <- file.path(base, '.go_R', 'library')
        if (dir.exists(lib)) .libPaths(c(lib, .libPaths()))
    }
}
activate_go_library()

check_packages <- function() {
    packages <- c('clusterProfiler', 'org.Hs.eg.db', 'GO.db', 'AnnotationDbi', 'data.table', 'jsonlite', 'Matrix')
    missing <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
    if (length(missing)) stop('Missing: ', paste(missing, collapse = ', '), '. Run Rscript metrics/setup_go.R.')
    invisible(packages)
}

prepare_go_pairs <- function(prediction, truth, pred_column = 'prediction', truth_column = 'label',
                             genes = NULL, dropped = character()) {
    pred <- data.table::copy(prediction[, c('pert', 'gene', pred_column), with = FALSE])
    actual <- data.table::copy(truth[, c('pert', 'gene', truth_column), with = FALSE])
    data.table::setnames(pred, pred_column, 'pred_label')
    data.table::setnames(actual, truth_column, 'true_label')
    for (frame in list(pred, actual)) {
        for (column in c('pert', 'gene')) {
            data.table::set(frame, j = column, value = as.character(frame[[column]]))
            if (anyNA(frame[[column]]) || any(!nzchar(frame[[column]]))) stop('Missing pair identifiers')
        }
    }
    if (!is.null(genes)) {
        if (!all(genes %in% actual$gene)) stop('Truth does not cover requested common genes')
        actual <- actual[gene %in% genes]
        pred <- pred[gene %in% genes]
    }
    actual <- actual[!pert %in% dropped]
    pred <- pred[!pert %in% dropped]
    if (!nrow(actual) || anyDuplicated(actual[, c('pert', 'gene'), with = FALSE])) stop('Empty or duplicate truth pairs')
    pred <- pred[actual[, c('pert', 'gene'), with = FALSE], on = c('pert', 'gene'), nomatch = 0L]
    if (anyDuplicated(pred[, c('pert', 'gene'), with = FALSE])) stop('Duplicate prediction pairs')
    paired <- merge(actual, pred, by = c('pert', 'gene'), all.x = TRUE, sort = TRUE)
    if (nrow(paired) != nrow(actual) || anyNA(paired$pred_label)) stop('Incomplete predicted pair coverage')
    if (!all(paired$true_label %in% 0:2) || !all(paired$pred_label %in% 0:2)) stop('Labels must be 0=non-DE, 1=up, 2=down')
    background <- sort(unique(paired$gene))
    if (any(paired[, .N, by = pert]$N != length(background))) stop('Incomplete measured gene grid')
    list(pairs = paired, measured_genes = background)
}

build_go_annotation <- function(symbols, ontology = 'BP', min_size = 10L, max_size = 500L) {
    db <- org.Hs.eg.db::org.Hs.eg.db
    valid <- intersect(symbols, AnnotationDbi::keys(db, keytype = 'SYMBOL'))
    if (!length(valid)) stop('No measured gene symbols map to OrgDb')
    mapping <- suppressMessages(AnnotationDbi::select(db, keys = valid, keytype = 'SYMBOL', columns = 'ENTREZID'))
    mapping <- unique(mapping[!is.na(mapping$ENTREZID), c('SYMBOL', 'ENTREZID')])
    ids <- sort(unique(as.character(mapping$ENTREZID)))
    annotations <- suppressMessages(AnnotationDbi::select(db, keys = ids, keytype = 'ENTREZID',
                                                         columns = c('GOALL', 'ONTOLOGYALL')))
    annotations <- unique(annotations[!is.na(annotations$GOALL) & annotations$ONTOLOGYALL == ontology,
                                     c('ENTREZID', 'GOALL')])
    background <- sort(unique(as.character(annotations$ENTREZID)))
    if (!length(background)) stop('No measured genes have annotations in this ontology')
    terms <- split(as.character(annotations$ENTREZID), annotations$GOALL)
    terms <- lapply(terms, unique)
    terms <- terms[lengths(terms) >= min_size & lengths(terms) <= max_size]
    terms <- terms[sort(names(terms))]
    if (!length(terms)) stop('No GO terms pass the measured-background size limits')
    descriptions <- AnnotationDbi::mapIds(GO.db::GO.db, keys = names(terms), keytype = 'GOID',
                                         column = 'TERM', multiVals = 'first')
    list(mapping = mapping, background = background, terms = terms,
         descriptions = descriptions, ontology = ontology, min_size = min_size, max_size = max_size,
         measured_symbols = symbols,
         symbols_without_entrez = setdiff(symbols, mapping$SYMBOL),
         symbols_without_ontology = setdiff(symbols, mapping$SYMBOL[mapping$ENTREZID %in% background]))
}

go_queries <- function(pairs, label_column, direction, annotation) {
    labels <- pairs[[label_column]]
    selected <- if (direction == 'de') labels != 0L else labels == if (direction == 'up') 1L else 2L
    symbol_queries <- split(pairs$gene[selected], factor(pairs$pert[selected], levels = sort(unique(pairs$pert))))
    mapping <- split(as.character(annotation$mapping$ENTREZID), annotation$mapping$SYMBOL)
    lapply(symbol_queries, function(symbols) intersect(unique(unlist(mapping[unique(symbols)], use.names = FALSE)),
                                                       annotation$background))
}

run_go_ora <- function(queries, annotation) {
    perts <- sort(names(queries))
    terms <- names(annotation$terms)
    dims <- list(perts, terms)
    hits <- matrix(0L, length(perts), length(terms), dimnames = dims)
    p <- q <- matrix(1, nrow(hits), ncol(hits), dimnames = dims)
    fold <- matrix(NA_real_, nrow(hits), ncol(hits), dimnames = dims)
    sizes <- lengths(annotation$terms)
    N <- length(annotation$background)
    n <- stats::setNames(integer(length(perts)), perts)
    membership <- Matrix::sparseMatrix(
        i = match(unlist(annotation$terms, use.names = FALSE), annotation$background),
        j = rep(seq_along(terms), sizes), x = 1L, dims = c(N, length(terms)))
    for (i in seq_along(perts)) {
        query <- intersect(unique(queries[[perts[i]]]), annotation$background)
        n[i] <- length(query)
        if (!n[i]) next
        hits[i, ] <- as.integer(Matrix::colSums(membership[match(query, annotation$background), , drop = FALSE]))
        fold[i, ] <- (hits[i, ] / n[i]) / (sizes / N)
        result <- suppressMessages(clusterProfiler::enrichGO(
            gene = query, OrgDb = org.Hs.eg.db::org.Hs.eg.db, keyType = 'ENTREZID', ont = annotation$ontology,
            universe = annotation$background, pAdjustMethod = 'BH', pvalueCutoff = 1, qvalueCutoff = 1,
            minGSSize = annotation$min_size, maxGSSize = annotation$max_size, readable = FALSE))
        # Use the complete internal result, before display/significance filtering.
        tested <- if (is.null(result)) data.frame() else result@result
        expected <- terms[hits[i, ] > 0L]
        if (!setequal(tested$ID, expected)) stop('clusterProfiler term roster differs from the fixed annotation')
        if (nrow(tested)) {
            j <- match(tested$ID, terms)
            stopifnot(all(tested$Count == hits[i, j]),
                      all(as.integer(sub('.*/', '', tested$GeneRatio)) == n[i]),
                      all(as.integer(sub('.*/', '', tested$BgRatio)) == N))
            raw <- stats::phyper(hits[i, j] - 1L, sizes[j], N - sizes[j], n[i], lower.tail = FALSE)
            stopifnot(isTRUE(all.equal(unname(tested$pvalue), unname(raw), tolerance = 1e-10)),
                      isTRUE(all.equal(unname(tested$p.adjust), unname(stats::p.adjust(raw, 'BH')), tolerance = 1e-10)))
            p[i, j] <- tested$pvalue
            q[i, j] <- tested$p.adjust
        }
    }
    list(perturbations = perts, terms = terms, term_sizes = sizes, query_sizes = n,
         overlap = hits, p_value = p, p_adj = q, fold_enrichment = fold, background_size = N)
}

safe_spearman <- function(a, b) {
    a <- as.vector(a); b <- as.vector(b)
    if (length(a) < 2L || any(!is.finite(a)) || any(!is.finite(b)) || length(unique(a)) < 2L || length(unique(b)) < 2L) return(NA_real_)
    unname(stats::cor(a, b, method = 'spearman'))
}

compare_go <- function(predicted, actual, alpha = 0.05) {
    stopifnot(identical(predicted$perturbations, actual$perturbations), identical(predicted$terms, actual$terms),
              identical(predicted$term_sizes, actual$term_sizes), predicted$background_size == actual$background_size)
    a <- predicted$p_adj < alpha & predicted$fold_enrichment > 1
    b <- actual$p_adj < alpha & actual$fold_enrichment > 1
    a[is.na(a)] <- FALSE; b[is.na(b)] <- FALSE
    shared <- rowSums(a & b); union <- rowSums(a | b)
    jaccard <- ifelse(union > 0, shared / union, NA_real_)
    valid <- is.finite(predicted$fold_enrichment) & is.finite(actual$fold_enrichment)
    per_pert <- data.frame(pert = actual$perturbations, go_jaccard = jaccard,
        go_spearman = vapply(seq_along(jaccard), function(i) safe_spearman(predicted$fold_enrichment[i, ], actual$fold_enrichment[i, ]), numeric(1)),
        pred_de_genes = unname(predicted$query_sizes), true_de_genes = unname(actual$query_sizes),
        pred_enriched_terms = rowSums(a), true_enriched_terms = rowSums(b),
        shared_enriched_terms = shared, union_enriched_terms = union)
    summary <- data.frame(go_jaccard = if (any(is.finite(jaccard))) mean(jaccard, na.rm = TRUE) else NA_real_,
        go_spearman = safe_spearman(predicted$fold_enrichment, actual$fold_enrichment),
        go_spearman_defined_subset = safe_spearman(predicted$fold_enrichment[valid], actual$fold_enrichment[valid]),
        go_jaccard_defined = sum(is.finite(jaccard)), go_spearman_per_pert_defined = sum(is.finite(per_pert$go_spearman)),
        n_both_empty_enriched = sum(union == 0), n_defined_fold_pairs = sum(valid), n_total_fold_pairs = length(valid),
        n_perturbations = length(jaccard), n_go_terms = length(actual$terms), background_size = actual$background_size)
    list(summary = summary, per_perturbation = per_pert)
}

parse_go_args <- function(args) {
    options <- list(split = 'split1', `data-dir` = '/projects/ychen756/project_perturb_data', ontology = 'BP',
                    directions = 'de', `go-alpha` = '0.05', `min-size` = '10', `max-size` = '500', `truth-label-column` = 'label')
    allowed <- c(names(options), 'prediction', 'truth', 'output-dir', 'task', 'dataset', 'prediction-label-column',
                 'gene-universe', 'dropped-perts', 'truth-is-evaluation-set')
    while (length(args)) {
        key <- sub('^--', '', args[1]); args <- args[-1]
        if (!key %in% allowed) stop('Unknown option: ', key)
        if (key == 'truth-is-evaluation-set') { options[[key]] <- TRUE; next }
        if (!length(args) || startsWith(args[1], '--')) stop('Missing value for --', key)
        if (key == 'directions') {
            count <- if (any(startsWith(args, '--'))) which(startsWith(args, '--'))[1] - 1L else length(args)
            options[[key]] <- unique(unlist(strsplit(args[seq_len(count)], ',', fixed = TRUE)))
            args <- args[-seq_len(count)]
        } else { options[[key]] <- args[1]; args <- args[-1] }
    }
    for (key in c('prediction', 'truth', 'output-dir', 'task', 'dataset')) if (is.null(options[[key]])) stop('Required: --', key)
    stopifnot(options$task %in% c('within', 'cross'), options$split %in% c('split1', 'split2'),
              options$dataset %in% c('k562', 'rpe1', 'hepg2', 'jurkat'), options$ontology %in% c('BP', 'MF', 'CC'),
              all(options$directions %in% c('de', 'up', 'down')))
    options
}

main <- function(args = commandArgs(TRUE)) {
    if ('--help' %in% args) {
        cat('Usage: Rscript metrics/pathway_metrics.R --prediction FILE --truth FILE',
            '--task within|cross --dataset k562|rpe1|hepg2|jurkat --output-dir NEW_DIRECTORY\n',
            'Optional: --split split1|split2 --ontology BP|MF|CC --directions de up down\n',
            '--go-alpha 0.05 --min-size 10 --max-size 500 --truth-label-column label\n',
            '--prediction-label-column COLUMN --gene-universe CSV --dropped-perts JSON\n',
            '--data-dir DIRECTORY --truth-is-evaluation-set\n',
            'See metrics/README.md for setup and usage details.\n')
        return(invisible(NULL))
    }
    opt <- parse_go_args(args)
    packages <- check_packages()
    alpha <- as.numeric(opt[['go-alpha']]); min_size <- as.integer(opt[['min-size']]); max_size <- as.integer(opt[['max-size']])
    stopifnot(is.finite(alpha), alpha > 0, alpha < 1, min_size >= 1, max_size >= min_size)
    header <- names(data.table::fread(opt$prediction, nrows = 0L))
    pred_column <- opt[['prediction-label-column']]
    if (is.null(pred_column)) pred_column <- if ('prediction' %in% header) 'prediction' else 'label'
    pred <- data.table::fread(opt$prediction, select = c('pert', 'gene', pred_column), na.strings = NULL,
                             colClasses = c(pert = 'character', gene = 'character'))
    header <- names(data.table::fread(opt$truth, nrows = 0L))
    truth <- data.table::fread(opt$truth, select = c('pert', 'gene', opt[['truth-label-column']], intersect(header, 'split_calib')),
                              na.strings = NULL, colClasses = c(pert = 'character', gene = 'character'))
    if ('split_calib' %in% header) truth <- truth[split_calib %in% c('calibration', 'test')] else
        if (!isTRUE(opt[['truth-is-evaluation-set']])) stop('Truth lacks split_calib; explicitly supply --truth-is-evaluation-set')
    common <- opt[['gene-universe']]; drop_path <- opt[['dropped-perts']]
    if (opt$task == 'cross') {
        if (is.null(common)) common <- file.path(opt[['data-dir']], 'common_gene_universe.csv')
        if (is.null(drop_path)) drop_path <- file.path(opt[['data-dir']], paste0(opt$split, '_metrics'),
            if (opt$split == 'split1') 'dropped_test_perts.json' else 'dropped_test_perts_split2.json')
    }
    genes <- NULL; dropped <- character()
    if (!is.null(common)) {
        universe <- data.table::fread(common, na.strings = NULL)
        column <- if ('gene_name' %in% names(universe)) 'gene_name' else 'gene'
        genes <- unique(as.character(universe[[column]]))
    }
    if (!is.null(drop_path)) {
        drops <- jsonlite::fromJSON(drop_path)
        if (!opt$dataset %in% names(drops)) stop('Dataset is missing from drop JSON')
        dropped <- as.character(drops[[opt$dataset]])
    }
    prepared <- prepare_go_pairs(pred, truth, pred_column, opt[['truth-label-column']], genes, dropped)
    annotation <- build_go_annotation(prepared$measured_genes, opt$ontology, min_size, max_size)
    out <- opt[['output-dir']]
    if (dir.exists(out) && length(list.files(out, all.files = TRUE, no.. = TRUE))) stop('Output directory must be new or empty: ', out)
    dir.create(out, recursive = TRUE, showWarnings = FALSE)
    saveRDS(annotation, file.path(out, 'annotation.rds'))
    data.table::fwrite(annotation$mapping, file.path(out, 'gene_mapping.csv'))
    data.table::fwrite(data.frame(term = names(annotation$terms), description = unname(annotation$descriptions),
                                measured_size = lengths(annotation$terms)), file.path(out, 'terms.csv'))
    summaries <- list()
    for (direction in opt$directions) {
        predicted <- run_go_ora(go_queries(prepared$pairs, 'pred_label', direction, annotation), annotation)
        actual <- run_go_ora(go_queries(prepared$pairs, 'true_label', direction, annotation), annotation)
        comparison <- compare_go(predicted, actual, alpha)
        comparison$summary$direction <- direction
        summaries[[direction]] <- comparison$summary
        saveRDS(predicted, file.path(out, paste0(direction, '_predicted_ora.rds')))
        saveRDS(actual, file.path(out, paste0(direction, '_truth_ora.rds')))
        data.table::fwrite(comparison$per_perturbation, file.path(out, paste0(direction, '_per_perturbation.csv')))
        print(comparison$summary)
    }
    data.table::fwrite(data.table::rbindlist(summaries), file.path(out, 'metrics.csv'))
    sources <- c(opt$prediction, opt$truth, common, drop_path)
    protocol <- list(options = opt, inputs_md5 = as.list(tools::md5sum(sources)),
        packages = as.list(vapply(packages, function(p) as.character(utils::packageVersion(p)), character(1))),
        annotation_metadata = AnnotationDbi::metadata(org.Hs.eg.db::org.Hs.eg.db),
        annotation_md5 = unname(tools::md5sum(file.path(out, 'annotation.rds'))),
        evaluation = 'combined calibration+test; cross common genes and split-specific perturbation drops before both lists',
        n_evaluation_pairs = nrow(prepared$pairs), n_measured_symbols = length(prepared$measured_genes),
        n_annotated_background_entrez = length(annotation$background),
        symbols_without_entrez = annotation$symbols_without_entrez,
        symbols_without_ontology = annotation$symbols_without_ontology,
        background = 'Measured genes mapped to unique Entrez IDs with annotations in the selected GO ontology; standard clusterProfiler background',
        identifier_mapping = 'All SYMBOL-to-ENTREZ mappings retained; Entrez IDs deduplicated within each query and background',
        ontology_propagation = 'OrgDb GOALL includes ancestor annotations',
        correction = 'Standard clusterProfiler BH across eligible terms with at least one query hit, separately per perturbation/list; zero-hit terms p=q=1',
        significance = 'BH adjusted p < go-alpha and fold enrichment > 1; no additional qvalue filtering',
        fold = '(overlap/query annotated Entrez count)/(term annotated Entrez count/background annotated Entrez count)',
        spearman = 'All fixed perturbation-by-term fold enrichments, including nonsignificant and zero-hit terms',
        empty_lists = 'p=q=1, fold undefined; strict headline Spearman undefined, finite-subset diagnostic retained',
        empty_enriched_union = 'Jaccard undefined and excluded from mean, with counts reported')
    jsonlite::write_json(protocol, file.path(out, 'protocol.json'), pretty = TRUE, auto_unbox = TRUE, na = 'null')
    writeLines(capture.output(utils::sessionInfo()), file.path(out, 'sessionInfo.txt'))
}

if (sys.nframe() == 0L) main()
