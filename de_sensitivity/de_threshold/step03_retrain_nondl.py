"""Run unchanged non-DL classifiers against threshold-specific split1 labels."""
from pathlib import Path
import argparse
import json
import subprocess
import sys

import polars as pl

from threshold_common import (REPO, DATA, NONDL, DATASETS, NEW_DEFINITIONS, labels_path, result_dir,
                    native_metric_path, truth_table, paired_predictions, cohort_signature, LABEL_COLUMNS)


def command(definition, model, task, dataset, data_dir=DATA):
    ds = DATASETS[dataset]
    target = str(labels_path(definition, dataset, data_dir))
    sources = [str(labels_path(definition, source, data_dir)) for source in DATASETS if source != dataset]
    source_names = [name for key, name in DATASETS.items() if key != dataset]
    output = str(result_dir(definition, model, task, data_dir))
    embeddings = ['--embedding_file', str(data_dir / 'embedding/GenePT_gene_protein_embedding_model_3_text.pickle.'),
                  '--embedding_file2', str(data_dir / 'embedding/additional_genePT_embeddings.pkl')]
    filtering = ['--gene_universe', str(data_dir / 'common_gene_universe.csv'),
                 '--dropped_perts', str(data_dir / 'split1_metrics/dropped_test_perts.json')]
    if model == 'MV':
        script = 'majority_vote/majority_DE_DOC_file.py' if task == 'within' else 'majority_vote/majority_transfer_full.py'
        arguments = ['--de_doc_file', target, '--dataset_name', ds] if task == 'within' else [
            '--de_doc_file_train', *sources, '--de_doc_file_test', target,
            '--dataset_name_train', *source_names, '--dataset_name_test', ds, *filtering]
    elif model.startswith('KNN'):
        k = model[3:]
        script = 'KNN_vote/knn_classifier.py' if task == 'within' else 'KNN_vote/knn_classifier_transfer.py'
        arguments = ['--de_doc_file', target, '--dataset_name', f'{ds}_GenePT_k{k}', '--skip_cv'] if task == 'within' else [
            '--train_de_doc_file', *sources, '--test_de_doc_file', target,
            '--train_dataset_name', *source_names, '--test_dataset_name', ds, *filtering]
        arguments += [*embeddings, '--embedding_mode', 'genept', '--k', k, '--weights', 'distance', '--random_seed', '305']
    else:
        script = 'logistic_reg/logistic_reg.py'
        arguments = ['--de_doc_file', target, '--dataset_name', f'{ds}_logreg'] if task == 'within' else [
            '--train_de_doc_files', ','.join(sources), '--test_de_doc_file', target,
            '--dataset_name_test', ds, '--dataset_name', f'{ds}_logreg_transfer', *filtering]
        arguments += [*embeddings, '--Cs', '0.01', '--max_iter', '2000', '--random_seed', '305']
    return [sys.executable, '-u', str(REPO / script), *arguments,
            '--label_column', LABEL_COLUMNS[definition], '--output_dir', output]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--definition', choices=NEW_DEFINITIONS, required=True)
    parser.add_argument('--model', choices=NONDL, required=True)
    parser.add_argument('--task', choices=['within', 'cross'], required=True)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    cmd = command(args.definition, args.model, args.task, args.dataset, args.data_dir)
    if args.dry_run:
        print(json.dumps(cmd, indent=2))
        return
    subprocess.run(cmd, cwd=REPO, check=True)
    metrics = native_metric_path(args.definition, args.model, args.task, args.dataset, args.data_dir)
    prediction_path = metrics.with_name(metrics.name.replace('_metrics_combined.csv', '_predictions_combined.csv'))
    predicted = pl.scan_csv(prediction_path).select('pert', 'gene', 'label').collect()
    truth = truth_table(args.definition, args.dataset, args.task, args.data_dir)
    aligned = paired_predictions(predicted, truth)
    if not (aligned['label_true'] == aligned['label']).all():
        raise ValueError('Saved classifier truth labels do not match the requested DE definition')
    (metrics.parent / f'{args.dataset}_cohort.json').write_text(json.dumps(dict(
        model=args.model, task=args.task, dataset=args.dataset, definition=args.definition,
        n_pairs=truth.height, n_genes=truth['gene'].n_unique(), n_perturbations=truth['pert'].n_unique(),
        pair_universe_signature=cohort_signature(truth),
        exact_pair_coverage=True, prediction_source=str(prediction_path), metrics_source=str(metrics),
        training='own train split' if args.task == 'within' else 'other three lines train+test splits; exclude source calibration',
        command=cmd), indent=2) + '\n')


if __name__ == '__main__':
    main()
