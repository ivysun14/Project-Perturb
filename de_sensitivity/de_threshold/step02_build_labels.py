"""Append threshold labels with pandas and validate values before atomic replacement.

Chunked reads limit RAM use. Existing values, column order, and row order are checked
exactly after float64 round-trip parsing; CSV text formatting may change. If the
columns already exist, validate them without rewriting. Tests live in this script.
"""
import argparse
import csv
from itertools import zip_longest
import json
import os
from pathlib import Path
import signal
import stat
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from threshold_common import DATA, ROOT, DATASETS, DEFINITIONS, LABEL_COLUMNS, NEW_DEFINITIONS, labels, original_path

NEW_COLUMNS = [LABEL_COLUMNS[name] for name in NEW_DEFINITIONS]
CHUNK_SIZE = 200_000


def columns(path):
    with path.open(newline='', encoding='utf-8') as handle:
        names = next(csv.reader(handle))
    if len(names) != len(set(names)):
        raise ValueError('Duplicate CSV column names')
    return names


def read_chunks(path):
    names = columns(path)
    types = {name: str for name in names}
    types.update({name: 'float64' for name in ['p_value', 'logFC', 'log2FC'] if name in names})
    types.update({name: 'int8' for name in ['label', *NEW_COLUMNS] if name in names})
    return pd.read_csv(path, dtype=types, keep_default_na=False,
                       float_precision='round_trip', chunksize=CHUNK_SIZE)


def validate(path, reference=None):
    """Check every existing value against the source, plus every new label against its rule."""
    names = columns(path)
    old_names = columns(reference) if reference is not None else names[:-3]
    if names != old_names + NEW_COLUMNS:
        raise ValueError('Only the three label columns may be appended, in the specified order')
    counts = np.zeros((3, 3), dtype=np.int64)
    rows = 0
    with read_chunks(path) as output:
        if reference is None:
            pairs = ((None, frame) for frame in output)
            original = None
        else:
            original = read_chunks(reference)
            pairs = zip_longest(original, output)
        try:
            for before, after in pairs:
                if after is None or (reference is not None and before is None):
                    raise ValueError('Row count changed')
                if before is not None:
                    pd.testing.assert_frame_equal(before, after[old_names], check_exact=True)
                for index, definition in enumerate(NEW_DEFINITIONS):
                    rule = DEFINITIONS[definition]
                    expected = labels(after.p_value, after.log2FC, rule.alpha, rule.minimum_fc)
                    np.testing.assert_array_equal(after[LABEL_COLUMNS[definition]].to_numpy(), expected)
                    counts[index] += np.bincount(expected, minlength=3)
                rows += len(after)
        finally:
            if original is not None:
                original.close()
    if not rows:
        raise ValueError('CSV has no data rows')
    return dict(n_rows=rows, original_columns=old_names, appended_columns=NEW_COLUMNS,
                original_values_preserved=True, column_order_preserved=True, row_order_preserved=True,
                comparison='exact parsed values; float64 round_trip; CSV formatting may change',
                class_counts={name: dict(zip(['non_de', 'up', 'down'], map(int, values)))
                              for name, values in zip(NEW_COLUMNS, counts)})


def build(dataset, data_dir=DATA, check_only=False):
    source = original_path(dataset, data_dir).resolve(strict=True)
    before = source.stat()
    present = [name in columns(source) for name in NEW_COLUMNS]
    if any(present):
        if not all(present):
            raise ValueError('Only some threshold columns exist; refusing to overwrite the source')
        return dict(source=str(source), **validate(source), already_present=True, unchanged=True)
    if check_only:
        raise ValueError('Threshold columns have not been appended')
    descriptor, temporary = tempfile.mkstemp(prefix='.' + source.name + '.append_labels.', suffix='.tmp', dir=source.parent)
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        first = True
        with read_chunks(source) as chunks:
            for frame in chunks:
                for definition in NEW_DEFINITIONS:
                    rule = DEFINITIONS[definition]
                    frame[LABEL_COLUMNS[definition]] = labels(frame.p_value, frame.log2FC, rule.alpha, rule.minimum_fc)
                frame.to_csv(temporary, mode='w' if first else 'a', header=first,
                             index=False, float_format='%.17g')
                first = False
        report = validate(temporary, reference=source)
        current = source.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (current.st_ino, current.st_size, current.st_mtime_ns):
            raise ValueError('Source changed before replacement')
        os.chmod(temporary, stat.S_IMODE(before.st_mode))
        os.replace(temporary, source)
        return dict(source=str(source), **report, atomic_replacement=True, unchanged=False)
    finally:
        temporary.unlink(missing_ok=True)


class PreservationTests(unittest.TestCase):
    """Temporary fixtures; running these never modifies the project datasets."""
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = original_path('k562', self.root)
        self.source.parent.mkdir(parents=True)
        self.frame = pd.DataFrame({'pert': ['001', 'NA', 'A,quoted', 'B', 'C'],
            'gene': ['g', 'quoted"gene', 'multi\nline', 'g', 'g'], 'label': [0] * 5,
            'p_value': [0.05, 0.049, 0.099, 0.1, np.nextafter(0.05, 0)],
            'logFC': [0.12345678901234567] * 5, 'log2FC': [-0.25, 0.25, -0.3, 0.5, 0.24999999999999997],
            'split': ['train', 'test', 'test', 'train', 'test'],
            'split_calib': ['train', 'calibration', 'test', 'train', 'test'], 'split_80': ['train'] * 5})
        self.frame.to_csv(self.source, index=False, float_format='%.17g')

    def test_round_trip_preserves_all_values_identifiers_order_and_permissions(self):
        self.source.chmod(0o640)
        original = pd.concat(read_chunks(self.source), ignore_index=True)
        with patch(__name__ + '.CHUNK_SIZE', 2):
            report = build('k562', self.root)
        result = pd.concat(read_chunks(self.source), ignore_index=True)
        pd.testing.assert_frame_equal(original, result[original.columns], check_exact=True)
        self.assertEqual(result.columns.to_list(), original.columns.to_list() + NEW_COLUMNS)
        self.assertEqual(stat.S_IMODE(self.source.stat().st_mode), 0o640)
        self.assertEqual(report['n_rows'], 5)
        np.testing.assert_array_equal(result['label_padj_0_05'], [0, 1, 0, 0, 1])
        np.testing.assert_array_equal(result['label_padj_0_10'], [2, 1, 2, 0, 1])
        np.testing.assert_array_equal(result['label_padj_0_05_lfc_0_25'], [0, 1, 0, 0, 0])

    def test_existing_columns_are_checked_without_rewriting(self):
        build('k562', self.root)
        contents, timestamp = self.source.read_bytes(), self.source.stat().st_mtime_ns
        result = build('k562', self.root)
        self.assertTrue(result['unchanged'])
        self.assertEqual(self.source.read_bytes(), contents)
        self.assertEqual(self.source.stat().st_mtime_ns, timestamp)
        changed = pd.concat(read_chunks(self.source), ignore_index=True)
        changed.loc[0, NEW_COLUMNS[0]] = 1
        changed.to_csv(self.source, index=False, float_format='%.17g')
        with self.assertRaises(AssertionError):
            build('k562', self.root)

    def test_changed_old_values_are_rejected(self):
        original = self.root / 'reference.csv'
        original.write_bytes(self.source.read_bytes())
        build('k562', self.root)
        changed = pd.concat(read_chunks(self.source), ignore_index=True)
        changed.loc[0, 'logFC'] += 0.01
        changed.to_csv(self.source, index=False, float_format='%.17g')
        with self.assertRaises(AssertionError):
            validate(self.source, reference=original)

    def test_failed_checks_preserve_source_and_remove_temporary_file(self):
        contents = self.source.read_bytes()
        with patch(__name__ + '.validate', side_effect=AssertionError('fixture validation failure')):
            with self.assertRaises(AssertionError):
                build('k562', self.root)
        self.assertEqual(self.source.read_bytes(), contents)
        self.assertFalse(list(self.source.parent.glob('.*.append_labels.*.tmp')))

    def test_partial_columns_and_check_only_missing_columns_fail_without_writing(self):
        contents = self.source.read_bytes()
        with self.assertRaises(ValueError):
            build('k562', self.root, check_only=True)
        self.assertEqual(self.source.read_bytes(), contents)
        self.frame[NEW_COLUMNS[0]] = 0
        self.frame.to_csv(self.source, index=False)
        with self.assertRaisesRegex(ValueError, 'Only some'):
            build('k562', self.root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--check-only', action='store_true', help='Validate existing columns without writing the CSV')
    parser.add_argument('--self-test', action='store_true', help='Run the embedded preservation tests on temporary fixtures')
    args = parser.parse_args()
    if args.self_test:
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PreservationTests))
        raise SystemExit(0 if result.wasSuccessful() else 1)
    if args.dataset is None:
        parser.error('--dataset is required unless --self-test is selected')
    def interrupted(signum, frame):
        raise InterruptedError('Interrupted before completion')
    signal.signal(signal.SIGTERM, interrupted)
    report = build(args.dataset, args.data_dir, args.check_only)
    summary = ROOT / 'results/definition_summary.csv'
    if args.data_dir.resolve() == DATA.resolve() and summary.exists():
        expected = pd.read_csv(summary)
        for definition in NEW_DEFINITIONS:
            row = expected[(expected.dataset == args.dataset) & (expected.definition == definition)].iloc[0]
            wanted = {name: int(row['n_' + name]) for name in ['non_de', 'up', 'down']}
            if report['class_counts'][LABEL_COLUMNS[definition]] != wanted or report['n_rows'] != int(row.n_pairs):
                raise ValueError('Label counts differ from the preliminary analysis')
        report['labels_match_preliminary_analysis'] = True
    report['all_checks_passed'] = True
    destination = ROOT / 'results' / f'{args.dataset}_label_columns_check.json'
    destination.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
