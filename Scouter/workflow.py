from pathlib import Path
import json

import anndata as ad
import pandas as pd

DATASETS = ['k562', 'rpe1', 'hepg2', 'jurkat']
CSV_NAMES = dict(zip(DATASETS, ['K562', 'RPE1', 'HepG2', 'Jurkat']))


def output_dir(split, test_run=False, parent=None):
    parent = Path(parent) if parent else Path(__file__).resolve().parent
    root = parent / f'result_{split}'
    return root / 'testrun' if test_run else root


def read_partitions(path, test_run=False):
    df = pd.read_csv(path, usecols=['pert', 'split_calib'])
    if df.groupby('pert')['split_calib'].nunique().max() != 1:
        raise ValueError('A perturbation belongs to multiple benchmark splits')
    partitions = {name: df.loc[df.split_calib == name, 'pert'].unique().tolist()
                  for name in ['train', 'calibration', 'test']}
    if test_run:
        partitions = {name: values[:10 if name == 'train' else 5]
                      for name, values in partitions.items()}
    return partitions


def prepare_splits(adata, embeddings, partitions):
    from ModifiedScouter_TranScouter.scouter import ScouterData
    allowed = sum(partitions.values(), []) + ['ctrl']
    selected = adata[adata.obs.gene.isin(allowed)]
    data = ScouterData(adata=selected, embd=embeddings, key_label='gene', key_var_genename='gene_name')
    data.setup_ad('embd_index')
    data.split_Train_Val_Test(seed=1, val_ratio=.2,
                             test_conds=partitions['test'] + partitions['calibration'])
    actual = {name: set(getattr(data, name + '_adata').obs.gene.astype(str)) - {'ctrl'}
              for name in ['train', 'val', 'test']}
    available = set(data.adata.obs.gene.astype(str)) - {'ctrl'}
    expected_train = set(partitions['train']) & available
    expected_test = (set(partitions['calibration']) | set(partitions['test'])) & available
    assert actual['train'].isdisjoint(actual['val'])
    assert actual['train'] | actual['val'] == expected_train
    assert actual['test'] == expected_test
    assert expected_train.isdisjoint(expected_test)
    return data, actual


def combine_expression(calibration, test):
    combined = ad.concat([calibration, test[test.obs.gene != 'ctrl']], join='inner')
    combined.obs_names_make_unique()
    return combined


def write_split_report(path, dataset, split, partitions, actual):
    report = dict(dataset=dataset, split=split, internal_validation_ratio=.2,
                  split_seed=1, requested=partitions,
                  actual={name: sorted(values) for name, values in actual.items()})
    Path(path).write_text(json.dumps(report, indent=2) + '\n')
