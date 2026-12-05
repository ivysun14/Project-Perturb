"""Read one active label column while excluding unused threshold-label columns."""
import pandas as pd


def read_de_csv(path, label_column='label'):
    columns = pd.read_csv(path, nrows=0).columns.tolist()
    if label_column not in columns:
        raise ValueError(f'Missing label column {label_column!r} in {path}; prepare the requested labels first')
    active = [column for column in columns if (column != 'label' and not column.startswith('label_padj_'))
              or column == label_column]
    frame = pd.read_csv(path, usecols=active)
    if label_column != 'label':
        selected = frame.pop(label_column)
        position = columns.index('label') if 'label' in columns else 2
        frame.insert(min(position, len(frame.columns)), 'label', selected)
    return frame
