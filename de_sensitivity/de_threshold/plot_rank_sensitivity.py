"""Rank trajectories and absolute scores from saved split1 summary metrics only."""
from pathlib import Path
import hashlib
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / '.claude/skills/paper-plot/scripts'))
from paper_style import set_style, save_figure
from plotting_scripts.viz_config import COLORS, DISPLAY_NAME, DS_ORDER, DS_DISPLAY
from threshold_common import DATA, DEFINITIONS
from step05_collect_and_rank import RANK_METRICS

FIG = ROOT / 'figures/rank_sensitivity'
TABLE = ROOT / 'results/rank_sensitivity'
DEFS = list(DEFINITIONS)
LABELS = ['Original\n0.01', '0.05', '0.10', '0.05 +\n|log₂FC| ≥ 0.25']
PLOTS = {'f1_macro': 'Macro-F1', 'f1_class_1': 'Upregulated F1',
         'f1_class_2': 'Downregulated F1', 'pr_auc_de': 'DE average precision', 'auroc_de': 'DE AUROC'}
SOURCES = [DATA / 'de_sensitivity/metrics_de_threshold.csv',
           DATA / 'split1_metrics/metrics_nonDL_split1.csv',
           DATA / 'split1_metrics/metrics_DL_split1_modified.csv']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(path):
    df = pd.read_csv(path, float_precision='round_trip')
    if 'calibration' not in df:
        df = df.assign(calibration='none')
    selected = df.split.eq('combined') & df.calibration.fillna('none').eq('none')
    selected &= df.task.eq('within') | df.STATE_eval_set.astype(str).str.lower().eq('true')
    return df[selected].copy()


def load():
    alt, nondl, dl = [select(p) for p in SOURCES]
    baseline = pd.concat([nondl, dl], ignore_index=True).assign(de_definition='baseline')
    baseline['model'] = baseline.model.replace({'STATE': 'STATE_zero_shot'})
    alt['model'] = alt.model.replace({'STATE': 'STATE_zero_shot'})
    alt = alt[alt.de_definition.isin(DEFS[1:])]
    rosters = {}
    for task in ['within', 'cross']:
        sets = [set(alt.loc[alt.task.eq(task) & alt.de_definition.eq(d), 'model']) for d in DEFS[1:]]
        if not sets[0] or any(s != sets[0] for s in sets):
            raise ValueError(f'Model roster differs across alternative definitions: {task}')
        rosters[task] = sorted(sets[0], key=lambda m: list(COLORS).index('STATE' if m == 'STATE_zero_shot' else m))
    df = pd.concat([baseline, alt], ignore_index=True)
    df = df[df.apply(lambda r: r.model in rosters[r.task], axis=1)]
    keys = ['task', 'dataset', 'model', 'de_definition']
    if df.duplicated(keys).any():
        raise ValueError('Duplicate model/dataset/definition rows')
    expected = {(t, ds, m, d) for t, models in rosters.items() for ds in DS_ORDER for m in models for d in DEFS}
    if set(df[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError('Incomplete matched model/dataset/definition grid')
    return df, rosters


def color(model):
    return COLORS['STATE' if model == 'STATE_zero_shot' else model]


def display(model):
    return 'STATE' if model == 'STATE_zero_shot' else DISPLAY_NAME[model]


def tables(frame, rosters):
    scores, correlations = [], []
    for task, models in rosters.items():
        for ds in DS_ORDER:
            group = frame[frame.task.eq(task) & frame.dataset.eq(ds)]
            for metric in RANK_METRICS:
                matrix = group.pivot(index='model', columns='de_definition', values=metric).reindex(index=models, columns=DEFS)
                matrix = matrix.apply(pd.to_numeric, errors='coerce')
                valid = np.isfinite(matrix).all(axis=1)
                # A fixed metric-specific roster prevents apparent rank shifts from missing competitors.
                ranks = matrix.loc[valid].rank(ascending=False, method='average')
                for model in models:
                    for d in DEFS:
                        scores.append(dict(task=task, dataset=ds, model=model, metric=metric, de_definition=d,
                            value=matrix.loc[model, d], rank=ranks.loc[model, d] if valid[model] else np.nan,
                            eligible_all_definitions=bool(valid[model])))
                for d in DEFS[1:]:
                    status = 'ok' if valid.sum() >= 2 else 'fewer_than_two_models'
                    if status == 'ok' and (ranks.baseline.nunique() < 2 or ranks[d].nunique() < 2):
                        status = 'all_models_tied'
                    result = kendalltau(ranks.baseline, ranks[d], variant='b') if status == 'ok' else None
                    correlations.append(dict(task=task, dataset=ds, metric=metric, de_definition=d,
                        n_models=int(valid.sum()), models='|'.join(matrix.index[valid]),
                        excluded_models='|'.join(matrix.index[~valid]), status=status,
                        kendall_tau_b=result.statistic if result else np.nan,
                        p_value=result.pvalue if result else np.nan))
    return pd.DataFrame(scores), pd.DataFrame(correlations)


def export(fig, name, panels):
    for legend in fig.legends:
        for label in legend.get_texts() + [legend.get_title()]:
            label.set_fontweight('bold')
    save_figure(fig, str(FIG / f'{name}.pdf'), notes={
        'DATA': 'Original split1: metrics_nonDL_split1.csv and metrics_DL_split1_modified.csv; alternatives: '
        'de_sensitivity/metrics_de_threshold.csv. Combined calibration+test, calibration=none. Cross: STATE_eval_set=True '
        '(common genes and split1 dropped perturbations). Input summary files are read only.',
        'PANELS': panels,
        'DEFINITIONS': 'BH-adjusted p<0.01 (original), p<0.05, p<0.10, p<0.05 and |log2FC|>=0.25. '
        'Non-DL models were retrained; DL saved predictions were relabeled without retraining.',
        'INTERPRETATION': 'Horizontal rank trajectories indicate stable ordering; crossings indicate reversals. '
        'Average ranks handle ties, which can overlap. Absolute scores show whether rank shifts involve small differences. '
        'Average precision also depends on DE prevalence. These comparisons do not estimate repeated-subsampling or seed uncertainty.'})
    plt.close(fig)


def plots(scores, rosters):
    for metric, title in PLOTS.items():
        fig, axes = plt.subplots(2, 4, figsize=(32, 16))
        for row, (task, models) in enumerate(rosters.items()):
            for col, ds in enumerate(DS_ORDER):
                ax = axes[row, col]
                sub = scores[scores.task.eq(task) & scores.dataset.eq(ds) & scores.metric.eq(metric)]
                for i, model in enumerate(models):
                    vals = sub[sub.model.eq(model)].set_index('de_definition').reindex(DEFS)['rank']
                    ax.plot(range(4), vals, color=color(model), marker='o', lw=2.5, ms=10,
                            linestyle='-')
                n = sub.loc[sub.eligible_all_definitions, 'model'].nunique()
                ax.set(xticks=range(4), xticklabels=LABELS, yticks=range(1, n + 1), ylim=(n + .4, .6),
                       ylabel='Model rank (1 = best)', xlabel='DE definition')
                if row == 0:
                    ax.set_title(DS_DISPLAY[ds])
                ax.grid(axis='y', alpha=.25)
                ax.spines[['top', 'right']].set_visible(False)
        models = list(dict.fromkeys(m for models in rosters.values() for m in models))
        handles = [Patch(facecolor=color(m), edgecolor='black', linewidth=.5,
                         label=display(m)) for m in models]
        fig.legend(handles=handles, loc='lower center', ncol=len(models), frameon=False,
                   handlelength=1.2, handleheight=.8, columnspacing=1.0, handletextpad=.4)
        fig.suptitle(f'Model Rank Sensitivity: {title}')
        fig.text(.05, .945, '(A) Within-Cell-Line', fontsize=22, fontweight='bold')
        fig.text(.05, .505, '(B) Cross-Cell-Line', fontsize=22, fontweight='bold')
        fig.subplots_adjust(left=.05, right=.99, top=.92, bottom=.15, hspace=.45, wspace=.3)
        export(fig, f'ranks_{metric}', 'Rows: within/cross; columns: K562, RPE1, HepG2, Jurkat. '
               'Categorical x-axis gives DE definitions; y-axis gives descending score rank, 1 best. Colors identify models.')
        for task, roster in rosters.items():
            fig, axes = plt.subplots(1, 4, figsize=(32, max(8, len(roster) * .75)))
            for ax, ds in zip(axes, DS_ORDER):
                sub = scores[scores.task.eq(task) & scores.dataset.eq(ds) & scores.metric.eq(metric)]
                # Baseline ordering makes changes in absolute performance easy to follow.
                order = sub[sub.de_definition.eq('baseline')].sort_values('value', ascending=False).model
                matrix = sub.pivot(index='model', columns='de_definition', values='value').reindex(index=order, columns=DEFS)
                im = ax.imshow(matrix, vmin=0, vmax=1, cmap='Blues', aspect='auto')
                ax.set(xticks=range(4), xticklabels=LABELS, yticks=range(len(order)),
                       yticklabels=[display(m) for m in order], title=DS_DISPLAY[ds], xlabel='DE definition')
                for i in range(len(order)):
                    for j in range(4):
                        v = matrix.iloc[i, j]
                        ax.text(j, i, f'{v:.3f}', ha='center', va='center', fontsize=18,
                                color='white' if v > .55 else 'black')
            fig.suptitle(f'{task.capitalize()}-Cell-Line: {title} Scores')
            fig.subplots_adjust(left=.07, right=.94, top=.86, bottom=.20, wspace=.75)
            cax = fig.add_axes([.955, .22, .01, .62])
            fig.colorbar(im, cax=cax, label=title)
            export(fig, f'scores_{task}_{metric}', 'One panel per dataset. Rows are models ordered by original score; '
                   'columns are DE definitions. Numbers show actual metric values; shared color scale is 0–1.')


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TABLE.mkdir(parents=True, exist_ok=True)
    before = {str(p): digest(p) for p in SOURCES}
    frame, rosters = load()
    scores, tau = tables(frame, rosters)
    frame.to_csv(TABLE / 'selected_metrics.csv', index=False)
    scores.to_csv(TABLE / 'scores_and_ranks.csv', index=False)
    tau.to_csv(TABLE / 'kendall_tau_b.csv', index=False)
    set_style()
    plots(scores, rosters)
    assert before == {str(p): digest(p) for p in SOURCES}, 'Source metrics changed during plotting'
    (TABLE / 'audit.json').write_text(json.dumps({'source_sha256': before, 'rosters': rosters,
        'selected_rows': len(frame), 'definitions': DEFS, 'calibration': 'none', 'split': 'combined',
        'cross_STATE_eval_set': True, 'rank_ties': 'average', 'kendall_variant': 'b'}, indent=2) + '\n')
    print(f'Validated {len(frame)} matched rows; rosters: {rosters}')
    print(tau[tau.metric.eq('f1_macro')].to_string(index=False))


if __name__ == '__main__':
    main()
