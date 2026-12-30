#!/usr/bin/env python3
"""Compares methods of aggregating slide-level predictions into a case-level prediction."""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analysis import CLASSES, PCOLS, assign_panel, panel_correct, macro_f1, load_dumps, seeds_of

FAMILY_LABEL = {'hoptimus0_multiseed': 'HATS 1.0 cohort (selected slides)', 'hoptimus0_hats2': 'HATS 2.0 cohort (all H&E slides)'}
STRATEGIES = ['mean', 'max', 'majority', 'H-softmax', 'Hn-softmax', 'conf-softmax', 'Hn-linear', 'conf-linear']
STRATA = [(1, 1, '1'), (2, 2, '2'), (3, 4, '3-4'), (5, 10 ** 9, '5+')]


def log(*a):
    print(*a, flush=True)


def fmt_p(p):
    return '' if not np.isfinite(p) else (f'{p:.3f}' if p >= 0.001 else f'{p:.1e}')


def softmax_within(d, col):
    def sm(x):
        z = np.exp(x - x.max())
        return z / z.sum()
    return d.groupby('case_id')[col].transform(sm)


def aggregate(d):
    """d: one slide table. -> DataFrame indexed by case_id: true, n_slides, pred_<strategy>, panel_<strategy>."""
    d = d.copy()
    d['case_id'] = d['case_id'].astype(str)
    d.loc[d['case_id'].isin(['', 'nan']), 'case_id'] = d.loc[d['case_id'].isin(['', 'nan']), 'slide_name']
    d['entropy'] = d['entropy'].astype(float)
    d['entropy_norm'] = d['entropy_norm'].astype(float).fillna(d['entropy_norm'].astype(float).median())
    d['conf'] = d['conf'].astype(float)
    g = d.groupby('case_id')
    out = pd.DataFrame({'true': g['true'].first(), 'n_slides': g.size()})
    if 'cohort_group' in d:
        out['group'] = g['cohort_group'].agg(lambda x: x.iloc[0] if x.nunique() == 1 else 'mixed')
    P_mean = g[PCOLS].mean()
    weights = {
        'H-softmax': softmax_within(d.assign(s=1.0 / (d['entropy'] + 0.1)), 's'),
        'Hn-softmax': softmax_within(d.assign(s=1.0 / (d['entropy_norm'] + 0.1)), 's'),
        'conf-softmax': softmax_within(d.assign(s=d['conf']), 's'),
        'Hn-linear': d.assign(s=(1.0 - d['entropy_norm']).clip(lower=1e-6)).groupby('case_id')['s'].transform(lambda x: x / x.sum()),
        'conf-linear': d.assign(s=d['conf']).groupby('case_id')['s'].transform(lambda x: x / x.sum()),
    }
    vectors = {'mean': P_mean}
    for name, w in weights.items():
        vectors[name] = d.assign(**{c: d[c] * w.values for c in PCOLS}).groupby('case_id')[PCOLS].sum()
    for name, V in vectors.items():
        V = V.loc[out.index]
        out[f'pred_{name}'] = [CLASSES[i] for i in V.values.argmax(1)]
        out[f'panel_{name}'] = [assign_panel(p) for p in V.values]
    top = d.loc[g['conf'].idxmax()].set_index('case_id').loc[out.index]
    out['pred_max'] = top['pred'].values
    out['panel_max'] = [assign_panel(p) for p in top[PCOLS].values]
    def vote(x):
        vc = x.value_counts()
        return vc.index[0] if len(vc) == 1 or vc.iloc[0] > vc.iloc[1] else None
    mv = g['pred'].agg(vote).loc[out.index]
    out['pred_majority'] = np.where(mv.isna(), out['pred_mean'], mv)
    out['panel_majority'] = out['panel_mean']
    for c, v in mv.dropna().items():
        out.loc[c, 'panel_majority'] = assign_panel(d.loc[(d.case_id == c) & (d.pred == v), PCOLS].mean().values)
    return out


def score(C, name):
    t, p = C['true'].values, C[f'pred_{name}'].values
    return dict(acc=float((t == p).mean()), f1=float(macro_f1(t, p)),
                panel=float(np.mean([panel_correct(a, b) for a, b in zip(t, C[f'panel_{name}'].values)])))


def wilcoxon_p(x):
    from scipy.stats import wilcoxon
    x = np.asarray(x, float)
    if len(x) < 2 or np.allclose(x, 0):
        return float('nan')
    try:
        return float(wilcoxon(x, zero_method='wilcox', mode='exact').pvalue)
    except Exception:
        return float(wilcoxon(x).pvalue)


def cohort_groups(master_path, col, old_label):
    """-> dict slide stem -> 'old' | 'new' from the combined master (blank cohort = old, as in score_test_by_scanner)."""
    m = pd.read_csv(master_path, dtype=str).drop_duplicates('slide_name')
    raw = m[col].fillna('').astype(str).str.strip()
    grp = np.where(raw.isin(['', 'nan', old_label]), 'old', 'new')
    log(f'cohort groups from {os.path.basename(master_path)} [{col}]: ' +
        ', '.join(f'{v or "(blank)"} -> {g}: {n}' for (v, g), n in pd.Series(list(zip(raw, grp))).value_counts().items()))
    return dict(zip(m['slide_name'].map(lambda s: os.path.splitext(os.path.basename(str(s)))[0]), grp))


def run_family(tabs, fam, split, out, gmap=None):
    """-> list of (key, diffs, rows, srows): the whole family, then (with a cohort map that splits it) new-only and old-only."""
    seeds = seeds_of(tabs, fam, split)
    per = {}
    for s in seeds:
        d = tabs[(fam, s, split)]
        if gmap is not None:
            d = d.assign(cohort_group=d['slide_name'].map(lambda x: gmap.get(os.path.splitext(os.path.basename(str(x)))[0], 'unknown')))
        per[s] = aggregate(d)
    blocks = [(fam, FAMILY_LABEL.get(fam, fam), per)]
    if gmap is not None:
        counts = pd.concat([C['group'] for C in per.values()]).value_counts()
        log(f'\n== {FAMILY_LABEL.get(fam, fam)}: case-evaluations by cohort group over {len(seeds)} seeds: {counts.to_dict()}')
        if {'new', 'old'} <= set(counts.index):
            for grp, lab in (('new', 'new-pull cases only (all H&E slides)'), ('old', 'old-cohort cases only (selected slides)')):
                key = f'{fam}_{grp}'
                FAMILY_LABEL[key] = f'{FAMILY_LABEL.get(fam, fam).split(" (")[0]}: {lab}'
                blocks.append((key, FAMILY_LABEL[key], {s: C[C['group'] == grp] for s, C in per.items()}))
    return [(key, *report(sub, key, label, split, out)) for key, label, sub in blocks]


def report(per, fam, label, split, out):
    seeds = [s for s, C in per.items() if len(C)]
    per = {s: per[s] for s in seeds}
    log(f'\n== {label}: {len(seeds)} seeds, split {split}')
    n_cases = [len(C) for C in per.values()]; n_multi = [int((C.n_slides > 1).sum()) for C in per.values()]
    spc = pd.concat([C.n_slides for C in per.values()])
    log(f'  cases per seed {np.mean(n_cases):.0f} (multi-slide {np.mean(n_multi):.0f}, {100 * np.mean(n_multi) / np.mean(n_cases):.0f}%); '
        f'slides per case median {spc.median():.0f} (IQR {spc.quantile(.25):.0f}-{spc.quantile(.75):.0f}), max {spc.max()}')
    rows, diffs = [], {}
    for subset, label in (('all', 'all cases'), ('multi', 'multi-slide cases')):
        S = {name: [score(C if subset == 'all' else C[C.n_slides > 1], name) for C in per.values()] for name in STRATEGIES}
        log(f'  -- {label}')
        log(f'  {"strategy":13s} {"case acc":>16s} {"macro-F1":>16s} {"panel":>16s} {"d acc vs mean":>16s} {"p":>8s}')
        for name in STRATEGIES:
            acc = np.array([r['acc'] for r in S[name]]); f1 = np.array([r['f1'] for r in S[name]]); pan = np.array([r['panel'] for r in S[name]])
            dacc = acc - np.array([r['acc'] for r in S['mean']])
            p = wilcoxon_p(dacc) if name != 'mean' else float('nan')
            log(f'  {name:13s} {100 * acc.mean():7.2f} +- {100 * acc.std(ddof=1):5.2f} {f1.mean():8.3f} +- {f1.std(ddof=1):5.3f} '
                f'{100 * pan.mean():7.2f} +- {100 * pan.std(ddof=1):5.2f} {100 * dacc.mean():+8.2f} +- {100 * dacc.std(ddof=1):5.2f} {fmt_p(p) if name != "mean" else "":>8s}')
            rows.append(dict(subset=label, strategy=name, n_seeds=len(seeds), case_acc=f'{100 * acc.mean():.2f} ± {100 * acc.std(ddof=1):.2f}',
                             macro_f1=f'{f1.mean():.3f} ± {f1.std(ddof=1):.3f}', panel_acc=f'{100 * pan.mean():.2f} ± {100 * pan.std(ddof=1):.2f}',
                             dacc_vs_mean=f'{100 * dacc.mean():+.2f} ± {100 * dacc.std(ddof=1):.2f}' if name != 'mean' else '',
                             p_wilcoxon=fmt_p(p) if name != 'mean' else ''))
            diffs[(subset, name)] = dacc
    pd.DataFrame(rows).to_csv(os.path.join(out, f'aggregation_v2_{fam}.txt'), sep='\t', index=False)
    srows = []
    log('  -- case accuracy by slides per case (mean +- SD over seeds)')
    for lo, hi, lab in STRATA:
        sub = {s: C[(C.n_slides >= lo) & (C.n_slides <= hi)] for s, C in per.items()}
        n = np.mean([len(c) for c in sub.values()])
        if n == 0:
            continue
        line = {'slides per case': lab, 'cases per seed': f'{n:.0f}'}
        for name in STRATEGIES:
            a = np.array([(c['true'] == c[f'pred_{name}']).mean() for c in sub.values() if len(c)])
            line[name] = f'{100 * a.mean():.1f} ± {100 * a.std(ddof=1):.1f}' if len(a) > 1 else f'{100 * a.mean():.1f}'
        srows.append(line)
        log('  ' + ' | '.join(f'{k} {v}' for k, v in line.items()))
    pd.DataFrame(srows).to_csv(os.path.join(out, f'aggregation_v2_strata_{fam}.txt'), sep='\t', index=False)
    return diffs, rows, srows


def figure(all_diffs, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                         'legend.fontsize': 7, 'legend.frameon': False, 'pdf.fonttype': 42,
                         'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                         'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05})
    fams = list(all_diffs)
    fig, axes = plt.subplots(1, len(fams), figsize=(3.4 * len(fams), 2.6), sharey=True, squeeze=False)
    names = [n for n in STRATEGIES if n != 'mean']
    y = np.arange(len(names))[::-1]
    for ax, fam in zip(axes[0], fams):
        ax.axvline(0, color='#7f7f7f', lw=0.8, ls='--')
        for subset, col, mk, off, lab in (('all', '#0072B2', 'D', 0.15, 'all cases'), ('multi', '#D55E00', 'o', -0.15, 'multi-slide cases')):
            mu = [100 * all_diffs[fam][(subset, n)].mean() for n in names]
            sd = [100 * all_diffs[fam][(subset, n)].std(ddof=1) for n in names]
            ax.errorbar(mu, y + off, xerr=sd, fmt=mk, color=col, ms=4, lw=0, elinewidth=0.8, capsize=2, label=lab)
        ax.set_yticks(y); ax.set_yticklabels(names); ax.set_title(FAMILY_LABEL.get(fam, fam), fontsize=8)
        ax.set_xlabel('Case accuracy minus mean pooling (points)')
    axes[0][0].legend(loc='lower left')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'aggregation_v2.{ext}'))
    plt.close(fig)
    log(f'  wrote aggregation_v2.png/.pdf')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dumps', required=True)
    ap.add_argument('--families', default='hoptimus0_multiseed,hoptimus0_hats2')
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', required=True)
    ap.add_argument('--pred-ext', default='.csv')
    ap.add_argument('--master', default=None, help='combined master with slide_name and a cohort column: adds new-pull-only '
                    'and old-cohort-only blocks for every family whose test cases span both (outputs aggregation_v2_<family>_new/_old)')
    ap.add_argument('--cohort-col', default='cohort')
    ap.add_argument('--old-label', default='old')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    tabs = load_dumps(a.dumps, a.pred_ext)
    gmap = cohort_groups(a.master, a.cohort_col, a.old_label) if a.master else None
    all_diffs, summary = {}, {}
    for fam in [f.strip() for f in a.families.split(',') if f.strip()]:
        if not seeds_of(tabs, fam, a.split):
            log(f'\n== {fam}: no {a.split} dumps under {a.dumps}'); continue
        for key, diffs, rows, srows in run_family(tabs, fam, a.split, a.out, gmap):
            all_diffs[key] = diffs
            summary[key] = dict(table=rows, strata=srows)
    if all_diffs:
        figure(all_diffs, a.out)
    json.dump(summary, open(os.path.join(a.out, 'aggregation_v2.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
