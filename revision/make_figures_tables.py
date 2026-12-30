#!/usr/bin/env python3
"""Builds supplementary tables and figures from the analysis outputs."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analysis import (CLASSES, PCOLS, HOPT_FAMILY, CV_FAMILY, assign_panel, panel_correct, cases_from_slides,
                      metrics, macro_f1, mean_sd, load_dumps, families, seeds_of, bootstrap_ci, ece)

FAMILY_LABEL = {
    'hoptimus0_multiseed': 'H-optimus-0', 'virchow2_multiseed': 'Virchow2', 'uni_v2_multiseed': 'UNI v2',
    'gigapath_multiseed': 'Prov-GigaPath', 'conch_multiseed': 'CONCH', 'musk_multiseed': 'MUSK',
    'phikon_v2_multiseed': 'Phikon v2', 'hoptimus0_virchow2_multiseed': 'H-optimus-0 + Virchow2',
    'hoptimus0_uni_v2_multiseed': 'H-optimus-0 + UNI v2',
}
SINGLE = ['hoptimus0_multiseed', 'virchow2_multiseed', 'uni_v2_multiseed', 'gigapath_multiseed', 'conch_multiseed',
          'musk_multiseed', 'phikon_v2_multiseed']
CONCAT = ['hoptimus0_virchow2_multiseed', 'hoptimus0_uni_v2_multiseed']
ARMS = {'hoptimus0_rev_masked': 'Attention mask (padding excluded)', 'hoptimus0_rev_fixed': 'Fixed patch subset',
        'hoptimus0_rev_cw_inv': 'Inverse-frequency class weights', 'hoptimus0_rev_cw_eff': 'Effective-number class weights',
        'hoptimus0_rev_sqrt': 'Square-root balanced sampling', 'hoptimus0_rev_focal': 'Focal loss (γ = 2)'}
BALANCING = ['hoptimus0_rev_cw_inv', 'hoptimus0_rev_cw_eff', 'hoptimus0_rev_sqrt', 'hoptimus0_rev_focal']
C_BLUE, C_ORANGE, C_GREEN, C_PINK, C_SKY, C_VERM, C_GREY = '#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00', '#7f7f7f'
MODEL_SPECS = [
    ('H-optimus-0', 'bioptimus/H-optimus-0', 'ViT-g/14', '224 / 112', '224', 'mean (0.707, 0.579, 0.704), SD (0.212, 0.231, 0.179)', 'CLS', 1536),
    ('Virchow2', 'paige-ai/Virchow2', 'ViT-H/14', '224 / 112', '224', 'ImageNet', 'CLS + mean patch tokens', 2560),
    ('UNI v2', 'MahmoodLab/UNI2-h', 'ViT-H/14', '224 / 112', '224', 'ImageNet', 'CLS', 1536),
    ('Prov-GigaPath', 'prov-gigapath/prov-gigapath', 'ViT-g/14', '256 / 128 (centre crop 224)', '224', 'ImageNet', 'CLS', 1536),
    ('CONCH', 'MahmoodLab/CONCH', 'ViT-B/16', '512 / 256 (resized 448)', '448', 'CONCH', 'projected image embedding', 512),
    ('MUSK', 'xiangjx/musk', 'ViT-L/16', '384 / 192', '384', 'MUSK', 'image embedding', 1024),
    ('Phikon v2', 'owkin/phikon-v2', 'ViT-L/16', '224 / 112', '224', 'ImageNet', 'CLS', 1024),
]


def log(*a):
    print(*a, flush=True)


def savefig(fig, out, name):
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    log(f'  wrote {name}.pdf/.png')


def savetab(df, out, name):
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, name + '.txt'), sep='\t', index=False)
    log(f'  wrote {name}.txt  ({len(df)} rows)')


def pm(mu, sd, nd=1, pct=True):
    f = 100 if pct else 1
    return f'{mu*f:.{nd}f} ± {sd*f:.{nd}f}'


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 8,
        'axes.titlesize': 9, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'xtick.major.size': 3, 'ytick.major.size': 3,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
        'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05,
        'axes.grid': False, 'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    return plt


def draw_bar_with_error_fill(ax, x, height, width, error, color, alpha=0.85, error_alpha_upper=0.3, error_alpha_lower=0.4):
    """Bar with a translucent +-error band and a thin capped error bar; copied from generate_attention_figure.py."""
    bar = ax.bar(x, height, width, color=color, alpha=alpha, edgecolor='none')
    if error > 0:
        ax.fill_between([x - width / 2, x + width / 2], [height, height], [height + error, height + error], color=color, alpha=error_alpha_upper, edgecolor='none')
        ax.fill_between([x - width / 2, x + width / 2], [height - error, height - error], [height, height], color=color, alpha=error_alpha_lower, edgecolor='none')
        ax.errorbar(x, height, yerr=error, fmt='none', ecolor='black', capsize=2, capthick=0.5, elinewidth=0.5, alpha=0.6)
    return bar


def per_seed_metrics(tabs, fam, split='test'):
    return {s: metrics(tabs[(fam, s, split)]) for s in seeds_of(tabs, fam, split)}


def per_class_recall(df, level):
    """Recall per class for one table; level = 'slide' or 'case' (mean pooling)."""
    d = df if level == 'slide' else cases_from_slides(df)
    return {c: float((d[d.true == c].pred == c).mean()) if (d.true == c).any() else float('nan') for c in CLASSES}


def supptab_backbones(tabs, out, numbers, rep_seed, n_boot):
    """Foundation model comparison tables."""
    fams = [f for f in SINGLE if seeds_of(tabs, f, 'test')]
    if not fams:
        log('  supptab_backbones: no backbone dumps'); return
    M = {f: per_seed_metrics(tabs, f) for f in fams + [c for c in CONCAT if seeds_of(tabs, c, 'test')]}
    order = sorted(fams, key=lambda f: -np.mean([m['slide_acc'] for m in M[f].values()]))
    numbers['backbones'] = {FAMILY_LABEL[f]: {k: [float(np.mean([m[k] for m in M[f].values()])), float(np.std([m[k] for m in M[f].values()], ddof=1) if len(M[f]) > 1 else 0)]
                                         for k in ('slide_acc', 'case_acc', 'slide_macro_f1', 'case_macro_f1', 'panel_acc')} for f in M}
    rows = []
    for f in order + [c for c in CONCAT if c in M]:
        ms = list(M[f].values())
        r = dict(model=FAMILY_LABEL[f], n_splits=len(ms))
        for k, lab in (('slide_acc', 'slide_acc'), ('slide_macro_f1', 'slide_macro_f1'), ('slide_macro_auc', 'slide_auroc'),
                       ('case_acc', 'case_acc'), ('case_macro_f1', 'case_macro_f1'), ('panel_acc', 'panel_concordance')):
            mu, sd, _ = mean_sd([m[k] for m in ms]); r[lab] = pm(mu, sd, 1, k not in ('slide_macro_f1', 'case_macro_f1', 'slide_macro_auc')) if 'acc' in k or 'panel' in k else f'{mu:.3f} ± {sd:.3f}'
        if (f, rep_seed, 'test') in tabs and n_boot and (tabs[(f, rep_seed, 'test')]['MRN'] != '').any():
            ci = bootstrap_ci(tabs[(f, rep_seed, 'test')], n_boot, np.random.RandomState(rep_seed))
            r['slide_acc_ci_rep'] = f'{100*ci["slide_acc"][0]:.1f}–{100*ci["slide_acc"][1]:.1f}'
            r['case_acc_ci_rep'] = f'{100*ci["case_acc"][0]:.1f}–{100*ci["case_acc"][1]:.1f}'
            r['case_macro_f1_ci_rep'] = f'{ci["case_macro_f1"][0]:.3f}–{ci["case_macro_f1"][1]:.3f}'
        if f != HOPT_FAMILY and HOPT_FAMILY in M:
            common = sorted(set(M[f]) & set(M[HOPT_FAMILY]))
            if len(common) > 2:
                from scipy.stats import ttest_rel
                p = ttest_rel([M[HOPT_FAMILY][s]['slide_acc'] for s in common], [M[f][s]['slide_acc'] for s in common]).pvalue
                r['p_vs_hoptimus0_paired'] = f'{p:.3f}' if p >= 0.001 else f'{p:.1e}'
        rows.append(r)
    savetab(pd.DataFrame(rows), out, 'supptab_backbones')
    rows = []
    for f in order + [c for c in CONCAT if c in M]:
        rec = per_class_recall(pd.concat([tabs[(f, s, 'test')] for s in M[f]], ignore_index=True), 'slide')
        rows.append(dict(model=FAMILY_LABEL[f], n_splits=len(M[f]), **{c: f'{rec[c]:.2f}' for c in CLASSES}))
    savetab(pd.DataFrame(rows), out, 'supptab_backbone_classes')


def supptab_aggregation(tabs, out, numbers):
    fams = [f for f in SINGLE if seeds_of(tabs, f, 'test')]
    if not fams:
        log('  supptab_aggregation: no dumps'); return
    strategies = ['Entropy-weighted', 'Max pooling', 'Mean pooling', 'Majority vote']
    cols = [C_GREY, C_ORANGE, C_BLUE, C_SKY]
    res = defaultdict(lambda: defaultdict(list))
    for f in fams:
        for s in seeds_of(tabs, f, 'test'):
            d = tabs[(f, s, 'test')].copy()
            if d['case_id'].eq('').all():
                continue
            g = d.groupby('case_id')
            true = g['true'].first()
            P = g[PCOLS].mean().values
            mean_pred = P.argmax(1)
            d['w'] = 1.0 / (d['entropy'].astype(float) + 0.1)
            d['w'] = d.groupby('case_id')['w'].transform(lambda x: np.exp(x - x.max()) / np.exp(x - x.max()).sum())
            ew = d.assign(**{c: d[c] * d['w'] for c in PCOLS}).groupby('case_id')[PCOLS].sum().values.argmax(1)
            mx = d.loc[d.groupby('case_id')['conf'].idxmax()].set_index('case_id').loc[true.index, 'pred'].values
            cls = np.array(CLASSES)
            def vote(x):
                vc = x.value_counts()
                return vc.index[0] if len(vc) == 1 or vc.iloc[0] > vc.iloc[1] else None
            mv = g['pred'].agg(vote)
            mv = np.where(mv.isna().values, cls[mean_pred], mv.values)
            for name, pred in zip(strategies, (cls[ew], mx, cls[mean_pred], mv)):
                res[f][name].append(float((pred == true.values).mean()))
    rows = [dict(model=FAMILY_LABEL[f], **{n: pm(np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0) for n, v in res[f].items()}) for f in fams]
    savetab(pd.DataFrame(rows), out, 'supptab_aggregation')
    numbers['aggregation'] = {FAMILY_LABEL[f]: {n: [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0] for n, v in res[f].items()} for f in fams}


def suppfig_calibration(tabs, out, numbers):
    plt = style()
    seeds = seeds_of(tabs, HOPT_FAMILY, 'test')
    if not seeds:
        log('  suppfig_calibration: no dumps'); return
    per = []
    pooled = []
    for s in seeds:
        te = tabs[(HOPT_FAMILY, s, 'test')]
        corr = (te['pred'] == te['true']).astype(int).values
        e10, mce, _ = ece(te['conf'], corr)
        yi = np.array([CLASSES.index(t) for t in te['true']])
        brier = float(((te[PCOLS].values - np.eye(len(CLASSES))[yi]) ** 2).sum(1).mean())
        per.append(dict(split=s, ece=e10, mce=mce, brier=brier, mean_conf=float(te['conf'].mean()), acc=float(corr.mean())))
        pooled.append(te.assign(correct=corr))
    per = pd.DataFrame(per)
    S = pd.concat(pooled, ignore_index=True)
    _, _, rel = ece(S['conf'], S['correct'])
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.5))
    ax = axes[0]
    rel = [r for r in rel if r[2] > 0]
    ax.plot([0, 1], [0, 1], color=C_GREY, lw=0.8, ls='--')
    ax.bar([r[3] for r in rel], [r[4] for r in rel], width=0.08, color=C_BLUE, alpha=0.85, edgecolor='white', lw=0.3)
    for r in rel:
        ax.text(r[3], r[4] + 0.02, f'n={r[2]}', ha='center', fontsize=5, rotation=90, va='bottom')
    ax.set_xlabel('Mean confidence (bin)'); ax.set_ylabel('Accuracy (bin)'); ax.set_title('Reliability, test slides pooled')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.1)
    for ax, key, lab in ((axes[1], 'ece', 'Expected calibration error'), (axes[2], 'brier', 'Brier score')):
        ax.bar(range(len(per)), per[key], color=C_BLUE, width=0.6)
        ax.axhline(per[key].mean(), color=C_VERM, lw=0.8, ls='--', label=f'mean {per[key].mean():.3f}')
        ax.set_ylim(0, per[key].max() * 1.3); ax.legend(loc='upper left', fontsize=6.5, frameon=False)
        ax.set_xticks(range(len(per))); ax.set_xticklabels([str(i + 1) for i in range(len(per))]); ax.set_xlabel('Split'); ax.set_title(lab)
    for i, s in enumerate('abc'):
        axes[i].text(-0.15, 1.08, s, transform=axes[i].transAxes, fontweight='bold', fontsize=11)
    fig.tight_layout()
    savefig(fig, out, 'suppfig_calibration')
    numbers['calibration'] = dict(ece=[float(per.ece.mean()), float(per.ece.std(ddof=1)) if len(per) > 1 else 0],
                                  brier=[float(per.brier.mean()), float(per.brier.std(ddof=1)) if len(per) > 1 else 0],
                                  mce=[float(per.mce.mean()), float(per.mce.std(ddof=1)) if len(per) > 1 else 0])
    tab = per.assign(split=range(1, len(per) + 1))
    for c in tab.columns:
        if c != 'split' and pd.api.types.is_float_dtype(tab[c]):
            tab[c] = tab[c].map(lambda v, nd=(3 if c in ('ece', 'brier') else 2): f'{v:.{nd}f}')
    savetab(tab, out, 'supptab_calibration')


def suppfig_ablation(abl, out, numbers):
    plt = style()
    runs = list(abl.values())
    fr = [1, 5, 10, 25, 50]
    if not runs or any(f'rm_top_{f}' not in runs[0] for f in fr):
        log('  suppfig_attention_ablation: proportional conditions missing'); return
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    full = np.array([r['full']['acc'] for r in runs]) * 100
    ax.axhline(full.mean(), color=C_GREY, lw=0.8, ls='--', label=f'All patches ({full.mean():.1f})')
    series = {}
    for pre, col, lab, mk in (('rm_top', C_VERM, 'Remove top f% by attention', 'o'), ('rm_rand', C_BLUE, 'Remove f% at random', 's'),
                              ('keep_top', C_GREEN, 'Keep only top f% by attention', '^')):
        v = np.array([[r[f'{pre}_{f}']['acc'] for f in fr] for r in runs]) * 100
        mu, sd = v.mean(0), v.std(0, ddof=1) if len(runs) > 1 else np.zeros(len(fr))
        ax.errorbar(fr, mu, yerr=sd, color=col, marker=mk, ms=3.5, lw=1.2, capsize=2, label=lab)
        series[pre] = dict(zip(map(str, fr), [[float(a), float(b)] for a, b in zip(mu, sd)]))
    ax.set_xscale('log'); ax.set_xticks(fr); ax.set_xticklabels([str(f) for f in fr]); ax.minorticks_off()
    ax.set_xlabel('Fraction of patches f (%)'); ax.set_ylabel('Slide-level accuracy (%)'); ax.legend(loc='lower left')
    savefig(fig, out, 'suppfig_attention_ablation')
    numbers['attention_ablation'] = dict(full=[float(full.mean()), float(full.std(ddof=1)) if len(runs) > 1 else 0], **series)


def clinical_numbers(tabs, meta_path, out, numbers, clinical_seed=None):
    """In-scope clinical panel concordance of the 10-seed ensemble, per subtype, and Spearman vs the test set (numbers only)."""
    keys = [k for k in tabs if k[2] == 'clinical' and k[0] == HOPT_FAMILY]
    if not keys:
        log('  clinical: no clinical dumps'); return
    seeds = sorted(k[1] for k in keys)
    if clinical_seed is not None:
        if clinical_seed not in seeds:
            log(f'  clinical: seed {clinical_seed} has no clinical dump'); return
        seeds = [clinical_seed]
    stack, base = [], None
    for s in seeds:
        df = tabs[(HOPT_FAMILY, s, 'clinical')].copy()
        df['stem'] = df['slide_name'].str.replace(r'\.(svs|h5)$', '', regex=True)
        stack.append(df.set_index('stem')[PCOLS])
        if base is None:
            base = df.drop_duplicates('stem').set_index('stem')[['case_id', 'true', 'n_patches']]
    E = base.join(pd.concat(stack).groupby(level=0).mean())
    if meta_path and os.path.exists(meta_path):
        m = pd.read_csv(meta_path, dtype=str); m.columns = [c.strip() for c in m.columns]
        m['stem'] = m['slide_name'].astype(str).str.replace(r'\.(svs|h5)$', '', regex=True)
        m = m.drop_duplicates('stem').set_index('stem')
        if 'case_id' in m: E['case_id'] = m['case_id'].reindex(E.index).fillna(E['case_id'])
        E['dx'] = m['diagnosis'].reindex(E.index) if 'diagnosis' in m else E['true']
    else:
        E['dx'] = E['true']
    E['dx'] = E['dx'].fillna('').astype(str).str.strip()
    E = E[E['n_patches'] >= 50]
    g = E.groupby('case_id'); C = g[PCOLS].mean(); C['dx'] = g['dx'].first()
    C = C[C.dx.isin(CLASSES)]
    P = C[PCOLS].values; C['panel'] = [assign_panel(p) for p in P]; C['ok'] = [panel_correct(t, p) for t, p in zip(C.dx, C.panel)]
    clin = C.groupby('dx')['ok'].agg(['mean', 'size'])
    test = defaultdict(list)
    for s in seeds_of(tabs, HOPT_FAMILY, 'test'):
        dc = cases_from_slides(tabs[(HOPT_FAMILY, s, 'test')])
        dc['ok'] = [panel_correct(t, p) for t, p in zip(dc.true, dc.panel)]
        for c, v in dc.groupby('true')['ok'].mean().items():
            test[c].append(v)
    order = clin.sort_values('mean', ascending=False).index.tolist()
    savetab(pd.DataFrame(dict(subtype=order, n=[int(clin.loc[c, 'size']) for c in order], panel_concordance=[f'{100 * clin.loc[c, "mean"]:.1f}' for c in order])), out, 'supptab_clinical_panel')
    both = [c for c in order if c in test]
    rho = p = float('nan')
    if len(both) >= 4:
        from scipy.stats import spearmanr
        rho, p = spearmanr([clin.loc[c, 'mean'] for c in both], [np.mean(test[c]) for c in both])
    numbers['clinical'] = dict(n_in_scope=int(len(C)), panel_concordance=float(C.ok.mean()), n_concordant=int(C.ok.sum()),
                               per_class={c: dict(n=int(clin.loc[c, 'size']), clinical=float(clin.loc[c, 'mean']), test_mean=float(np.mean(test[c])) if c in test else None) for c in order},
                               spearman_rho=float(rho), spearman_p=float(p), n_classes_compared=len(both))
    ptxt = f'{p:.3f}' if p >= 0.001 else f'{p:.1e}'
    log(f'  clinical ({"seed " + str(clinical_seed) if clinical_seed is not None else "ensemble"}) in-scope panel concordance {C.ok.mean()*100:.1f}% ({int(C.ok.sum())}/{len(C)}); Spearman vs test rho={rho:.2f} p={ptxt} over {len(both)} classes')


def supptab_cohort(tables, out):
    comp = os.path.join(tables, 'cohort_composition.txt')
    if not os.path.exists(comp):
        log('  supptab_cohort: cohort_composition.txt missing (run analysis.py --sections cohort)'); return
    T = pd.read_csv(comp, sep='\t')
    T['slides per case, median (IQR)'] = [f'{m:g} ({a:g}–{b:g})' for m, a, b in zip(T.slides_per_case_median, T.q1, T.q3)]
    T['share of cases (%)'] = (T.case_share * 100).round(1); T['share of slides (%)'] = (T.slide_share * 100).round(1)
    T = T[['cls', 'patients', 'cases', 'slides', 'slides per case, median (IQR)', 'share of cases (%)', 'share of slides (%)']].rename(columns={'cls': 'category'})
    parts = [f for f in os.listdir(tables) if f.startswith('partitions_seed')]
    if parts:
        P = pd.read_csv(os.path.join(tables, sorted(parts)[0]), sep='\t', header=[0, 1])
        P.columns = ['category'] + [f'{a} {b}' for a, b in P.columns[1:]]
        T = T.merge(P, on='category', how='left')
        for c in P.columns[1:]:
            T[c] = T[c].map(lambda v: '' if pd.isna(v) else f'{int(v)}')
    savetab(T, out, 'supptab_cohort')


def supptab_bootstrap(tabs, out, n_boot):
    seeds = seeds_of(tabs, HOPT_FAMILY, 'test')
    if not seeds or not n_boot:
        log('  supptab_bootstrap: skipped'); return
    rows = []
    for i, s in enumerate(seeds):
        df = tabs[(HOPT_FAMILY, s, 'test')]
        if (df['MRN'] == '').all():
            log('  supptab_bootstrap: no MRN column; cannot bootstrap by patient'); return
        m = metrics(df); ci = bootstrap_ci(df, n_boot, np.random.RandomState(s))
        r = dict(split=i + 1, patients=df['MRN'].nunique(), cases=m['n_cases'], slides=m['n_slides'])
        for k, lab, pct in (('slide_acc', 'slide accuracy', 1), ('case_acc', 'case accuracy', 1), ('slide_macro_f1', 'slide macro-F1', 0),
                            ('case_macro_f1', 'case macro-F1', 0), ('slide_macro_auc', 'slide macro AUROC', 0), ('panel_acc', 'panel concordance', 1)):
            lo, hi = ci[k]
            r[lab] = f'{100*m[k]:.1f} ({100*lo:.1f}–{100*hi:.1f})' if pct else f'{m[k]:.3f} ({lo:.3f}–{hi:.3f})'
        rows.append(r); log(f'  bootstrap split {i+1} done')
    savetab(pd.DataFrame(rows), out, 'supptab_bootstrap')


def supptab_models(out, trident_version):
    rows = [dict(model=m, checkpoint=ck, architecture=ar, **{'extracted patch (px / µm)': pp, 'network input (px)': ni, 'normalization': no,
                 'embedding token': tk, 'embedding dimension': d}) for m, ck, ar, pp, ni, no, tk, d in MODEL_SPECS]
    T = pd.DataFrame(rows)
    T['extraction'] = f'Trident {trident_version or "[version]"}, 20×, 0.5 µm/px, non-overlapping, tissue fraction ≥ 0.2'
    savetab(T, out, 'supptab_models')


def supptab_arms(tabs, out, numbers):
    """Seed-paired comparison of every retrained arm present against the submitted runs, full-slide test metrics."""
    ref = per_seed_metrics(tabs, HOPT_FAMILY)
    if not ref:
        log('  supptab_arms: no reference dumps'); return
    rows = []
    keys = ('slide_acc', 'slide_macro_f1', 'case_acc', 'case_macro_f1', 'panel_acc')
    present = [a for a in ARMS if seeds_of(tabs, a, 'test')]
    if not present:
        log('  supptab_arms: no arm dumps yet'); return
    recalls = {}
    for arm in [HOPT_FAMILY] + present:
        M = per_seed_metrics(tabs, arm) if arm != HOPT_FAMILY else ref
        common = sorted(set(M) & set(ref))
        r = dict(arm='Submitted (unweighted cross-entropy)' if arm == HOPT_FAMILY else ARMS[arm], n_splits=len(M))
        for k in keys:
            mu, sd, _ = mean_sd([M[s][k] for s in M]); r[k] = f'{mu:.4f} ± {sd:.4f}'
            if arm != HOPT_FAMILY and common:
                d = np.array([M[s][k] - ref[s][k] for s in common]); r[k + '_paired_diff'] = f'{d.mean():+.4f} ± {d.std(ddof=1) if len(d) > 1 else 0:.4f}'
        rec = pd.DataFrame([per_class_recall(tabs[(arm, s, 'test')], 'slide') for s in M])
        for c in ('AITL', 'ALCL', 'BL'):
            v = rec[c].dropna(); r[f'recall_{c}'] = f'{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f} (n={len(v)})'
        recalls[arm] = rec.mean().to_dict()
        rows.append(r)
    savetab(pd.DataFrame(rows), out, 'supptab_arms')
    numbers['arms'] = {r['arm']: r for r in rows}
    bal = [a for a in BALANCING if a in present]
    if bal:
        plt = style()
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
        names = ['Submitted'] + [ARMS[a].replace(' class weights', '\nclass weights').replace(' balanced sampling', '\nbalanced sampling') for a in bal]
        fams = [HOPT_FAMILY] + bal
        x = np.arange(len(fams))
        for k, (key, col, lab) in enumerate((('slide_macro_f1', C_ORANGE, 'Slide macro-F1'), ('panel_acc', C_BLUE, 'Panel concordance'))):
            vals = [[per_seed_metrics(tabs, f)[s][key] for s in seeds_of(tabs, f, 'test')] for f in fams]
            axes[0].bar(x + (k - 0.5) * 0.38, [np.mean(v) for v in vals], 0.36, yerr=[np.std(v, ddof=1) if len(v) > 1 else 0 for v in vals],
                        color=col, capsize=1.5, error_kw=dict(lw=0.5), label=lab)
        axes[0].set_xticks(x); axes[0].set_xticklabels(names, fontsize=6); axes[0].legend(loc='upper left', ncol=2, bbox_to_anchor=(0, 1.12)); axes[0].set_ylim(0.5, 1.0)
        w = 0.8 / len(fams)
        for i, f in enumerate(fams):
            axes[1].bar(np.arange(3) + (i - (len(fams) - 1) / 2) * w, [recalls[f][c] for c in ('AITL', 'ALCL', 'BL')], w - 0.02,
                        color=[C_GREY, C_BLUE, C_ORANGE, C_GREEN, C_PINK, C_SKY][i], label=names[i].replace('\n', ' '))
        axes[1].set_xticks(range(3)); axes[1].set_xticklabels(['AITL', 'ALCL', 'BL']); axes[1].set_ylabel('Slide-level recall'); axes[1].set_ylim(0, 1.25); axes[1].legend(fontsize=5.5, loc='upper left', ncol=2)
        for i, s in enumerate('ab'):
            axes[i].text(-0.12, 1.06, s, transform=axes[i].transAxes, fontweight='bold', fontsize=11)
        fig.tight_layout(); savefig(fig, out, 'suppfig_arms')


def supptab_cv(tabs, out, numbers, n_boot):
    keys = sorted(k for k in tabs if k[0] == CV_FAMILY and k[2] == 'holdout')
    if not keys:
        log('  supptab_cv: no CV dumps yet'); return
    rows = []
    for k in keys:
        m = metrics(tabs[k]); rows.append(dict(fold=k[1] + 1, patients=m['n_patients'], cases=m['n_cases'], slides=m['n_slides'],
                                               **{lab: (f'{100*m[key]:.1f}' if pct else f'{m[key]:.3f}') for key, lab, pct in
                                                  (('slide_acc', 'slide accuracy', 1), ('case_acc', 'case accuracy', 1), ('slide_macro_f1', 'slide macro-F1', 0),
                                                   ('case_macro_f1', 'case macro-F1', 0), ('slide_macro_auc', 'slide macro AUROC', 0), ('panel_acc', 'panel concordance', 1))}))
    pooled = pd.concat([tabs[k] for k in keys], ignore_index=True)
    dup = int(pooled['slide_name'].duplicated().sum())
    if dup:
        log(f'  WARNING: {dup} slides appear in more than one fold; pooled numbers are not out-of-fold')
    m = metrics(pooled)
    ci = bootstrap_ci(pooled, n_boot, np.random.RandomState(0)) if n_boot and (pooled['MRN'] != '').any() else {}
    r = dict(fold=f'pooled ({len(keys)} folds)', patients=m['n_patients'], cases=m['n_cases'], slides=m['n_slides'])
    for key, lab, pct in (('slide_acc', 'slide accuracy', 1), ('case_acc', 'case accuracy', 1), ('slide_macro_f1', 'slide macro-F1', 0),
                          ('case_macro_f1', 'case macro-F1', 0), ('slide_macro_auc', 'slide macro AUROC', 0), ('panel_acc', 'panel concordance', 1)):
        v = f'{100*m[key]:.1f}' if pct else f'{m[key]:.3f}'
        if key in ci:
            lo, hi = ci[key]; v += f' ({100*lo:.1f}–{100*hi:.1f})' if pct else f' ({lo:.3f}–{hi:.3f})'
        r[lab] = v
    rows.append(r)
    savetab(pd.DataFrame(rows), out, 'supptab_cv')
    numbers['cv'] = dict(n_folds=len(keys), pooled={k: float(v) for k, v in m.items() if isinstance(v, (int, float))}, ci={k: list(map(float, v)) for k, v in ci.items()})


PRODUCTS = ['supptab_backbones', 'clinical_numbers', 'supptab_aggregation',
            'suppfig_calibration', 'suppfig_attention_ablation', 'supptab_cohort', 'supptab_bootstrap', 'supptab_models',
            'supptab_arms', 'supptab_cv']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dumps', required=True)
    ap.add_argument('--tables', required=True, help='analysis.py / attention_ablation.py / cohort_tables.py output dir')
    ap.add_argument('--clinical-meta', default=None)
    ap.add_argument('--clinical-seed', type=int, default=None, help='clinical numbers from this seed alone (e.g. 446, deployed) instead of the ensemble')
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='', help='comma list of products (default all): ' + ', '.join(PRODUCTS))
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--rep-seed', type=int, default=442)
    ap.add_argument('--trident-version', default='')
    ap.add_argument('--pred-ext', default='.csv', help='(tests) extension of the per-slide tables')
    a = ap.parse_args(argv)
    want = set(p.strip() for p in a.only.split(',') if p.strip()) or set(PRODUCTS)
    bad = want - set(PRODUCTS)
    if bad:
        ap.error(f'unknown products {sorted(bad)}')
    tabs = load_dumps(a.dumps, a.pred_ext)
    log(f'dumps: {len(tabs)} tables; families {families(tabs)}')
    abl_path = os.path.join(a.tables, 'attention_ablation.json')
    abl = json.load(open(abl_path)) if os.path.exists(abl_path) else {}
    numbers = {}
    for name in PRODUCTS:
        if name not in want:
            continue
        log(f'== {name}')
        if name == 'supptab_backbones': supptab_backbones(tabs, a.out, numbers, a.rep_seed, a.n_boot)
        elif name == 'clinical_numbers': clinical_numbers(tabs, a.clinical_meta, a.out, numbers, a.clinical_seed)
        elif name == 'supptab_aggregation': supptab_aggregation(tabs, a.out, numbers)
        elif name == 'suppfig_calibration': suppfig_calibration(tabs, a.out, numbers)
        elif name == 'suppfig_attention_ablation': suppfig_ablation(abl, a.out, numbers)
        elif name == 'supptab_cohort': supptab_cohort(a.tables, a.out)
        elif name == 'supptab_bootstrap': supptab_bootstrap(tabs, a.out, a.n_boot)
        elif name == 'supptab_models': supptab_models(a.out, a.trident_version)
        elif name == 'supptab_arms': supptab_arms(tabs, a.out, numbers)
        elif name == 'supptab_cv': supptab_cv(tabs, a.out, numbers, a.n_boot)
    os.makedirs(a.out, exist_ok=True)
    nj = os.path.join(a.out, 'numbers.json')
    old = json.load(open(nj)) if os.path.exists(nj) else {}
    old.update(numbers)
    json.dump(old, open(nj, 'w'), indent=1, default=float)
    log(f'numbers.json updated ({len(old)} sections)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
