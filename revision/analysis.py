#!/usr/bin/env python3
"""Computes headline metrics, patient-level bootstrap intervals, calibration, deferral and clinical-cohort metrics from prediction tables."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

CLASSES = ['AITL', 'ALCL', 'BL', 'CHL', 'CLL', 'DLBCL', 'FL', 'MCL', 'MZL', 'PCN']
PANEL = {'FL': 'Panel 1', 'DLBCL': 'Panel 1', 'BL': 'Panel 1', 'MZL': 'Panel 2', 'MCL': 'Panel 2', 'CLL': 'Panel 2',
         'AITL': 'AITL', 'ALCL': 'ALCL', 'CHL': 'CHL', 'PCN': 'PCN'}
ACCEPTABLE = {c: {PANEL[c]} for c in CLASSES}
ACCEPTABLE['FL'] = {'Panel 1', 'Panel 2'}
PANEL1_NEIGHBOURS = {'DLBCL', 'BL'}
PANEL2_NEIGHBOURS = {'MZL', 'CLL', 'MCL'}
PCOLS = [f'p_{c}' for c in CLASSES]
HOPT_FAMILY = 'hoptimus0_multiseed'
SECTIONS = ['headline', 'bootstrap', 'baselines', 'entropy', 'calib', 'errors', 'cases', 'cohort',
            'backbones', 'holdout', 'clinical', 'cv']
CV_FAMILY = 'hoptimus0_cv'


def log(*a):
    print(*a, flush=True)


def h(title):
    log('\n' + '=' * 100 + '\n' + title + '\n' + '=' * 100)


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 'nan'
    return f'{x:.{nd}f}'


def assign_panel(probs_row, check_top3=False):
    """probs_row: array over CLASSES. Mirrors generate_panel_predictions.assign_panel."""
    order = np.argsort(-np.asarray(probs_row))
    top1 = CLASSES[order[0]]
    if top1 == 'FL':
        nb = {CLASSES[order[1]]} | ({CLASSES[order[2]]} if check_top3 else set())
        if nb & PANEL1_NEIGHBOURS:
            return 'Panel 1'
        if nb & PANEL2_NEIGHBOURS:
            return 'Panel 2'
        return 'Panel 1'
    return PANEL[top1]


def panel_correct(true, panel):
    return panel in ACCEPTABLE.get(true, set())


def macro_f1(y_true, y_pred):
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, average='macro', labels=CLASSES, zero_division=0))


def macro_auc(y_true, P):
    """One-vs-rest macro ROC-AUC over classes present in y_true."""
    from sklearn.metrics import roc_auc_score
    aucs = []
    yt = np.asarray(y_true)
    for k, c in enumerate(CLASSES):
        pos = yt == c
        if pos.any() and (~pos).any():
            aucs.append(roc_auc_score(pos.astype(int), np.asarray(P)[:, k]))
    return float(np.mean(aucs)) if aucs else float('nan')


def cases_from_slides(df):
    """Aggregate a slide table to one row per case (mean probs; true = first slide's label)."""
    if 'case_id' not in df or df['case_id'].astype(str).str.len().eq(0).all():
        d = df.copy()
        d['case_id'] = d['slide_name']
    else:
        d = df.copy()
        d['case_id'] = d['case_id'].astype(str)
        d.loc[d['case_id'].isin(['', 'nan']), 'case_id'] = d.loc[d['case_id'].isin(['', 'nan']), 'slide_name']
    g = d.groupby('case_id')
    out = g[PCOLS].mean()
    out['true'] = g['true'].first()
    out['MRN'] = g['MRN'].first() if 'MRN' in d else ''
    out['n_slides'] = g.size()
    P = out[PCOLS].values
    out['pred'] = [CLASSES[i] for i in P.argmax(1)]
    out['conf'] = P.max(1)
    out['panel'] = [assign_panel(p) for p in P]
    out['panel3'] = [assign_panel(p, True) for p in P]
    return out.reset_index()


def metrics(df_s, df_c=None):
    """Headline metrics for one (seed, split) slide table."""
    if df_c is None:
        df_c = cases_from_slides(df_s)
    m = dict(n_slides=len(df_s), n_cases=len(df_c), n_patients=df_s['MRN'].astype(str).nunique() if 'MRN' in df_s else None,
             slide_acc=float((df_s['true'] == df_s['pred']).mean()),
             slide_macro_f1=macro_f1(df_s['true'], df_s['pred']),
             slide_macro_auc=macro_auc(df_s['true'], df_s[PCOLS].values),
             case_acc=float((df_c['true'] == df_c['pred']).mean()),
             case_macro_f1=macro_f1(df_c['true'], df_c['pred']),
             case_macro_auc=macro_auc(df_c['true'], df_c[PCOLS].values),
             panel_acc=float(np.mean([panel_correct(t, p) for t, p in zip(df_c['true'], df_c['panel'])])),
             panel_acc_top3=float(np.mean([panel_correct(t, p) for t, p in zip(df_c['true'], df_c['panel3'])])))
    return m


def mean_sd(vals):
    v = np.asarray([x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)) if len(v) else (float('nan'), float('nan'), 0)


def write(out, name, obj):
    if not out:
        return
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, name)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(p if p.endswith('.txt') else p + '.txt', index=False, sep='\t')
    else:
        json.dump(obj, open(p if p.endswith('.json') else p + '.json', 'w'), indent=1, default=float)


def load_dumps(dumps, ext):
    """-> dict[(family, seed, split)] = DataFrame. family = run dir basename minus the seed part."""
    tabs = {}
    for f in sorted(glob.glob(os.path.join(dumps, '*', f'*_predictions{ext}'))):
        run = os.path.basename(os.path.dirname(f))
        split = os.path.basename(f).replace(f'_predictions{ext}', '')
        df = pd.read_csv(f, dtype={'MRN': str, 'case_id': str, 'slide_name': str})
        for c in ('MRN', 'case_id'):
            if c not in df:
                df[c] = ''
            df[c] = df[c].fillna('').astype(str)
        if '__seed_' in run:
            family, seed = run.split('__seed_')
            seed = int(seed)
        elif '__fold_' in run:
            family, seed = run.split('__fold_')
            seed = int(seed)
        else:
            family, seed = run, int(df['seed'].iloc[0]) if 'seed' in df and len(df) else -1
        tabs[(family, seed, split)] = df
    return tabs


def families(tabs):
    return sorted({k[0] for k in tabs})


def seeds_of(tabs, family, split):
    return sorted(k[1] for k in tabs if k[0] == family and k[2] == split)


def sec_headline(tabs, out, fm_root):
    h('HEADLINE  per seed, H-optimus-0, test split, full-slide (R1-6, R1-m5, R2-2/3)')
    rows = []
    for s in seeds_of(tabs, HOPT_FAMILY, 'test'):
        m = metrics(tabs[(HOPT_FAMILY, s, 'test')])
        m['seed'] = s
        if fm_root:
            rj = os.path.join(fm_root, HOPT_FAMILY, f'seed_{s}', 'results.json')
            if os.path.exists(rj):
                r = json.load(open(rj))
                for key in ('test_accuracy', 'final_test_accuracy', 'test_acc'):
                    if key in r:
                        m['results_json_test_acc'] = float(r[key]); break
                if 'case_level' in r and isinstance(r['case_level'], dict):
                    m['results_json_case_acc'] = r['case_level'].get('simple_average', r['case_level'].get('accuracy'))
        rows.append(m)
    df = pd.DataFrame(rows)
    if df.empty:
        log('no H-optimus-0 test dumps found'); return
    cols = ['seed', 'n_slides', 'n_cases', 'n_patients', 'slide_acc', 'slide_macro_f1', 'slide_macro_auc', 'case_acc',
            'case_macro_f1', 'case_macro_auc', 'panel_acc', 'panel_acc_top3'] + [c for c in df if c.startswith('results_json')]
    log(df[cols].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    log('\nmean +- SD over seeds:')
    for c in cols[4:]:
        mu, sd, n = mean_sd(df[c])
        log(f'  {c:22s} {mu:.4f} +- {sd:.4f}  (n={n})')
    write(out, 'headline_hoptimus0_test', df[cols])


def bootstrap_ci(df_s, n_boot, rng):
    """Patient-level bootstrap: resample patients (MRN) with replacement, carrying all their slides/cases."""
    pats = df_s['MRN'].astype(str).values
    uniq = np.unique(pats)
    idx_by_pat = {p: np.flatnonzero(pats == p) for p in uniq}
    df_c_all = cases_from_slides(df_s)
    stats = defaultdict(list)
    for b in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_pat[p] for p in draw])
        bs = df_s.iloc[idx].copy()
        cpat = df_c_all['MRN'].astype(str).values
        cidx = np.concatenate([np.flatnonzero(cpat == p) for p in draw])
        bc = df_c_all.iloc[cidx]
        stats['slide_acc'].append(float((bs['true'] == bs['pred']).mean()))
        stats['slide_macro_f1'].append(macro_f1(bs['true'], bs['pred']))
        stats['slide_macro_auc'].append(macro_auc(bs['true'], bs[PCOLS].values))
        stats['case_acc'].append(float((bc['true'] == bc['pred']).mean()))
        stats['case_macro_f1'].append(macro_f1(bc['true'], bc['pred']))
        stats['panel_acc'].append(float(np.mean([panel_correct(t, p) for t, p in zip(bc['true'], bc['panel'])])))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in stats.items()}


def sec_bootstrap(tabs, out, n_boot, seeds_wanted):
    h(f'BOOTSTRAP  patient-level 95% CIs, {n_boot} resamples, H-optimus-0 test split (R1-6)')
    rows = []
    for s in seeds_of(tabs, HOPT_FAMILY, 'test'):
        if seeds_wanted and s not in seeds_wanted:
            continue
        df = tabs[(HOPT_FAMILY, s, 'test')]
        if (df['MRN'] == '').all():
            log(f'seed {s}: no MRN column filled; cannot bootstrap by patient'); continue
        m = metrics(df)
        ci = bootstrap_ci(df, n_boot, np.random.RandomState(s))
        row = dict(seed=s, n_patients=df['MRN'].nunique())
        for k, (lo, hi) in ci.items():
            row[k] = m[k]; row[k + '_lo'] = lo; row[k + '_hi'] = hi
            log(f'  seed {s}  {k:16s} {m[k]*100:5.1f}%  (95% CI {lo*100:.1f} - {hi*100:.1f})')
        rows.append(row)
    write(out, 'bootstrap_hoptimus0_test', pd.DataFrame(rows))


def sec_baselines(tabs, out):
    h('BASELINES  majority class and empirical prior, slide and case level (R1-15, R1-13)')
    res = defaultdict(list)
    for s in seeds_of(tabs, HOPT_FAMILY, 'test'):
        df = tabs[(HOPT_FAMILY, s, 'test')]
        dc = cases_from_slides(df)
        for lvl, t in (('slide', df['true']), ('case', dc['true'])):
            cnt = t.value_counts(normalize=True)
            res[f'{lvl}_majority_acc'].append(float(cnt.iloc[0]))
            res[f'{lvl}_majority_class'].append(cnt.index[0])
            res[f'{lvl}_prior_acc'].append(float((cnt ** 2).sum()))
            maj = pd.Series([cnt.index[0]] * len(t))
            res[f'{lvl}_majority_macro_f1'].append(macro_f1(t, maj))
    for k, v in res.items():
        if k.endswith('_class'):
            log(f'  {k:26s} {dict(Counter(v))}')
        else:
            mu, sd, n = mean_sd(v)
            log(f'  {k:26s} {mu*100:5.1f}% +- {sd*100:.1f}  (n={n})')
    write(out, 'baselines', {k: v for k, v in res.items()})


def sec_entropy(tabs, out):
    h('ENTROPY  attention entropy vs bag size, confidence and correctness; pooled H-optimus-0 test slides (R1-10)')
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    df = pd.concat([tabs[(HOPT_FAMILY, s, 'test')] for s in seeds_of(tabs, HOPT_FAMILY, 'test')], ignore_index=True)
    df = df[df['n_patches'] > 1].copy()
    logN = np.log(df['n_patches'])
    corr = (df['true'] == df['pred']).astype(int)
    log(f'  n slide predictions {len(df)}; n_patches min/median/max {df.n_patches.min()}/{int(df.n_patches.median())}/{df.n_patches.max()}; '
        f'log N range {logN.min():.2f}-{logN.max():.2f}')
    log(f'  raw entropy: mean {df.entropy.mean():.2f} nats, range {df.entropy.min():.2f}-{df.entropy.max():.2f}; Spearman rho vs log N = {spearmanr(df.entropy, logN)[0]:.3f}')
    log(f'  normalised H/logN: mean {df.entropy_norm.mean():.3f}, range {df.entropy_norm.min():.3f}-{df.entropy_norm.max():.3f}; rho vs log N = {spearmanr(df.entropy_norm, logN)[0]:.3f}')
    log(f'  H/logN vs softmax confidence: rho = {spearmanr(df.entropy_norm, df.conf)[0]:.3f}')
    log(f'  AUROC for a correct prediction: low H/logN {roc_auc_score(corr, -df.entropy_norm):.3f}; low raw H {roc_auc_score(corr, -df.entropy):.3f}; confidence {roc_auc_score(corr, df.conf):.3f}')
    for name, col in (('H/logN', df.entropy_norm), ('confidence', df.conf)):
        q = pd.qcut(col, 4, labels=False, duplicates='drop')
        accs = corr.groupby(q).mean()
        log(f'  accuracy by {name} quartile (low->high): ' + ', '.join(f'{a:.3f}' for a in accs))
    for thr in (2, 4):
        log(f'  raw H < {thr}: {100*(df.entropy < thr).mean():.2f}% of slides; raw H > {thr}: {100*(df.entropy > thr).mean():.1f}%')
    log(f'  H/logN < 0.5: {100*(df.entropy_norm < 0.5).mean():.2f}%; < 0.7: {100*(df.entropy_norm < 0.7).mean():.1f}%; > 0.9: {100*(df.entropy_norm > 0.9).mean():.1f}%')
    log(f'  max attention weight: median {df.max_attn.median():.4f}, 99th pct {df.max_attn.quantile(.99):.4f}; slides with max_attn > 0.1: {100*(df.max_attn > 0.1).mean():.2f}%')


def ece(conf, correct, bins=10, adaptive=False):
    conf = np.asarray(conf); correct = np.asarray(correct, float)
    if adaptive:
        edges = np.quantile(conf, np.linspace(0, 1, bins + 1)); edges[0] = 0; edges[-1] = 1
    else:
        edges = np.linspace(0, 1, bins + 1)
    e = 0.0; mce = 0.0; rel = []
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i else (conf >= edges[i]) & (conf <= edges[i + 1])
        if m.sum() == 0:
            continue
        gap = abs(conf[m].mean() - correct[m].mean())
        e += m.mean() * gap; mce = max(mce, gap)
        rel.append((float(edges[i]), float(edges[i + 1]), int(m.sum()), float(conf[m].mean()), float(correct[m].mean())))
    return float(e), float(mce), rel


def fit_temperature(logp, y_idx):
    """Minimise NLL of softmax(log p / T) over T on a grid then refine; logp = log probabilities."""
    from scipy.optimize import minimize_scalar
    def nll(T):
        z = logp / T
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lp[np.arange(len(y_idx)), y_idx].mean()
    r = minimize_scalar(nll, bounds=(0.05, 20.0), method='bounded')
    return float(r.x)


def apply_temperature(P, T):
    z = np.log(np.clip(P, 1e-12, None)) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def sec_calib(tabs, out):
    h('CALIBRATION  ECE / MCE / Brier; temperature scaling fitted on validation; deferral (R1-16, R2-6)')
    seeds = seeds_of(tabs, HOPT_FAMILY, 'test')
    per = defaultdict(list)
    pooled_s, pooled_c = [], []
    for s in seeds:
        te = tabs[(HOPT_FAMILY, s, 'test')].copy()
        P = te[PCOLS].values; y = te['true'].values; yi = np.array([CLASSES.index(t) for t in y])
        corr = (te['pred'] == te['true']).astype(int).values
        e10, mce, _ = ece(te['conf'], corr); ea, _, _ = ece(te['conf'], corr, adaptive=True)
        onehot = np.eye(len(CLASSES))[yi]
        brier = float(((P - onehot) ** 2).sum(1).mean())
        per['ece_10'].append(e10); per['ece_adaptive'].append(ea); per['mce'].append(mce); per['brier'].append(brier)
        per['mean_conf'].append(float(te['conf'].mean())); per['acc'].append(float(corr.mean()))
        T = float('nan')
        if (HOPT_FAMILY, s, 'val') in tabs:
            va = tabs[(HOPT_FAMILY, s, 'val')]
            vyi = np.array([CLASSES.index(t) for t in va['true']])
            T = fit_temperature(np.log(np.clip(va[PCOLS].values, 1e-12, None)), vyi)
            Pt = apply_temperature(P, T)
            conf_t = Pt.max(1)
            e10t, _, _ = ece(conf_t, corr)
            per['temperature'].append(T); per['ece_10_after_T'].append(e10t)
            per['brier_after_T'].append(float(((Pt - onehot) ** 2).sum(1).mean()))
            te['conf_T'] = conf_t
        pooled_s.append(te.assign(seed=s, correct=corr))
        dc = cases_from_slides(te)
        dc['panel_ok'] = [panel_correct(t, p) for t, p in zip(dc['true'], dc['panel'])]
        dc['correct'] = (dc['true'] == dc['pred']).astype(int)
        if not math.isnan(T):
            dc['conf_T'] = apply_temperature(dc[PCOLS].values, T).max(1)
        pooled_c.append(dc.assign(seed=s))
    for k, v in per.items():
        mu, sd, n = mean_sd(v)
        log(f'  {k:16s} {mu:.4f} +- {sd:.4f}  (n={n})')
    S = pd.concat(pooled_s, ignore_index=True); C = pd.concat(pooled_c, ignore_index=True)
    _, _, rel = ece(S['conf'], S['correct'])
    log('\n  reliability (pooled test slides, 10 equal-width bins): lo-hi  n  mean_conf  accuracy')
    for lo, hi, n, mc, acc in rel:
        log(f'    {lo:.1f}-{hi:.1f}  {n:6d}  {mc:.3f}  {acc:.3f}')
    for lvl, D, key in (('SLIDE', S, 'correct'), ('CASE', C, 'correct'), ('CASE panel', C, 'panel_ok')):
        log(f'\n  deferral, {lvl} level (pooled over seeds); metric = {key}')
        for ccol in [c for c in ('conf', 'conf_T') if c in D]:
            log(f'   using {ccol}:  thr  deferred%  retained_{key}  errors_captured%')
            base_err = (1 - D[key].astype(float)).sum()
            for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
                d = D[ccol] < thr
                ret = D.loc[~d, key].astype(float).mean() if (~d).any() else float('nan')
                cap = (1 - D.loc[d, key].astype(float)).sum() / base_err if base_err else float('nan')
                log(f'      {thr:.1f}   {100*d.mean():5.1f}      {ret:.3f}           {100*cap:5.1f}')
            for frac in (0.10, 0.20):
                thr = D[ccol].quantile(frac)
                d = D[ccol] < thr
                log(f'      defer lowest {int(frac*100)}% (thr {thr:.3f}): retained {D.loc[~d, key].astype(float).mean():.3f}, '
                    f'errors captured {100*(1 - D.loc[d, key].astype(float)).sum()/base_err:5.1f}%')
        log(f'   overall {key} = {D[key].astype(float).mean():.3f}; n = {len(D)}')
    write(out, 'calibration_per_seed', {k: v for k, v in per.items()})
    write(out, 'reliability_pooled', pd.DataFrame(rel, columns=['lo', 'hi', 'n', 'mean_conf', 'accuracy']))


def sec_errors(tabs, out):
    h('ERROR FLOW  pooled H-optimus-0 test slides over seeds (R1-26, R2-5)')
    df = pd.concat([tabs[(HOPT_FAMILY, s, 'test')] for s in seeds_of(tabs, HOPT_FAMILY, 'test')], ignore_index=True)
    err = df[df['true'] != df['pred']]
    prev = df['true'].value_counts(normalize=True)
    rows = []
    log('  true   n    recall  errors  top destinations (share of errors)            wrong-panel share of errors')
    for c in CLASSES:
        g = df[df['true'] == c]; e = err[err['true'] == c]
        dest = e['pred'].value_counts(normalize=True)
        top = ', '.join(f'{k} {100*v:.0f}%' for k, v in dest.head(3).items())
        wrong_panel = float(np.mean([not panel_correct(c, PANEL[p] if p != 'FL' else assign_panel(r[PCOLS].values)) for p, (_, r) in zip(e['pred'], e.iterrows())])) if len(e) else float('nan')
        rows.append(dict(true=c, n=len(g), recall=float((g['pred'] == c).mean()), errors=len(e), destinations=top, wrong_panel_share=wrong_panel))
        log(f'  {c:5s} {len(g):5d}  {rows[-1]["recall"]:.3f}  {len(e):5d}   {top:50s} {100*wrong_panel:5.1f}%')
    log('\n  attractor check: share of ALL errors landing in class vs class prevalence among slides')
    land = err['pred'].value_counts(normalize=True)
    for c in CLASSES:
        log(f'    {c:5s} errors->{100*land.get(c, 0):5.1f}%  prevalence {100*prev.get(c, 0):5.1f}%')
    for a, b in (('BL', 'DLBCL'), ('ALCL', 'DLBCL'), ('AITL', 'CHL'), ('CLL', 'DLBCL'), ('PCN', 'DLBCL')):
        e = err[(err['true'] == a) & (err['pred'] == b)]
        if len(e):
            log(f'  {a}->{b}: n {len(e)} ({100*len(e)/max(1,(err.true==a).sum()):.0f}% of {a} errors); mean P({b}) {e[f"p_{b}"].mean():.2f}; '
                f'{a} second-ranked in {100*(e["top2"] == a).mean():.0f}%; mean P({a}) {e[f"p_{a}"].mean():.2f}')
    log('\n  per-class recall mean +- SD over seeds:')
    for c in CLASSES:
        v = [float((t[t.true == c].pred == c).mean()) for s in seeds_of(tabs, HOPT_FAMILY, 'test') for t in [tabs[(HOPT_FAMILY, s, 'test')]] if (t.true == c).any()]
        mu, sd, n = mean_sd(v); log(f'    {c:5s} {mu:.3f} +- {sd:.3f}')
    write(out, 'error_flow_pooled', pd.DataFrame(rows))


def sec_cases(tabs, out):
    h('CASES  slides per case and within-case discordance, H-optimus-0 test split (R1-3, R1-m6)')
    stats = defaultdict(list)
    for s in seeds_of(tabs, HOPT_FAMILY, 'test'):
        df = tabs[(HOPT_FAMILY, s, 'test')]
        if (df['case_id'] == '').all():
            log('  no case_id in dump'); return
        dc = cases_from_slides(df)
        multi = dc[dc['n_slides'] > 1]
        d = df.merge(dc[['case_id', 'pred']].rename(columns={'pred': 'case_pred'}), on='case_id')
        disc_cases = d[d['pred'] != d['case_pred']]['case_id'].unique()
        disc = multi[multi['case_id'].isin(disc_cases)]
        stats['n_cases'].append(len(dc)); stats['n_multi'].append(len(multi))
        stats['slides_per_case_median'].append(float(dc['n_slides'].median()))
        stats['slides_per_case_q1'].append(float(dc['n_slides'].quantile(.25))); stats['slides_per_case_q3'].append(float(dc['n_slides'].quantile(.75)))
        stats['slides_per_case_max'].append(int(dc['n_slides'].max()))
        stats['frac_multi_discordant'].append(len(disc) / max(1, len(multi)))
        stats['frac_discordant_case_correct'].append(float((disc['true'] == disc['pred']).mean()) if len(disc) else float('nan'))
        stats['frac_singleton_cases'].append(float((dc['n_slides'] == 1).mean()))
        ms = d[d['case_id'].isin(multi['case_id'])]
        stats['multi_slide_acc'].append(float((ms['true'] == ms['pred']).mean()))
        stats['multi_case_acc'].append(float((multi['true'] == multi['pred']).mean()))
    for k, v in stats.items():
        mu, sd, n = mean_sd(v); log(f'  {k:30s} {mu:.3f} +- {sd:.3f}')
    write(out, 'cases_discordance', dict(stats))


def sec_cohort(tabs, out, master_path, h5_dir, rep_seed):
    h('COHORT  patients / cases / slides per class; partitions for the representative split (R1-2, R1-m2)')
    if not master_path or not os.path.exists(master_path):
        log('  master table not given'); return
    M = pd.read_csv(master_path, dtype=str)
    M['slide_stem'] = M['slide_name'].str.replace(r'\.(svs|tif|tiff|ndpi)$', '', regex=True)
    log(f'  master rows {len(M)}; classes {sorted(M.diagnosis.unique())}')
    npatch = {}
    if h5_dir and os.path.isdir(h5_dir):
        import h5py
        for stem in M['slide_stem']:
            f = os.path.join(h5_dir, stem + '.h5')
            if os.path.exists(f):
                with h5py.File(f, 'r') as hf:
                    key = 'features' if 'features' in hf else list(hf.keys())[0]
                    npatch[stem] = int(hf[key].shape[0])
        M['n_patches'] = M['slide_stem'].map(npatch)
        log(f'  h5 found for {M.n_patches.notna().sum()} / {len(M)} slides; excluded (<50 patches) {(M.n_patches < 50).sum()}; no h5 {M.n_patches.isna().sum()}')
        ex = M[(M.n_patches < 50) | M.n_patches.isna()]
        log('  excluded/missing by class: ' + ', '.join(f'{k} {v}' for k, v in ex.diagnosis.value_counts().items()))
        log(f'  patch count among used slides: median {M[M.n_patches >= 50].n_patches.median():.0f}, min {M[M.n_patches >= 50].n_patches.min():.0f}, '
            f'max {M[M.n_patches >= 50].n_patches.max():.0f}; slides > 10,000 patches: {(M.n_patches > 10000).sum()} ({100*(M.n_patches > 10000).mean():.1f}%)')
        used = M[M.n_patches >= 50]
    else:
        used = M
    rows = []
    for c in sorted(used.diagnosis.unique()) + ['ALL']:
        g = used if c == 'ALL' else used[used.diagnosis == c]
        spc = g.groupby('case_id').size()
        rows.append(dict(cls=c, patients=g.MRN.nunique(), cases=g.case_id.nunique(), slides=len(g),
                         slides_per_case_median=float(spc.median()), q1=float(spc.quantile(.25)), q3=float(spc.quantile(.75)),
                         case_share=g.case_id.nunique() / used.case_id.nunique(), slide_share=len(g) / len(used)))
    T = pd.DataFrame(rows)
    log(T.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    write(out, 'cohort_composition', T)
    if (HOPT_FAMILY, rep_seed, 'test') in tabs and (HOPT_FAMILY, rep_seed, 'val') in tabs:
        te = tabs[(HOPT_FAMILY, rep_seed, 'test')]; va = tabs[(HOPT_FAMILY, rep_seed, 'val')]
        stem = lambda s: s.str.replace(r'\.(svs|h5|tif|tiff|ndpi)$', '', regex=True)
        used = used.assign(part='train')
        used.loc[used.slide_stem.isin(stem(va.slide_name)), 'part'] = 'val'
        used.loc[used.slide_stem.isin(stem(te.slide_name)), 'part'] = 'test'
        log(f'\n  partitions, seed {rep_seed}: slides ' + ', '.join(f'{k} {v}' for k, v in used.part.value_counts().items()) +
            '; cases ' + ', '.join(f'{k} {v}' for k, v in used.groupby('part').case_id.nunique().items()) +
            '; patients ' + ', '.join(f'{k} {v}' for k, v in used.groupby('part').MRN.nunique().items()))
        P = used.groupby(['diagnosis', 'part']).agg(cases=('case_id', 'nunique'), slides=('slide_name', 'size')).unstack('part')
        log(P.to_string())
        write(out, f'partitions_seed{rep_seed}', P.reset_index())
        rng = defaultdict(list)
        for s in seeds_of(tabs, HOPT_FAMILY, 'test'):
            t = tabs[(HOPT_FAMILY, s, 'test')]
            for c, n in t.groupby('true').case_id.nunique().items():
                rng[c].append(n)
        log('  test-set cases per class across seeds (min-max): ' + ', '.join(f'{c} {min(v)}-{max(v)}' for c, v in sorted(rng.items())))


def sec_backbones(tabs, out):
    h('BACKBONES  test split, all families: mean +- SD over seeds (R1-m5, R2-12, R1-14)')
    rows = []
    for fam in families(tabs):
        ss = seeds_of(tabs, fam, 'test')
        if not ss or 'holdout' in fam:
            continue
        ms = [metrics(tabs[(fam, s, 'test')]) for s in ss]
        r = dict(family=fam, n_seeds=len(ss))
        for k in ('slide_acc', 'slide_macro_f1', 'slide_macro_auc', 'case_acc', 'case_macro_f1', 'case_macro_auc', 'panel_acc'):
            mu, sd, _ = mean_sd([m[k] for m in ms]); r[k] = mu; r[k + '_sd'] = sd
        rows.append(r)
    df = pd.DataFrame(rows).sort_values('slide_acc', ascending=False)
    if df.empty:
        log('  none'); return
    log(df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    write(out, 'backbones_test', df)
    log('\n  per-class recall pooled over seeds:')
    pc = []
    for fam in df.family:
        d = pd.concat([tabs[(fam, s, 'test')] for s in seeds_of(tabs, fam, 'test')])
        pc.append(dict(family=fam, **{c: float((d[d.true == c].pred == c).mean()) for c in CLASSES}))
    pc = pd.DataFrame(pc); log(pc.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    write(out, 'backbones_per_class_recall', pc)


def sec_holdout(tabs, out):
    h('HOLDOUT  pathologist-holdout model, full-slide (R1-18)')
    for (fam, s, split), df in tabs.items():
        if split != 'holdout':
            continue
        lab = df[df.true.isin(CLASSES)]
        six = ['FL', 'DLBCL', 'PCN', 'MZL', 'CLL', 'MCL']
        log(f'  {fam} seed {s}: {len(df)} slides scored, {len(lab)} labelled; slide acc {100*(lab.true == lab.pred).mean():.1f}%; '
            f'predictions outside the six reader classes: {(~lab.pred.isin(six)).sum()} ({", ".join(lab[~lab.pred.isin(six)].pred.tolist())})')
        for c in six:
            g = lab[lab.true == c]
            if len(g):
                log(f'    {c:5s} n {len(g):3d}  acc {(g.pred == c).mean():.3f}')
        write(out, f'holdout_{fam}_seed{s}', dict(n=len(lab), acc=float((lab.true == lab.pred).mean())))


def sec_clinical(tabs, out, meta_path, rep_seed, clinical_seed=None, case_table=None):
    h('CLINICAL  real-world cohort: per seed and 10-seed ensemble; in-scope vs out-of-scope (R1-21, R1-20, R2-1)'
      + (f'  [case-level numbers from seed {clinical_seed} alone]' if clinical_seed is not None else ''))
    keys = [k for k in tabs if k[2] == 'clinical']
    if not keys:
        log('  no clinical dumps'); return
    meta = None
    if meta_path and os.path.exists(meta_path):
        meta = pd.read_csv(meta_path, dtype=str)
        meta.columns = [c.strip() for c in meta.columns]
        log(f'  review table: {len(meta)} rows, columns {list(meta.columns)}')
        meta['stem'] = meta['slide_name'].astype(str).str.replace(r'\.(svs|h5)$', '', regex=True)
    seeds = sorted({k[1] for k in keys})
    fam = keys[0][0]
    per_seed = {}
    stack = []
    for s in seeds:
        df = tabs[(fam, s, 'clinical')].copy()
        df['stem'] = df['slide_name'].str.replace(r'\.(svs|h5)$', '', regex=True)
        stack.append(df.set_index('stem')[PCOLS])
        per_seed[s] = df
    if clinical_seed is not None:
        if clinical_seed not in per_seed:
            log(f'  seed {clinical_seed} has no clinical dump'); return
        ens = per_seed[clinical_seed].drop_duplicates('stem').set_index('stem')[PCOLS]
    else:
        ens = pd.concat(stack).groupby(level=0).mean()
    label = f'SEED {clinical_seed}' if clinical_seed is not None else 'ENSEMBLE'
    base = per_seed[seeds[0]].drop_duplicates('stem').set_index('stem')[['slide_name', 'case_id', 'true', 'n_patches']]
    E = base.join(ens)
    if meta is not None:
        m = meta.drop_duplicates('stem').set_index('stem')
        for col in ('case_id', 'diagnosis', 'h0_swm', 'v2_swm', 'text', 'h0_annot'):
            if col in m:
                E[col + '_meta'] = m[col]
        if 'case_id_meta' in E:
            E['case_id'] = E['case_id_meta'].fillna(E['case_id'])
        E['dx'] = E['diagnosis_meta'] if 'diagnosis_meta' in E else E['true']
    else:
        E['dx'] = E['true']
    E['dx'] = E['dx'].fillna('').astype(str).str.strip()
    E['in_scope'] = E['dx'].isin(CLASSES)
    n0, c0 = len(E), E.case_id.nunique()
    E = E[E['n_patches'] >= 50]
    log(f'  slides scored {n0} ({c0} cases); after the <50-patch exclusion {len(E)} slides ({E.case_id.nunique()} cases; '
        f'{n0 - len(E)} slides / {c0 - E.case_id.nunique()} cases dropped); in-scope slides {E.in_scope.sum()}, out-of-scope {(~E.in_scope).sum()}')
    if 'text_meta' in E:
        E['text_meta'] = E['text_meta'].fillna('').astype(str).str.strip()
    g = E.groupby('case_id')
    C = g[PCOLS].mean()
    C['dx'] = g['dx'].first(); C['in_scope'] = g['in_scope'].first(); C['n_slides'] = g.size()
    worst = {'w': 3, 'm': 2, 's': 1}
    for col in ('h0_swm_meta', 'v2_swm_meta'):
        if col in E:
            C[col] = g[col].agg(lambda x: max((str(v).strip() for v in x if pd.notna(v) and str(v).strip()), key=lambda v: worst.get(v, 0), default=''))
    if 'text_meta' in E:
        C['text'] = g['text_meta'].agg(lambda x: max((str(v) for v in x), key=len))
    P = C[PCOLS].values
    C['pred'] = [CLASSES[i] for i in P.argmax(1)]; C['conf'] = P.max(1)
    C['panel'] = [assign_panel(p) for p in P]
    ins = C[C.in_scope]; ood = C[~C.in_scope]
    if case_table:
        os.makedirs(os.path.dirname(os.path.abspath(case_table)), exist_ok=True)
        cols = ['dx', 'in_scope', 'n_slides', 'pred', 'conf', 'panel'] + [c for c in ('h0_swm_meta', 'v2_swm_meta') if c in C]
        C[cols].rename(columns={'h0_swm_meta': 'h0_swm', 'v2_swm_meta': 'v2_swm', 'panel': 'HATS_Panel'}).to_csv(case_table)
        log(f'  wrote per-case table ({len(C)} cases) to {case_table}')
    log(f'  cases: {len(C)} total, {len(ins)} in scope, {len(ood)} out of scope ({100*len(ood)/len(C):.1f}%)')
    if len(ins):
        log(f'  {label} in-scope: case accuracy {100*(ins.dx == ins.pred).mean():.1f}% ({(ins.dx == ins.pred).sum()}/{len(ins)}); '
            f'panel concordance {100*np.mean([panel_correct(t, p) for t, p in zip(ins.dx, ins.panel)]):.1f}% '
            f'({sum(panel_correct(t, p) for t, p in zip(ins.dx, ins.panel))}/{len(ins)})')
        log('   in-scope dx counts: ' + ', '.join(f'{k} {v}' for k, v in ins.dx.value_counts().items()))
    for name, D in (('in-scope', ins), ('out-of-scope', ood)):
        if len(D):
            log(f'  {name}: case confidence median {D.conf.median():.2f} (IQR {D.conf.quantile(.25):.2f}-{D.conf.quantile(.75):.2f}); '
                f'below 0.6: {100*(D.conf < 0.6).mean():.0f}%; below 0.5: {100*(D.conf < 0.5).mean():.0f}%')
            log(f'    predicted class: ' + ', '.join(f'{k} {v}' for k, v in D.pred.value_counts().items()))
            log(f'    panel: ' + ', '.join(f'{k} {v}' for k, v in D.panel.value_counts().items()))
            for col in ('h0_swm_meta', 'v2_swm_meta'):
                if col in D:
                    log(f'    {col} (pathologist sufficiency, per case): ' + ', '.join(f'{k} {v}' for k, v in D[col].value_counts().items()))
                    nd = D[D.conf >= 0.6]
                    if len(nd):
                        log(f'    {col} among NON-deferred (conf>=0.6, n={len(nd)}): ' + ', '.join(f'{k} {v}' for k, v in nd[col].value_counts().items()))
    if len(ood):
        col = 'text' if 'text' in ood else 'dx'
        log(f'  out-of-scope {col} strings (top 60, for author grouping; truncated):')
        for k, v in ood[col].str.lower().str[:100].value_counts().head(60).items():
            log(f'    {v:3d}  {k}')
        if 'h0_swm_meta' in ood:
            log('  out-of-scope sufficiency (worst per case) by predicted panel:')
            log(pd.crosstab(ood['panel'], ood['h0_swm_meta']).to_string())
    if len(ins) and 'h0_swm_meta' in ins:
        log('  in-scope sufficiency (worst per case) by true diagnosis:')
        log(pd.crosstab(ins['dx'], ins['h0_swm_meta']).to_string())
        ok = pd.Series([panel_correct(t, p) for t, p in zip(ins.dx, ins.panel)], index=ins.index)
        log('  in-scope sufficiency by panel concordance (concordant vs not):')
        log(pd.crosstab(ok, ins['h0_swm_meta']).to_string())
    log('\n  per-seed in-scope case accuracy / panel concordance:')
    for s in seeds:
        df = per_seed[s].copy(); df['stem'] = df['slide_name'].str.replace(r'\.(svs|h5)$', '', regex=True)
        df = df.set_index('stem'); df['dx'] = E['dx']; df['case_id'] = E['case_id']
        df = df[df.dx.isin(CLASSES)]
        gg = df.groupby('case_id'); Cs = gg[PCOLS].mean(); Cs['dx'] = gg['dx'].first()
        Ps = Cs[PCOLS].values; Cs['pred'] = [CLASSES[i] for i in Ps.argmax(1)]; Cs['panel'] = [assign_panel(p) for p in Ps]
        log(f'    seed {s}: acc {100*(Cs.dx == Cs.pred).mean():.1f}%  panel {100*np.mean([panel_correct(t, p) for t, p in zip(Cs.dx, Cs.panel)]):.1f}%  (n={len(Cs)})')
    write(out, 'clinical_ensemble_case_summary', dict(n_cases=len(C), in_scope=len(ins), ood=len(ood),
                                                      ens_in_scope_acc=float((ins.dx == ins.pred).mean()) if len(ins) else None))


def sec_cv(tabs, out, n_boot):
    h('CV  ten-fold patient-level cross-validation: pooled out-of-fold, every patient scored once (R1-6, R2-3)')
    keys = sorted(k for k in tabs if k[0] == CV_FAMILY and k[2] == 'holdout')
    if not keys:
        log('  no cv holdout dumps'); return
    per = []
    for k in keys:
        m = metrics(tabs[k]); m['fold'] = k[1]; per.append(m)
        log(f'  fold {k[1]}: slides {m["n_slides"]}, cases {m["n_cases"]}, slide acc {m["slide_acc"]:.4f}, case acc {m["case_acc"]:.4f}, '
            f'macro-F1 {m["slide_macro_f1"]:.4f}, panel {m["panel_acc"]:.4f}')
    pooled = pd.concat([tabs[k] for k in keys], ignore_index=True)
    dup = pooled['slide_name'].duplicated().sum()
    m = metrics(pooled)
    log(f'  pooled over {len(keys)} folds: {m["n_slides"]} slides ({dup} scored more than once), {m["n_cases"]} cases, {m["n_patients"]} patients')
    for key in ('slide_acc', 'slide_macro_f1', 'slide_macro_auc', 'case_acc', 'case_macro_f1', 'panel_acc'):
        log(f'    {key:16s} {m[key]:.4f}')
    if (pooled['MRN'] != '').any():
        ci = bootstrap_ci(pooled, n_boot, np.random.RandomState(0))
        for key, (lo, hi) in ci.items():
            log(f'    {key:16s} {100*m[key]:5.1f}%  (95% CI {100*lo:.1f} - {100*hi:.1f})')
    log('  per-fold mean +- SD: ' + ', '.join(f'{key} {mean_sd([p[key] for p in per])[0]:.4f}+-{mean_sd([p[key] for p in per])[1]:.4f}'
                                              for key in ('slide_acc', 'case_acc', 'slide_macro_f1', 'panel_acc')))
    write(out, 'cv_pooled', dict(pooled={k: v for k, v in m.items() if not isinstance(v, dict)}, per_fold=per))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dumps', required=True)
    ap.add_argument('--master', default=None)
    ap.add_argument('--clinical-meta', default=None)
    ap.add_argument('--clinical-seed', type=int, default=None, help='clinical section: use this seed alone instead of the 10-seed ensemble (e.g. 446, deployed)')
    ap.add_argument('--clinical-case-table', default=None, help='clinical section: write the per-case table (case_id, dx, pred, conf, panel, sufficiency) here (PHI: keep under phi_data)')
    ap.add_argument('--h5-dir', default=None, help='H-optimus-0 20x feature dir, for patch counts / exclusions')
    ap.add_argument('--fm-root', default='foundation_models', help='to read results.json for the sanity column')
    ap.add_argument('--out', default=None, help='aggregate tables (tsv as .txt, json); no identifiers')
    ap.add_argument('--sections', default=','.join(SECTIONS))
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--boot-seeds', default='', help='comma list; empty = all seeds')
    ap.add_argument('--rep-seed', type=int, default=442)
    ap.add_argument('--pred-ext', default='.csv', help='(tests) extension of the per-slide tables')
    a = ap.parse_args(argv)
    tabs = load_dumps(a.dumps, a.pred_ext)
    log(f'loaded {len(tabs)} tables; families: ' + ', '.join(f'{f} ({len([k for k in tabs if k[0]==f])})' for f in families(tabs)))
    secs = [s.strip() for s in a.sections.split(',') if s.strip()]
    bs = [int(x) for x in a.boot_seeds.split(',') if x.strip()]
    for s in secs:
        try:
            if s == 'headline': sec_headline(tabs, a.out, a.fm_root)
            elif s == 'bootstrap': sec_bootstrap(tabs, a.out, a.n_boot, bs)
            elif s == 'baselines': sec_baselines(tabs, a.out)
            elif s == 'entropy': sec_entropy(tabs, a.out)
            elif s == 'calib': sec_calib(tabs, a.out)
            elif s == 'errors': sec_errors(tabs, a.out)
            elif s == 'cases': sec_cases(tabs, a.out)
            elif s == 'cohort': sec_cohort(tabs, a.out, a.master, a.h5_dir, a.rep_seed)
            elif s == 'backbones': sec_backbones(tabs, a.out)
            elif s == 'holdout': sec_holdout(tabs, a.out)
            elif s == 'clinical': sec_clinical(tabs, a.out, a.clinical_meta, a.rep_seed, a.clinical_seed, a.clinical_case_table)
            elif s == 'cv': sec_cv(tabs, a.out, a.n_boot)
            else: log(f'unknown section {s}')
        except Exception as ex:
            import traceback
            log(f'!! section {s} failed: {ex!r}'); traceback.print_exc()
    return 0


if __name__ == '__main__':
    sys.exit(main())
