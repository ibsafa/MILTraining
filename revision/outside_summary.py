#!/usr/bin/env python3
"""Summarises model performance on slides prepared at outside laboratories."""
import glob, os, re
import numpy as np, pandas as pd
R = os.environ.get('HATS_ROOT', ''); PHI = R + 'data'; DUMPS = PHI + '/revision/dumps'; OUT = PHI + '/revision/outside'
C = ['AITL', 'ALCL', 'BL', 'CHL', 'CLL', 'DLBCL', 'FL', 'MCL', 'MZL', 'PCN']; DEPLOYED = 446
PANEL = dict(FL='1', DLBCL='1', BL='1', MZL='2', MCL='2', CLL='2', AITL='AITL', ALCL='ALCL', CHL='CHL', PCN='PCN')
PC = ['p_' + c for c in C]
stem = lambda s: re.sub(r'\.(svs|h5|tif|tiff|ndpi)$', '', os.path.basename(str(s)))


def rule(p):
    o = np.argsort(-p); t = C[o[0]]
    return PANEL[t] if t != 'FL' else ('2' if C[o[1]] in ('MZL', 'CLL', 'MCL') else '1')


def cases(t):
    """One row per slide -> per case: mean of the slide probabilities, true category."""
    t = t[t['true'].isin(C)]; g = t.groupby('case_id')
    return t, g[PC].mean().values, g['true'].first().values


def metrics(t):
    t, Q, y = cases(t)
    pred = np.array([C[int(q.argmax())] for q in Q]); conf = Q.max(1); hit = pred == y
    ok = np.array([rule(q) in ({'1', '2'} if v == 'FL' else {PANEL[v]}) for q, v in zip(Q, y)])
    f1 = []
    for c in C:
        tp = ((pred == c) & (y == c)).sum(); fp = ((pred == c) & (y != c)).sum(); fn = ((pred != c) & (y == c)).sum()
        if (y == c).sum(): f1.append(2 * tp / max(1, 2 * tp + fp + fn))
    slide_hit = np.array(C)[t[PC].values.argmax(1)] == t['true'].values
    m = {'slide accuracy': slide_hit.mean(), 'case accuracy': hit.mean(), 'case macro-F1': float(np.mean(f1)), 'panel concordance': ok.mean(),
         'deferred (conf < 0.6)': (conf < .6).mean(), 'accuracy if not deferred': hit[conf >= .6].mean() if (conf >= .6).any() else np.nan}
    for c in C: m['recall ' + c] = hit[y == c].mean() if (y == c).any() else np.nan
    for c in C: m['panel ' + c] = ok[y == c].mean() if (y == c).any() else np.nan
    for c in C: m['n correct ' + c] = float(hit[y == c].sum()) if (y == c).any() else np.nan
    for c in C: m['n panel ok ' + c] = float(ok[y == c].sum()) if (y == c).any() else np.nan
    m['n panel ok all'] = float(ok.sum()); m['n correct all'] = float(hit.sum())
    return m, {c: int((y == c).sum()) for c in C}, len(y), len(t)


def load(name):
    o = {}
    for f in sorted(glob.glob('%s/hoptimus0_multiseed__seed_*/%s_predictions.csv' % (DUMPS, name))):
        t = pd.read_csv(f, dtype={'case_id': str, 'slide_name': str, 'true': str}); t['case_id'] = t.case_id.fillna(t.slide_name)
        if name == 'outside' and 'n_patches' in t:
            SMALL[0] = int((t.n_patches < 50).sum()); t = t[t.n_patches >= 50]
        o[int(re.search(r'seed_(\d+)', f).group(1))] = t
    return o


SMALL = [0]


def ms(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return '   n/a       ' if not len(v) else '%.3f +- %.3f' % (v.mean(), v.std(ddof=1) if len(v) > 1 else 0)


def main():
    he = pd.read_csv(OUT + '/he_slides.csv', dtype=str); out = load('outside'); test = load('test')
    if not out: print('no outside predictions yet'); return
    t0 = next(iter(out.values())); he['scored'] = he.mount.map(stem).isin(set(t0.slide_name.map(stem)))
    print('H&E slides chosen: %d in %d cases | with features and a prediction: %d in %d cases (the rest: too little tissue or not readable)'
          % (len(he), he.acc.nunique(), he.scored.sum(), he.acc[he.scored].nunique()))
    print('slides with features but fewer than 50 patches, excluded as in the paper: %d' % SMALL[0])
    print('patches per scored slide: median %d, 10th percentile %d' % (t0.n_patches.median(), t0.n_patches.quantile(.1)))
    M = {s: metrics(t) for s, t in out.items()}; T = {s: metrics(t)[0] for s, t in test.items()}; S = sorted(M); first = M[S[0]]
    print('\nOUTSIDE CASES: %d cases, %d slides, scored by %d models (the splits of the submitted model)' % (first[2], first[3], len(S)))
    print('cases per category: ' + ', '.join('%s %d' % (c, first[1][c]) for c in C))
    print('\n%-26s %-17s %-11s %s' % ('', 'outside, models', 'model %d' % DEPLOYED, 'own test sets (paper)'))
    for k in first[0]:
        d = M[DEPLOYED][0][k] if DEPLOYED in M else np.nan
        print('%-26s %-17s %-11s %s' % (k, ms([M[s][0][k] for s in S]), 'n/a' if np.isnan(d) else '%.3f' % d, ms([T[s][k] for s in sorted(T)])))
    if DEPLOYED in out:
        _, Q, y = cases(out[DEPLOYED]); p = np.array([C[int(q.argmax())] for q in Q])
        print('\nmodel %d, outside cases: true category (rows) by predicted (columns)' % DEPLOYED)
        print(pd.crosstab(pd.Series(y, name='true'), pd.Series(p, name='pred')).reindex(index=C, columns=C, fill_value=0).to_string())
        k = int((p == y).sum()); N = len(y); z = 1.96; c = (k / N + z * z / (2 * N)) / (1 + z * z / N)
        h = z * np.sqrt(k / N * (1 - k / N) / N + z * z / (4 * N * N)) / (1 + z * z / N)
        print('case accuracy %d of %d = %.1f%% (95%% Wilson interval %.1f to %.1f)' % (k, N, 100 * k / N, 100 * (c - h), 100 * (c + h)))
    print('\nOUTSIDE TEST DONE')


if __name__ == '__main__':
    main()
