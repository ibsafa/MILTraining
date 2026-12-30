#!/usr/bin/env python3
"""Mean-pooled logistic regression and k-nearest-neighbour baselines on the same splits."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
K_GRID = [1, 3, 5, 10, 20, 50]
C_GRID = [0.01, 0.1, 1.0, 10.0]


def log(*a):
    print(*a, flush=True)


def stem(name):
    for ext in ('.svs', '.h5', '.tif', '.tiff', '.ndpi'):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def build_cache(h5_dir, cache_path, workers=8):
    """Mean patch embedding per slide stem -> npz(names, X). Reuses an existing cache."""
    import h5py
    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        log(f'cache: {cache_path} ({len(z["names"])} slides, dim {z["X"].shape[1]})')
        return dict(zip(z['names'].tolist(), z['X']))
    files = sorted(glob.glob(os.path.join(h5_dir, '*.h5')))
    log(f'pooling {len(files)} feature files from {h5_dir} ...')

    def one(f):
        with h5py.File(f, 'r') as hf:
            key = 'features' if 'features' in hf else list(hf.keys())[0]
            d = hf[key]
            n = d.shape[0]
            if n == 0:
                return None
            acc = np.zeros(d.shape[1], dtype=np.float64)
            for s in range(0, n, 8192):
                acc += np.asarray(d[s:s + 8192], dtype=np.float64).sum(0)
            return stem(os.path.basename(f)), (acc / n).astype(np.float32), n

    out, t0 = {}, time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(one, files)):
            if r:
                out[r[0]] = r[1]
            if (i + 1) % 500 == 0:
                log(f'  {i + 1}/{len(files)} files, {time.time() - t0:.0f} s')
    if cache_path:
        names = np.array(sorted(out)); X = np.stack([out[n] for n in names])
        np.savez(cache_path, names=names, X=X)
        log(f'cache written: {cache_path}')
    return out


def split_from_run(run_dir):
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, 'cohort_v2'))
    from dump_predictions import replay_split
    args, loaders, class_names, master = replay_split(run_dir, holdout_needed=False)
    out = {'class_names': class_names, 'h5_dir': args['h5_directory'], 'seed': args['random_state']}
    for name in ('train', 'val', 'test'):
        ds = loaders[name].dataset if loaders.get(name) is not None else None
        if ds is None:
            out[name] = []
            continue
        slides = [stem(os.path.basename(f)) for f in ds.h5_files]
        labels = [ds.label_dict[os.path.basename(f).replace('.h5', '.svs')] for f in ds.h5_files]
        out[name] = list(zip(slides, [class_names[l] for l in labels]))
    if 'case_id' in master.columns:
        m = master.copy(); m['stem'] = m['slide_name'].astype(str).map(stem)
        out['case_of'] = dict(zip(m['stem'], m['case_id'].astype(str)))
    return out


def split_from_json(path):
    d = json.load(open(path))
    return {'class_names': d['class_names'], 'h5_dir': d.get('h5_dir'), 'seed': d.get('seed', -1),
            'train': [tuple(x) for x in d['train']], 'val': [tuple(x) for x in d['val']], 'test': [tuple(x) for x in d['test']],
            'case_of': d.get('case_of', {})}


def xy(pairs, emb, classes):
    keep = [(s, l) for s, l in pairs if s in emb]
    X = np.stack([emb[s] for s, _ in keep]) if keep else np.zeros((0, 1))
    y = np.array([classes.index(l) for _, l in keep])
    return X, y, [s for s, _ in keep], len(pairs) - len(keep)


def fit_knn(Xtr, ytr, Xva, yva):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import normalize
    Xtr_n, Xva_n = normalize(Xtr), normalize(Xva)
    best = None
    for k in K_GRID:
        kk = min(k, len(ytr))
        clf = KNeighborsClassifier(n_neighbors=kk, metric='cosine', weights='distance', algorithm='brute').fit(Xtr_n, ytr)
        acc = float((clf.predict(Xva_n) == yva).mean())
        if best is None or acc > best[0]:
            best = (acc, k, clf)
    return best


def fit_logreg(Xtr, ytr, Xva, yva):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    best = None
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(Xtr), ytr)
        acc = float((clf.predict(sc.transform(Xva)) == yva).mean())
        if best is None or acc > best[0]:
            best = (acc, C, clf, sc)
    return best


def evaluate(name, P, y, classes, slides, case_of):
    from sklearn.metrics import f1_score
    pred = P.argmax(1)
    r = dict(model=name, slide_acc=float((pred == y).mean()),
             slide_macro_f1=float(f1_score(y, pred, average='macro', labels=list(range(len(classes))), zero_division=0)),
             per_class_recall={c: float((pred[y == i] == i).mean()) for i, c in enumerate(classes) if (y == i).any()})
    if case_of:
        groups = defaultdict(list)
        for i, s in enumerate(slides):
            groups[case_of.get(s, s)].append(i)
        cp = np.stack([P[idx].mean(0) for idx in groups.values()]); cy = np.array([y[idx[0]] for idx in groups.values()])
        r['case_acc'] = float((cp.argmax(1) == cy).mean())
        r['case_macro_f1'] = float(f1_score(cy, cp.argmax(1), average='macro', labels=list(range(len(classes))), zero_division=0))
        r['n_cases'] = len(groups)
    return r


def run_one(split, emb, dumps=None):
    classes = split['class_names']
    Xtr, ytr, _, mtr = xy(split['train'], emb, classes)
    Xva, yva, _, mva = xy(split['val'], emb, classes)
    Xte, yte, ste, mte = xy(split['test'], emb, classes)
    log(f'  train {len(ytr)} / val {len(yva)} / test {len(yte)} slides (missing embeddings: {mtr}/{mva}/{mte})')
    if dumps:
        import pandas as pd
        f = glob.glob(os.path.join(dumps, f'*__seed_{split["seed"]}', 'test_predictions.csv'))
        f = [x for x in f if 'hoptimus0_multiseed__' in x]
        if f:
            d = pd.read_csv(f[0], usecols=['slide_name', 'true', 'pred'])
            ds = set(d['slide_name'].astype(str).map(stem))
            same = ds == set(ste)
            log(f'  dump test set: {len(ds)} slides; identical to this split: {same}; ABMIL slide acc on it {float((d.true == d.pred).mean()):.4f}')
    res = []
    acc_k, k, knn = fit_knn(Xtr, ytr, Xva, yva)
    from sklearn.preprocessing import normalize
    P = knn.predict_proba(normalize(Xte))
    r = evaluate('knn', P, yte, classes, ste, split.get('case_of')); r.update(k=k, val_acc=acc_k); res.append(r)
    acc_c, C, lr, sc = fit_logreg(Xtr, ytr, Xva, yva)
    P = lr.predict_proba(sc.transform(Xte))
    r = evaluate('logreg', P, yte, classes, ste, split.get('case_of')); r.update(C=C, val_acc=acc_c); res.append(r)
    maj = np.bincount(ytr, minlength=len(classes)).argmax()
    P = np.zeros((len(yte), len(classes))); P[:, maj] = 1
    r = evaluate('majority', P, yte, classes, ste, split.get('case_of')); r.update(majority_class=classes[maj]); res.append(r)
    prior = np.bincount(ytr, minlength=len(classes)) / len(ytr); pte = np.bincount(yte, minlength=len(classes)) / len(yte)
    res.append(dict(model='prior', slide_acc=float((prior * pte).sum())))
    for r in res:
        log(f'  {r["model"]:9s} slide acc {r["slide_acc"]:.4f}' + (f'  macro-F1 {r["slide_macro_f1"]:.4f}' if 'slide_macro_f1' in r else '') +
            (f'  case acc {r["case_acc"]:.4f}  case macro-F1 {r["case_macro_f1"]:.4f}' if 'case_acc' in r else '') +
            (f'  (k={r["k"]}, val {r["val_acc"]:.3f})' if 'k' in r else '') + (f'  (C={r["C"]}, val {r["val_acc"]:.3f})' if 'C' in r else ''))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='*', default=[], help='run dirs or globs (results.json inside)')
    ap.add_argument('--split-json', nargs='*', default=[], help='(tests) precomputed splits instead of --runs')
    ap.add_argument('--h5-dir', default=None, help='feature dir; default = the run\'s own h5_directory')
    ap.add_argument('--cache', default=None, help='npz cache of mean embeddings (created if missing)')
    ap.add_argument('--dumps', default=None, help='run-2 dump dir, for the identical-test-set check')
    ap.add_argument('--out', default=None)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args(argv)
    splits = []
    for p in a.split_json:
        splits.append(split_from_json(p))
    for pat in a.runs:
        for run_dir in sorted(glob.glob(pat)):
            if os.path.exists(os.path.join(run_dir, 'results.json')):
                log(f'== replaying split of {run_dir}')
                splits.append(split_from_run(run_dir))
    if not splits:
        log('no splits'); return 2
    h5_dir = a.h5_dir or splits[0].get('h5_dir')
    emb = build_cache(h5_dir, a.cache, a.workers)
    allres = defaultdict(list)
    for sp in splits:
        log(f'== seed {sp["seed"]}')
        for r in run_one(sp, emb, a.dumps):
            allres[r['model']].append(r)
    log('\n== mean +- SD over splits')
    summary = {}
    for m, rs in allres.items():
        row = {}
        for key in ('slide_acc', 'slide_macro_f1', 'case_acc', 'case_macro_f1'):
            v = np.array([r[key] for r in rs if key in r])
            if len(v):
                row[key] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0)
        log(f'  {m:9s} ' + '  '.join(f'{k} {mu:.4f}+-{sd:.4f}' for k, (mu, sd) in row.items()) +
            (f'  k chosen {sorted(r["k"] for r in rs)}' if 'k' in rs[0] else '') + (f'  C chosen {sorted(r["C"] for r in rs)}' if 'C' in rs[0] else ''))
        if 'per_class_recall' in rs[0]:
            classes = sorted({c for r in rs for c in r['per_class_recall']})
            log('            per-class recall: ' + ', '.join(f'{c} {np.mean([r["per_class_recall"][c] for r in rs if c in r["per_class_recall"]]):.3f}' for c in classes))
        summary[m] = row
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump({'summary': summary, 'per_split': {m: rs for m, rs in allres.items()}}, open(os.path.join(a.out, 'meanpool_baselines.json'), 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    sys.exit(main())
