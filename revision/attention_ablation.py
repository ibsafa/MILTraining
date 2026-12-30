#!/usr/bin/env python3
"""Attention ablation: accuracy after removing or keeping the patches ranked highest by attention."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FRACS = [0.01, 0.05, 0.10, 0.25, 0.50]
TOPK = [1, 5, 10]


def log(*a):
    print(*a, flush=True)


def stem(name):
    for ext in ('.svs', '.h5'):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def conditions():
    c = ['full'] + [f'rm_top_k{k}' for k in TOPK]
    for f in FRACS:
        c += [f'rm_top_{int(f*100)}', f'rm_rand_{int(f*100)}', f'keep_top_{int(f*100)}']
    return c


def ablate_slide(model, feats, device, rng):
    """feats: torch [N, d] on device. Returns {condition: predicted class index}."""
    import torch
    N = feats.shape[0]
    out = {}
    with torch.no_grad():
        logits, attn = model(feats.unsqueeze(0), return_attention=True)
        out['full'] = int(logits.argmax(1))
        order = torch.argsort(attn.squeeze(0), descending=True)

        def pred(idx):
            if idx.numel() == 0:
                return out['full']
            r = model(feats[idx].unsqueeze(0))
            return int((r[0] if isinstance(r, tuple) else r).argmax(1))

        for k in TOPK:
            keep = order[k:] if N > k else order[:0]
            out[f'rm_top_k{k}'] = pred(keep)
        for f in FRACS:
            n = max(1, int(round(f * N)))
            tag = int(f * 100)
            out[f'rm_top_{tag}'] = pred(order[n:]) if N - n >= 1 else out['full']
            perm = torch.as_tensor(rng.permutation(N), device=feats.device)
            out[f'rm_rand_{tag}'] = pred(perm[n:]) if N - n >= 1 else out['full']
            out[f'keep_top_{tag}'] = pred(order[:n])
    return out


def score_run(model, h5_files, labels, device, h5_dir=None, progress=200):
    import h5py, torch
    preds = defaultdict(list); ys = []
    t0 = time.time()
    for i, (f, y) in enumerate(zip(h5_files, labels)):
        path = f if os.path.isabs(f) or h5_dir is None else os.path.join(h5_dir, f)
        with h5py.File(path, 'r') as hf:
            key = 'features' if 'features' in hf else list(hf.keys())[0]
            x = torch.from_numpy(np.asarray(hf[key][:], dtype=np.float32)).to(device)
        rng = np.random.RandomState(int.from_bytes(stem(os.path.basename(f)).encode()[-4:].ljust(4, b'0'), 'little') % (2**31))
        r = ablate_slide(model, x, device, rng)
        for c, p in r.items():
            preds[c].append(p)
        ys.append(int(y))
        if (i + 1) % progress == 0:
            log(f'    {i + 1}/{len(h5_files)} slides, {time.time() - t0:.0f} s')
    return {c: np.array(v) for c, v in preds.items()}, np.array(ys)


def metrics(preds, ys, n_classes):
    from sklearn.metrics import f1_score
    return {c: dict(acc=float((p == ys).mean()),
                    macro_f1=float(f1_score(ys, p, average='macro', labels=list(range(n_classes)), zero_division=0)),
                    changed=float((p != preds['full']).mean()))
            for c, p in preds.items()}


def load_run(run_dir, device):
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, 'cohort_v2'))
    from dump_predictions import replay_split
    import score_test_by_scanner as S
    args, loaders, class_names, _ = replay_split(run_dir, holdout_needed=False)
    model, ck_classes = S.load_model(os.path.join(run_dir, 'best_model.pt'), device, args)
    ds = loaders['test'].dataset
    labels = [ds.label_dict[os.path.basename(f).replace('.h5', '.svs')] for f in ds.h5_files]
    return model, list(ds.h5_files), labels, class_names, args['random_state']


def load_fixture(split_json, checkpoint, h5_dir, device):
    import torch
    sys.path.insert(0, REPO)
    from modules import GatedMILClassifier
    d = json.load(open(split_json))
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    c = ck.get('model_config', {})
    model = GatedMILClassifier(d_model=c.get('d_model', 1536), num_classes=len(d['class_names']), latent_dim=c.get('latent_dim', 128),
                               dropout=c.get('dropout', 0.0), attention_dropout=c.get('attention_dropout', 0.0))
    model.load_state_dict(ck['model_state_dict']); model.to(device).eval()
    files = [os.path.join(h5_dir, s + '.h5') for s, _ in d['test']]
    labels = [d['class_names'].index(l) for _, l in d['test']]
    return model, files, labels, d['class_names'], d.get('seed', -1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='*', default=[])
    ap.add_argument('--gpu', type=int, default=0, help='-1 for CPU')
    ap.add_argument('--out', default=None)
    ap.add_argument('--max-slides', type=int, default=None)
    ap.add_argument('--split-json', default=None); ap.add_argument('--checkpoint', default=None); ap.add_argument('--h5-dir', default=None)
    a = ap.parse_args(argv)
    import torch
    device = torch.device(f'cuda:{a.gpu}' if a.gpu >= 0 and torch.cuda.is_available() else 'cpu')
    jobs = []
    if a.split_json:
        jobs.append(('fixture', lambda: load_fixture(a.split_json, a.checkpoint, a.h5_dir, device)))
    for pat in a.runs:
        for run_dir in sorted(glob.glob(pat)):
            if os.path.exists(os.path.join(run_dir, 'best_model.pt')):
                jobs.append((run_dir, (lambda rd=run_dir: load_run(rd, device))))
    per_run = {}
    for name, loader in jobs:
        log(f'== {name}')
        model, files, labels, classes, seed = loader()
        if a.max_slides:
            files, labels = files[:a.max_slides], labels[:a.max_slides]
        log(f'  {len(files)} test slides, {len(classes)} classes, seed {seed}')
        preds, ys = score_run(model, files, labels, device)
        m = metrics(preds, ys, len(classes))
        per_run[name] = m
        log('  condition        acc    macro-F1  changed')
        for c in conditions():
            log(f'  {c:15s} {m[c]["acc"]:.4f}  {m[c]["macro_f1"]:.4f}   {m[c]["changed"]:.3f}')
    if len(per_run) > 1:
        log('\n== mean +- SD over runs')
        log('  condition        acc              macro-F1')
        for c in conditions():
            acc = np.array([m[c]['acc'] for m in per_run.values()]); f1 = np.array([m[c]['macro_f1'] for m in per_run.values()])
            log(f'  {c:15s} {acc.mean():.4f}+-{acc.std(ddof=1):.4f}   {f1.mean():.4f}+-{f1.std(ddof=1):.4f}')
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(per_run, open(os.path.join(a.out, 'attention_ablation.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
