#!/usr/bin/env python3
"""Compares training configurations on the same splits."""
import argparse
import glob
import json
import os
import sys

import numpy as np


def case_metrics(r):
    """Return {aggregation_name: accuracy} for the test set if the trainer stored them."""
    out = {}
    for key in ('test_case_aggregation', 'case_aggregation', 'test_case_metrics', 'case_metrics'):
        blk = r.get(key)
        if isinstance(blk, dict):
            for name, v in blk.items():
                if isinstance(v, dict) and 'accuracy' in v:
                    out[name] = float(v['accuracy'])
    tm = r.get('test_metrics', {})
    for k, v in tm.items():
        if 'case' in k.lower() and isinstance(v, (int, float)):
            out[k] = float(v)
    return out


def load(d):
    rows = {}
    for f in sorted(glob.glob(os.path.join('foundation_models', d, 'seed_*', 'results.json'))):
        seed = int(os.path.basename(os.path.dirname(f)).split('_')[1])
        r = json.load(open(f))
        t = r.get('test_metrics', {})
        rows[seed] = dict(acc=t.get('accuracy'), f1=t.get('f1_macro'), auc=t.get('roc_auc_macro'), case=case_metrics(r))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='*', default=['hoptimus0_rev_masked', 'hoptimus0_rev_fixed'])
    ap.add_argument('--ref', default='hoptimus0_multiseed')
    a = ap.parse_args(argv)
    ref = load(a.ref)
    print('top-level keys of one results.json:', list(json.load(open(glob.glob(os.path.join('foundation_models', a.ref, 'seed_*', 'results.json'))[0])).keys()))
    for arm in a.arms:
        rows = load(arm)
        seeds = sorted(set(rows) & set(ref))
        if not seeds:
            print('==', arm, ': no finished seeds yet'); continue
        print('==', arm, 'vs', a.ref, '| seeds', seeds)
        print('  seed   arm acc  ref acc |  arm F1  ref F1 |  arm AUC  ref AUC | case (arm / ref)')
        for s in seeds:
            x, y = rows[s], ref[s]
            cs = '  '.join('%s %.3f/%.3f' % (k, x['case'].get(k, float('nan')), y['case'].get(k, float('nan'))) for k in sorted(x['case']))
            print('  %d   %.4f  %.4f  |  %.4f  %.4f  |  %.4f  %.4f  | %s' % (s, x['acc'], y['acc'], x['f1'], y['f1'], x['auc'] or float('nan'), y['auc'] or float('nan'), cs))
        for m in ('acc', 'f1', 'auc'):
            xa = np.array([rows[s][m] for s in seeds], float); ya = np.array([ref[s][m] for s in seeds], float)
            d = xa - ya
            print('  %s: arm %.4f+-%.4f  ref %.4f+-%.4f  paired diff %+.4f+-%.4f (n=%d)' % (m, xa.mean(), xa.std(ddof=1) if len(xa) > 1 else 0, ya.mean(), ya.std(ddof=1) if len(ya) > 1 else 0, d.mean(), d.std(ddof=1) if len(d) > 1 else 0, len(d)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
