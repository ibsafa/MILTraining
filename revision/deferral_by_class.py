#!/usr/bin/env python3
"""Confidence-based deferral by diagnostic category."""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.getcwd(), 'revision'))
import analysis as A

DUMPS = 'outputs/dumps'
GROUPS = [('AITL+ALCL', ['AITL', 'ALCL']), ('AITL+ALCL+BL', ['AITL', 'ALCL', 'BL']), ('FL+DLBCL', ['FL', 'DLBCL'])]


def pct(num, den):
    return '%5.1f' % (100.0 * num / den) if den else '   - '


def load(dumps, ext, family):
    """Pooled test slides and cases of one family, read without the other families' tables."""
    import glob
    S, C = [], []
    for f in sorted(glob.glob(os.path.join(dumps, family + '__seed_*', 'test_predictions' + ext))):
        seed = int(os.path.basename(os.path.dirname(f)).split('__seed_')[1])
        te = pd.read_csv(f, dtype={'MRN': str, 'case_id': str, 'slide_name': str})
        for c in ('MRN', 'case_id'):
            te[c] = te[c].fillna('').astype(str) if c in te else ''
        te['correct'] = te['pred'] == te['true']
        dc = A.cases_from_slides(te)
        dc['correct'] = dc['pred'] == dc['true']
        dc['panel_ok'] = [A.panel_correct(t, p) for t, p in zip(dc['true'], dc['panel'])]
        S.append(te.assign(seed=seed))
        C.append(dc.assign(seed=seed))
    if not S:
        sys.exit('no test tables for %s under %s' % (family, dumps))
    return pd.concat(S, ignore_index=True), pd.concat(C, ignore_index=True), len(S)


def table(S, C, thresholds):
    print('\nDEFERRAL TABLE (pooled over the test splits)')
    print('  thr   slides_deferred%  slide_acc_retained%  slide_errors_captured%  |  cases_deferred%  case_acc_retained%'
          '  panel_conc_retained%  case_errors_captured%  panel_errors_captured%')
    print('  none        0.0             %s                  0.0           |        0.0            %s              %s'
          '                 0.0                    0.0' % (pct(S.correct.sum(), len(S)), pct(C.correct.sum(), len(C)), pct(C.panel_ok.sum(), len(C))))
    for t in thresholds:
        ds, dc = S.conf < t, C.conf < t
        print('  %.1f       %s             %s                %s           |       %s            %s              %s'
              '               %s                  %s' % (
                  t, pct(ds.sum(), len(S)), pct(S.correct[~ds].sum(), (~ds).sum()), pct((~S.correct[ds]).sum(), (~S.correct).sum()),
                  pct(dc.sum(), len(C)), pct(C.correct[~dc].sum(), (~dc).sum()), pct(C.panel_ok[~dc].sum(), (~dc).sum()),
                  pct((~C.correct[dc]).sum(), (~C.correct).sum()), pct((~C.panel_ok[dc]).sum(), (~C.panel_ok).sum())))


def by_class(D, level, thresholds, panel):
    rows = [(c, [c]) for c in A.CLASSES] + GROUPS + [('all', A.CLASSES)]
    for t in thresholds:
        print('\n%s level, threshold %.1f (pooled over the test splits; n counts a %s once per split it is tested in)' % (level, t, level.lower()))
        print('  category        n   deferred%%   misclassified   of_those_deferred%%%s' % ('   panel_errors   of_those_deferred%' if panel else ''))
        for name, cls in rows:
            d = D[D['true'].isin(cls)]
            low = d.conf < t
            wrong = ~d.correct
            line = '  %-13s %5d    %s        %5d            %s' % (name, len(d), pct(low.sum(), len(d)), wrong.sum(), pct((wrong & low).sum(), wrong.sum()))
            if panel:
                bad = ~d.panel_ok
                line += '           %5d            %s' % (bad.sum(), pct((bad & low).sum(), bad.sum()))
            print(line)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--dumps', default=DUMPS)
    ap.add_argument('--family', default=A.HOPT_FAMILY)
    ap.add_argument('--thresholds', default='0.5,0.6,0.7,0.8')
    ap.add_argument('--pred-ext', default='.csv', help='(tests) extension of the per-slide tables')
    a = ap.parse_args(argv)
    thresholds = [float(x) for x in a.thresholds.split(',') if x.strip()]
    S, C, n = load(a.dumps, a.pred_ext, a.family)
    print('%s: %d test splits, %d slide rows, %d case rows' % (a.family, n, len(S), len(C)))
    table(S, C, thresholds)
    by_class(S, 'SLIDE', thresholds, panel=False)
    by_class(C, 'CASE', thresholds, panel=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
