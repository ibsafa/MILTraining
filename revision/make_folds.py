#!/usr/bin/env python3
"""Creates patient-level cross-validation folds stratified by diagnosis."""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--master', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--seed', type=int, default=442)
    a = ap.parse_args(argv)
    from sklearn.model_selection import StratifiedKFold
    M = pd.read_csv(a.master, dtype=str)
    pat = M.groupby('MRN')['diagnosis'].agg(lambda x: x.value_counts().index[0]).reset_index()
    skf = StratifiedKFold(n_splits=a.k, shuffle=True, random_state=a.seed)
    os.makedirs(a.out, exist_ok=True)
    print(f'{len(M)} slides, {M.case_id.nunique()} cases, {len(pat)} patients -> {a.k} folds (seed {a.seed})')
    for k, (_, te) in enumerate(skf.split(pat['MRN'], pat['diagnosis'])):
        mrns = set(pat.iloc[te]['MRN'])
        s = M[M.MRN.isin(mrns)]
        path = os.path.join(a.out, f'fold_{k}.txt')
        with open(path, 'w') as f:
            f.write(f'# fold {k} of {a.k}, {len(mrns)} patients, {s.case_id.nunique()} cases, {len(s)} slides\n')
            f.write('\n'.join(s['slide_name'].astype(str)) + '\n')
        print(f'  fold {k}: {len(mrns)} patients, {s.case_id.nunique()} cases, {len(s)} slides; '
              + ', '.join(f'{c} {n}' for c, n in sorted(s.diagnosis.value_counts().items())))
    return 0


if __name__ == '__main__':
    sys.exit(main())
