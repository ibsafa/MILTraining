#!/usr/bin/env python3
"""Builds additional supplementary figures from the analysis outputs."""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

SEEDS = list(range(442, 452))
STRATEGIES = ['Entropy-weighted', 'Max pooling', 'Mean pooling', 'Majority vote']
COLORS = ['#2787BD', '#E8AE27', '#25AB89', '#D38DB3']


def save(df, out, name):
    df.to_csv(os.path.join(out, name + '.txt'), sep='\t', index=False)
    print(f'wrote {name}.txt ({len(df)} rows)')


def suppfig1(agg_path, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'Liberation Serif', 'DejaVu Serif'],
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    T = pd.read_csv(agg_path, sep='\t')
    mean = {s: [float(str(v).split('±')[0]) for v in T[s]] for s in STRATEGIES}
    x = np.arange(len(T)); w = 0.18
    fig, ax = plt.subplots(figsize=(9.9, 4.4))
    for k, (s, c) in enumerate(zip(STRATEGIES, COLORS)):
        ax.bar(x + (k - 1.5) * w, mean[s], w, color=c, label=s)
    ax.set_xticks(x); ax.set_xticklabels(T['model'], rotation=15, ha='right', fontsize=9)
    ax.set_ylim(60, 90); ax.set_ylabel('Case-level Accuracy (%)', fontsize=10)
    ax.tick_params(axis='y', labelsize=8)
    ax.set_title('Case-level aggregation method comparison across foundation models', fontsize=11, fontweight='bold')
    ax.legend(loc='upper right', frameon=False, fontsize=11)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'suppfig1_aggregation.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('wrote suppfig1_aggregation.png/.pdf')
    return T


def training_config(runs, out):
    args = {}
    for s in SEEDS:
        p = os.path.join(runs, f'seed_{s}', 'results.json')
        if os.path.exists(p):
            args[s] = json.load(open(p))['args']
    if not args:
        print('training_config: no results.json found'); return
    ignore = {'random_state', 'output_dir', 'gpu_device'}
    keys = [k for k in next(iter(args.values())) if k not in ignore]
    differ = [k for k in keys if len({json.dumps(a.get(k)) for a in args.values()}) > 1]
    print(f'training_config: {len(args)} splits; settings that differ between splits: {differ or "none"}')
    a = next(iter(args.values()))
    logs = [open(os.path.join(runs, f'seed_{s}.log'), errors='replace').read() for s in args if os.path.exists(os.path.join(runs, f'seed_{s}.log'))]
    ce = sum('Using Cross Entropy Loss' in t for t in logs)
    assert a['phase1_loss_type'] == a['phase2_loss_type'] == 'cross_entropy' and ce == len(logs), 'loss is not plain cross-entropy in every split'
    assert not a['use_lr_scheduler'] and not a['use_two_phase_scheduler'], 'a scheduler was on'
    off = [k for k in ('enable_synthetic_bags', 'enable_emb_augmenter', 'enable_plateau_class_weighting', 'enable_adaptive_class_weighting') if a.get(k)]
    assert not off, f'unexpected options on: {off}'
    train = 1 - a['val_split'] - a['test_split']
    rows = [
        ('Patch encoder', 'H-optimus-0, frozen; 1,536-dimensional patch embeddings'),
        ('Aggregator', f'gated attention-based multiple-instance learning, attention hidden dimension {a["latent_dim"]}'),
        ('Dropout', f'{a["dropout"]} before the classifier; {a["attention_dropout"]} in the attention branch'),
        ('Normalization layers', 'batch normalization off' if not a['use_batch_norm'] else 'batch normalization on'),
        ('Optimizer', 'Adam'),
        ('Learning rate', f'{a["learning_rate"]:g}, constant (no scheduler)'),
        ('Weight decay', f'{a["weight_decay"]:g}'),
        ('Loss', 'cross-entropy, unweighted, no label smoothing'),
        ('Epochs', f'{a["num_epochs"]}'),
        ('Batch size', f'{a["batch_size"]} slides; batches grouped by patch count ({a["stratification_bins"]} bins)'),
        ('Patches per slide, training', f'slides with fewer than {a["min_patches"]} patches excluded; slides with more than {a["max_patches"]:,} contribute a new random subset of {a["max_patches"]:,} at every epoch'),
        ('Patches per slide, validation during training', f'at most {a["max_patches"]:,}, resampled at every epoch' if a['enable_val_epoch_sampling'] and not a['enable_full_slide_validation'] else 'all patches'),
        ('Patches per slide, final evaluation', 'all patches, one slide per batch' if a['enable_full_slide_final_eval'] else f'at most {a["max_patches"]:,}'),
        ('Checkpoint selection', 'epoch with the highest validation accuracy'),
        ('Data split', f'patient level, {train:.0%} / {a["val_split"]:.0%} / {a["test_split"]:.0%} training / validation / test, stratified by diagnosis; {len(args)} repeated random splits'),
        ('Class balancing', 'none (no class weights, no resampling)'),
        ('Synthetic bags, embedding augmentation', 'not used'),
    ]
    save(pd.DataFrame(rows, columns=['setting', 'value']), out, 'supptab_training_config')


def checkpoint_selection(runs, out):
    rows = []
    for i, s in enumerate(SEEDS, 1):
        p = os.path.join(runs, f'seed_{s}.log')
        if not os.path.exists(p):
            continue
        t = open(p, errors='replace').read()
        acc = [float(v) for v in re.findall(r'Val Loss: [\d.]+ \| Val Acc: ([\d.]+)', t)]
        f1 = [float(v) for v in re.findall(r'Val F1 \(Macro\): ([\d.]+)', t)]
        n = min(len(acc), len(f1))
        acc, f1 = np.array(acc[:n]), np.array(f1[:n])
        ea, ef = int(acc.argmax()), int(f1.argmax())
        saved = len(re.findall(r'Saved best model', t))
        rows.append(dict(split=i, epochs=n, epoch_by_accuracy=ea + 1, val_acc=acc[ea], val_macro_f1=f1[ea],
                         epoch_by_macro_f1=ef + 1, val_acc_at_f1_epoch=acc[ef], val_macro_f1_at_f1_epoch=f1[ef],
                         macro_f1_forgone=f1[ef] - f1[ea], accuracy_forgone=acc[ea] - acc[ef], same_epoch=ea == ef, _saved=saved))
    if not rows:
        print('checkpoint_selection: no logs found'); return
    D = pd.DataFrame(rows)
    print(f'checkpoint_selection: same epoch in {int(D.same_epoch.sum())} of {len(D)} splits; among the others macro-F1 forgone '
          f'mean {D.loc[~D.same_epoch, "macro_f1_forgone"].mean():.3f} (max {D.macro_f1_forgone.max():.3f}), accuracy forgone by macro-F1 '
          f'selection mean {D.loc[~D.same_epoch, "accuracy_forgone"].mean():.3f} (max {D.accuracy_forgone.max():.3f}); '
          f'over all splits {D.macro_f1_forgone.mean():.3f} / {D.accuracy_forgone.mean():.3f}')
    T = D.drop(columns=['_saved']).copy()
    for c in ('val_acc', 'val_acc_at_f1_epoch', 'accuracy_forgone'):
        T[c] = (100 * T[c]).map('{:.1f}'.format)
    for c in ('val_macro_f1', 'val_macro_f1_at_f1_epoch', 'macro_f1_forgone'):
        T[c] = T[c].map('{:.3f}'.format)
    T['same_epoch'] = T['same_epoch'].map({True: 'yes', False: 'no'})
    save(T, out, 'supptab_checkpoint_selection')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--aggregation', help='supptab_aggregation.txt from make_figures_tables.py')
    ap.add_argument('--runs', help='hoptimus0_multiseed directory with seed_<S>/results.json and seed_<S>.log')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.aggregation:
        suppfig1(a.aggregation, a.out)
    if a.runs:
        training_config(a.runs, a.out)
        checkpoint_selection(a.runs, a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
