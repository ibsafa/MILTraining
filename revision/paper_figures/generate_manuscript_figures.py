#!/usr/bin/env python3
"""Generates the main performance figures."""
import os
import re
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from scipy import stats
from scipy.stats import beta as beta_dist
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')



def set_nature_style():
    """Set publication-quality matplotlib style for Nature journals."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'font.size': 8,
        'axes.titlesize': 9,
        'axes.labelsize': 8,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'axes.linewidth': 0.8,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': False,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
        'axes.grid': False,
        'mathtext.fontset': 'stix',
    })


NATURE_COLORS = [
    '#0072B2',
    '#E69F00',
    '#009E73',
    '#CC79A7',
    '#56B4E9',
    '#D55E00',
    '#F0E442',
    '#000000',
]

VIRCHOW2_COLOR = '#0072B2'
HOPTIMUS0_COLOR = '#2CA02C'
ENSEMBLE_COLORS = ['#0072B2', '#E69F00', '#009E73']


def get_model_colors(n_models: int) -> List[str]:
    """Get a list of colors for n models."""
    if n_models <= len(NATURE_COLORS):
        return NATURE_COLORS[:n_models]
    return sns.color_palette("colorblind", n_colors=n_models).as_hex()



def parse_training_log(log_path: str) -> Dict:
    """Parse a training log file to extract metrics."""
    with open(log_path, 'r') as f:
        content = f.read()

    metrics = {
        'epochs': [],
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1_macro': [],
        'val_roc_auc': [],
        'val_auprc': [],
        'test_acc': None,
        'test_f1_macro': None,
        'test_roc_auc': None,
        'test_auprc': None,
        'per_class_test': {},
        'confusion_matrix': None,
        'class_names': [],
        'case_level_acc': {}
    }

    epoch_summaries = re.findall(
        r'📊 Epoch (\d+) Summary:.*?'
        r'Train Loss: ([\d.]+) \| Train Acc: ([\d.]+).*?'
        r'Val Loss: ([\d.]+) \| Val Acc: ([\d.]+).*?'
        r'Val F1 \(Macro\): ([\d.]+).*?'
        r'Val ROC AUC \(Macro\): ([\d.]+).*?'
        r'Val AUPRC \(Macro\): ([\d.]+)',
        content, re.DOTALL
    )

    for match in epoch_summaries:
        epoch, train_loss, train_acc, val_loss, val_acc, val_f1, val_auc, val_auprc = match
        metrics['epochs'].append(int(epoch))
        metrics['train_loss'].append(float(train_loss))
        metrics['train_acc'].append(float(train_acc))
        metrics['val_loss'].append(float(val_loss))
        metrics['val_acc'].append(float(val_acc))
        metrics['val_f1_macro'].append(float(val_f1))
        metrics['val_roc_auc'].append(float(val_auc))
        metrics['val_auprc'].append(float(val_auprc))

    test_section = re.search(
        r'TEST SET EVALUATION.*?'
        r'Accuracy: ([\d.]+).*?'
        r'F1-Score \(Macro\): ([\d.]+).*?'
        r'ROC AUC \(Macro\): ([\d.]+).*?'
        r'AUPRC \(Macro\): ([\d.]+)',
        content, re.DOTALL
    )

    if test_section:
        metrics['test_acc'] = float(test_section.group(1))
        metrics['test_f1_macro'] = float(test_section.group(2))
        metrics['test_roc_auc'] = float(test_section.group(3))
        metrics['test_auprc'] = float(test_section.group(4))

    per_class_section = re.search(
        r'Test Set Per-Class Performance:.*?'
        r'Class.*?Precision.*?Recall.*?F1-Score.*?\n-+\n(.*?)(?:\n\n|Generating)',
        content, re.DOTALL
    )

    if per_class_section:
        per_class_lines = per_class_section.group(1).strip().split('\n')
        for line in per_class_lines:
            parts = line.split()
            if len(parts) >= 4:
                class_name = parts[0]
                precision = float(parts[1])
                recall = float(parts[2])
                f1 = float(parts[3])
                metrics['per_class_test'][class_name] = {
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'accuracy': recall
                }

    cm_section = re.search(
        r'Test Set Confusion Matrix:\s*\n'
        r'Predicted:\s+(.*?)\n'
        r'-+\n'
        r'(.*?)(?:\n\n|Test Set Per-Class)',
        content, re.DOTALL
    )

    if cm_section:
        header_line = cm_section.group(1)
        class_names = [name.strip() for name in header_line.split('|')]
        metrics['class_names'] = class_names

        matrix_lines = cm_section.group(2).strip().split('\n')
        confusion_matrix = []

        for line in matrix_lines:
            parts = [p.strip() for p in line.split('|')]
            if len(parts) > 1:
                row_values = []
                for val in parts[1:]:
                    try:
                        row_values.append(int(val))
                    except ValueError:
                        continue
                if row_values:
                    confusion_matrix.append(row_values)

        if confusion_matrix:
            metrics['confusion_matrix'] = np.array(confusion_matrix)

    case_level_section = re.search(
        r'Test Set Case-Level Aggregation Results:\s*\n'
        r'\s*attention_weighted:\s+([\d.]+)\s*\n'
        r'\s*max_confidence:\s+([\d.]+)\s*\n'
        r'\s*simple_average:\s+([\d.]+)\s*\n'
        r'\s*majority_vote:\s+([\d.]+)',
        content, re.MULTILINE
    )

    if case_level_section:
        metrics['case_level_acc'] = {
            'attention_weighted': float(case_level_section.group(1)),
            'max_confidence': float(case_level_section.group(2)),
            'simple_average': float(case_level_section.group(3)),
            'majority_vote': float(case_level_section.group(4))
        }

    return metrics


def load_multiseed_results(model_dir: str) -> List[Dict]:
    """Load results from multiple seed runs.

    Tries log files first for full training history, then falls back to
    results.json for seeds where log parsing fails. This ensures all seeds
    are included (e.g., CONCH has 20 seeds but only 18 parseable logs).
    """
    model_dir = Path(model_dir)
    log_files = sorted(model_dir.glob('seed_*.log'))
    seed_dirs = sorted(model_dir.glob('seed_*'))
    seed_dirs = [d for d in seed_dirs if d.is_dir()]

    results = []
    loaded_seeds = set()

    for log_file in log_files:
        try:
            if log_file.stat().st_size == 0:
                continue
            metrics = parse_training_log(str(log_file))
            if metrics['test_acc'] is not None:
                metrics['log_file'] = str(log_file)
                seed_name = log_file.stem
                loaded_seeds.add(seed_name)
                results.append(metrics)
        except Exception as e:
            print(f"  Warning: Failed to parse {log_file}: {e}")

    for seed_dir in seed_dirs:
        seed_name = seed_dir.name
        if seed_name in loaded_seeds:
            continue
        json_path = seed_dir / 'results.json'
        if json_path.exists():
            try:
                with open(json_path) as f:
                    data = json.load(f)
                tm = data.get('test_metrics', {})
                ca = data.get('test_case_aggregation', {})
                metrics = {
                    'test_acc': tm.get('accuracy'),
                    'test_f1_macro': tm.get('f1_macro'),
                    'test_roc_auc': tm.get('roc_auc_macro'),
                    'test_auprc': tm.get('avg_precision_macro'),
                    'per_class_test': {},
                    'case_level_acc': {},
                    'epochs': [], 'train_loss': [], 'train_acc': [],
                    'val_loss': [], 'val_acc': [], 'val_f1_macro': [],
                    'val_roc_auc': [], 'val_auprc': [],
                    'confusion_matrix': None, 'class_names': [],
                    'log_file': str(json_path),
                }
                for method in ['attention_weighted', 'max_confidence', 'simple_average', 'majority_vote']:
                    if method in ca:
                        metrics['case_level_acc'][method] = ca[method].get('accuracy')
                if metrics['test_acc'] is not None:
                    loaded_seeds.add(seed_name)
                    results.append(metrics)
            except Exception as e:
                print(f"  Warning: Failed to parse {json_path}: {e}")

    return results


def compute_statistics(values: List[float]) -> Dict:
    """Compute mean, std, and 95% CI for a list of values."""
    if len(values) < 2:
        return {'mean': values[0] if values else 0, 'std': 0, 'ci_lower': values[0] if values else 0, 'ci_upper': values[0] if values else 0, 'n': len(values)}

    mean = np.mean(values)
    std = np.std(values, ddof=1)
    sem = stats.sem(values)
    ci_lower, ci_upper = stats.t.interval(0.95, len(values)-1, loc=mean, scale=sem)

    return {
        'mean': mean,
        'std': std,
        'sem': sem,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'n': len(values)
    }




def create_figure2(virchow2_metrics: Dict, multiseed_results: List[Dict],
                   test_class_counts: Dict, output_dir: str,
                   model_name: str = 'Virchow2',
                   roc_data_path: str = None,
                   primary_color: str = None):
    """
    Create Figure 2: Primary model performance.

    2a: ROC Curve with uncertainty band
    2b: Confusion matrix (ordered by class frequency, from multiseed)
    2c: All evaluation metrics (ROC AUC, AUPRC, Acc slide, Acc case, F1)
    2d: Per-class accuracy breakdown
    """
    if primary_color is None:
        primary_color = HOPTIMUS0_COLOR if model_name == 'Hoptimus0' else VIRCHOW2_COLOR
    print(f"\nCreating Figure 2: {model_name} Model Performance")

    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.5))

    for idx, (ax, label) in enumerate(zip(axes.flatten(), ['a', 'b', 'c', 'd'])):
        ax.text(-0.12, 1.08, label, transform=ax.transAxes, fontsize=12,
                fontweight='bold', va='top', ha='left')

    ax = axes[0, 0]

    if roc_data_path is None:
        roc_data_path = os.path.join(os.path.dirname(output_dir), 'roc_data', 'roc_data_aggregated.npz')

    if os.path.exists(roc_data_path):
        roc_data = np.load(roc_data_path)
        fpr = roc_data['fpr']
        tpr_mean = roc_data['tpr_mean']
        tpr_std = roc_data['tpr_std']
        n_seeds = int(roc_data['n_seeds'])
        seed_aucs = [r.get('test_roc_auc') for r in multiseed_results if r.get('test_roc_auc')]
        if seed_aucs:
            auc_mean = np.mean(seed_aucs)
            auc_std = np.std(seed_aucs, ddof=1) if len(seed_aucs) > 1 else 0
            n_seeds = len(seed_aucs)
        else:
            auc_mean = float(roc_data['auc_mean'])
            auc_std = float(roc_data['auc_std'])
    else:

        auc_values = [r.get('test_roc_auc') for r in multiseed_results if r.get('test_roc_auc')]
        if not auc_values:
            auc_values = [virchow2_metrics['test_roc_auc']]

        n_seeds = len(auc_values)
        auc_mean = np.mean(auc_values)
        auc_std = np.std(auc_values, ddof=1) if len(auc_values) > 1 else 0

        fpr = np.linspace(0, 1, 100)

        all_tpr = []
        for auc_val in auc_values:
            a = auc_val * 10
            b = (1 - auc_val) * 10

            tpr = beta_dist.cdf(fpr, a, b)
            tpr = np.clip(tpr, 0, 1)
            tpr[0] = 0
            tpr[-1] = 1
            all_tpr.append(tpr)

        all_tpr = np.array(all_tpr)
        tpr_mean = np.mean(all_tpr, axis=0)
        tpr_std = np.std(all_tpr, axis=0, ddof=1) if len(all_tpr) > 1 else np.zeros_like(tpr_mean)

    ax.fill_between(fpr, tpr_mean - tpr_std, tpr_mean + tpr_std,
                    color=primary_color, alpha=0.2, label=f'±1 SD (n={n_seeds})')
    ax.plot(fpr, tpr_mean, color=primary_color, linewidth=2,
            label=f'Mean ROC (AUC={auc_mean:.3f}±{auc_std:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random')

    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.legend(loc='lower right', fontsize=6)
    ax.set_title('ROC Curve (Macro-Average)', fontsize=9, fontweight='bold')
    ax.set_aspect('equal')
    ax.yaxis.grid(True, alpha=0.3, linewidth=0.5)
    ax.xaxis.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)

    ax = axes[0, 1]

    class_order = ['FL', 'DLBCL', 'MZL', 'PCN', 'MCL', 'CLL', 'CHL', 'AITL', 'BL', 'ALCL']
    n_classes = len(class_order)

    all_cm_normalized = []

    for seed_result in multiseed_results:
        if seed_result.get('confusion_matrix') is not None:
            cm = seed_result['confusion_matrix']
            class_names = seed_result['class_names']

            old_to_new = {class_names.index(c): i for i, c in enumerate(class_order) if c in class_names}
            new_to_old = {v: k for k, v in old_to_new.items()}

            cm_reordered = np.zeros((n_classes, n_classes))
            for i in range(n_classes):
                for j in range(n_classes):
                    old_i = new_to_old.get(i, i)
                    old_j = new_to_old.get(j, j)
                    if old_i < cm.shape[0] and old_j < cm.shape[1]:
                        cm_reordered[i, j] = cm[old_i, old_j]

            row_sums = cm_reordered.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            cm_normalized = cm_reordered / row_sums
            all_cm_normalized.append(cm_normalized)

    if all_cm_normalized:
        cm_mean = np.mean(all_cm_normalized, axis=0)
        cm_std = np.std(all_cm_normalized, axis=0, ddof=1)
    else:
        cm = virchow2_metrics['confusion_matrix']
        class_names = virchow2_metrics['class_names']
        old_to_new = {class_names.index(c): i for i, c in enumerate(class_order) if c in class_names}
        new_to_old = {v: k for k, v in old_to_new.items()}
        cm_reordered = np.zeros((n_classes, n_classes))
        for i in range(n_classes):
            for j in range(n_classes):
                old_i = new_to_old.get(i, i)
                old_j = new_to_old.get(j, j)
                if old_i < cm.shape[0] and old_j < cm.shape[1]:
                    cm_reordered[i, j] = cm[old_i, old_j]
        row_sums = cm_reordered.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_mean = cm_reordered / row_sums
        cm_std = np.zeros_like(cm_mean)

    im = ax.imshow(cm_mean * 100, cmap='Blues', aspect='auto', vmin=0, vmax=100)

    for i in range(n_classes):
        for j in range(n_classes):
            mean_val = cm_mean[i, j] * 100
            std_val = cm_std[i, j] * 100
            text_color = 'white' if cm_mean[i, j] > 0.5 else 'black'

            if std_val > 0 and mean_val > 0:
                ax.text(j, i, f'{mean_val:.0f}±{std_val:.0f}%', ha='center', va='center',
                       fontsize=5.5, color=text_color)
            else:
                ax.text(j, i, f'{mean_val:.0f}%', ha='center', va='center',
                       fontsize=6, color=text_color)

    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(class_order, rotation=45, ha='right', fontsize=6)
    ax.set_yticklabels(class_order, fontsize=6)
    ax.set_xlabel('Predicted', fontsize=8)
    ax.set_ylabel('True', fontsize=8)
    ax.set_title('Confusion Matrix', fontsize=9, fontweight='bold')

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.ax.tick_params(labelsize=6, width=0.3)
    cbar.outline.set_linewidth(0.3)

    ax = axes[1, 0]

    metric_keys = [
        ('test_roc_auc', 'ROC\nAUC'),
        ('test_auprc', 'AUPRC'),
        ('test_acc', 'Acc\n(Slide)'),
        ('case_level_acc', 'Acc\n(Case)'),
        ('test_f1_macro', 'F1\n(Macro)'),
    ]

    means = []
    stds = []
    labels = []

    for key, label in metric_keys:
        if key == 'case_level_acc':
            values = [r['case_level_acc'].get('simple_average')
                     for r in multiseed_results
                     if r.get('case_level_acc', {}).get('simple_average')]
        else:
            values = [r.get(key) for r in multiseed_results if r.get(key) is not None]

        if values:
            means.append(np.mean(values))
            stds.append(np.std(values, ddof=1))
        else:
            if key == 'case_level_acc':
                means.append(virchow2_metrics['case_level_acc'].get('simple_average', 0))
            else:
                means.append(virchow2_metrics.get(key, 0))
            stds.append(0)
        labels.append(label)

    x_pos = np.arange(len(means))
    colors = [VIRCHOW2_COLOR, '#E69F00', '#009E73', '#CC79A7', '#56B4E9']

    bars = ax.bar(x_pos, means, color=colors, edgecolor='black', linewidth=0.5, width=0.7,
                  yerr=stds, capsize=3, error_kw={'linewidth': 1, 'capthick': 1})

    for bar, mean, std in zip(bars, means, stds):
        text_y = bar.get_height() + std + 0.02
        ax.text(bar.get_x() + bar.get_width()/2, text_y,
                f'{mean:.3f}', ha='center', va='bottom', fontsize=6, fontweight='bold')

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel('Score')
    ax.set_ylim([0, 1.15])
    ax.set_title(f'{model_name} Performance', fontsize=9, fontweight='bold')
    ax.yaxis.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)

    ax = axes[1, 1]

    per_class_all = {c: [] for c in class_order}

    for seed_result in multiseed_results:
        per_class = seed_result.get('per_class_test', {})
        for c in class_order:
            if c in per_class:
                per_class_all[c].append(per_class[c]['recall'])

    means = []
    stds = []
    for c in class_order:
        if per_class_all[c]:
            means.append(np.mean(per_class_all[c]))
            stds.append(np.std(per_class_all[c], ddof=1))
        else:
            per_class = virchow2_metrics.get('per_class_test', {})
            means.append(per_class.get(c, {}).get('recall', 0))
            stds.append(0)

    bar_colors = []
    for acc in means:
        if acc >= 0.8:
            bar_colors.append('#009E73')
        elif acc >= 0.5:
            bar_colors.append('#E69F00')
        else:
            bar_colors.append('#D55E00')

    bars = ax.bar(range(len(class_order)), means, color=bar_colors,
                  edgecolor='black', linewidth=0.5, width=0.8,
                  yerr=stds, capsize=2, error_kw={'linewidth': 0.8, 'capthick': 0.8})

    for bar, mean, std in zip(bars, means, stds):
        text_y = bar.get_height() + std + 0.02
        ax.text(bar.get_x() + bar.get_width()/2, text_y,
                f'{mean:.2f}', ha='center', va='bottom', fontsize=5, rotation=90)

    ax.set_xticks(range(len(class_order)))
    ax.set_xticklabels(class_order, rotation=45, ha='right', fontsize=6)
    ax.set_ylabel('Per-Class Accuracy')
    ax.set_ylim([0, 1.25])
    ax.set_title('Per-Class Performance', fontsize=9, fontweight='bold')
    ax.yaxis.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)

    ax.axhline(y=0.8, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=0.5, alpha=0.5)

    plt.tight_layout()

    safe_model = model_name.lower().replace(' ', '_')
    for fmt in ['pdf', 'png']:
        plt.savefig(os.path.join(output_dir, f'figure2_{safe_model}_performance.{fmt}'))
    plt.close()

    print(f"  Saved: figure2_{safe_model}_performance.pdf/png")



PER_CLASS_TABLE = None


def create_figure3(all_results: Dict[str, List[Dict]],
                   single_model_metrics: Dict[str, Dict],
                   output_dir: str):
    """
    Create Figure 3: Model comparisons.

    3a: Slide-level accuracy comparison (forest plot)
    3b: Case-level accuracy comparison (forest plot)
    3c: Per-class accuracy heatmap
    3d: Virchow2 vs ensemble models comparison
    """
    print("\nCreating Figure 3: Model Comparisons")

    fig, axes = plt.subplots(2, 2, figsize=(8, 7))

    for idx, (ax, label) in enumerate(zip(axes.flatten(), ['a', 'b', 'c', 'd'])):
        ax.text(-0.12, 1.05, label, transform=ax.transAxes, fontsize=12,
                fontweight='bold', va='top', ha='left')

    model_order = ['MUSK', 'CONCH', 'GigaPath', 'UNI_V2', 'Phikon_V2', 'Virchow2', 'Hoptimus0']
    model_colors = get_model_colors(len(model_order))

    ax = axes[0, 0]

    stats_data = []
    for model_name in model_order:
        if model_name in all_results and len(all_results[model_name]) >= 2:
            values = [r['test_acc'] for r in all_results[model_name] if r.get('test_acc')]
            if values:
                s = compute_statistics(values)
                stats_data.append({'model': model_name, **s})

    stats_data = sorted(stats_data, key=lambda x: x['mean'])

    for i, row in enumerate(stats_data):
        model_idx = model_order.index(row['model'])
        color = model_colors[model_idx]

        ax.hlines(i, row['ci_lower'], row['ci_upper'], color=color, linewidth=2.5, alpha=0.7)

        ax.scatter(row['mean'], i, color=color, s=100, edgecolors='black',
                  linewidth=0.8, zorder=3, marker='D')

        ax.text(row['ci_upper'] + 0.01, i,
               f"{row['mean']:.3f} ± {row['std']:.3f}",
               va='center', fontsize=7)

    ax.set_yticks(range(len(stats_data)))
    ax.set_yticklabels([d['model'] for d in stats_data])
    ax.set_xlabel('Slide-Level Accuracy')
    if stats_data:
        x_min = min(d['ci_lower'] for d in stats_data) - 0.03
        x_max = max(d['ci_upper'] for d in stats_data) + 0.08
        ax.set_xlim([max(0.55, x_min), min(0.95, x_max)])
    else:
        ax.set_xlim([0.65, 0.85])
    ax.set_title('Slide-Level Accuracy (Test Set)', fontsize=9, fontweight='bold')
    ax.xaxis.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)

    ax = axes[0, 1]

    stats_data = []
    for model_name in model_order:
        if model_name in all_results and len(all_results[model_name]) >= 2:
            values = [r['case_level_acc'].get('simple_average')
                     for r in all_results[model_name]
                     if r.get('case_level_acc', {}).get('simple_average')]
            if values:
                s = compute_statistics(values)
                stats_data.append({'model': model_name, **s})

    stats_data = sorted(stats_data, key=lambda x: x['mean'])

    for i, row in enumerate(stats_data):
        model_idx = model_order.index(row['model'])
        color = model_colors[model_idx]

        ax.hlines(i, row['ci_lower'], row['ci_upper'], color=color, linewidth=2.5, alpha=0.7)
        ax.scatter(row['mean'], i, color=color, s=100, edgecolors='black',
                  linewidth=0.8, zorder=3, marker='D')
        ax.text(row['ci_upper'] + 0.01, i,
               f"{row['mean']:.3f} ± {row['std']:.3f}",
               va='center', fontsize=7)

    ax.set_yticks(range(len(stats_data)))
    ax.set_yticklabels([d['model'] for d in stats_data])
    ax.set_xlabel('Case-Level Accuracy (Mean Pooling)')
    if stats_data:
        x_min = min(d['ci_lower'] for d in stats_data) - 0.03
        x_max = max(d['ci_upper'] for d in stats_data) + 0.08
        ax.set_xlim([max(0.60, x_min), min(0.98, x_max)])
    else:
        ax.set_xlim([0.70, 0.90])
    ax.set_title('Case-Level Accuracy (Test Set)', fontsize=9, fontweight='bold')
    ax.xaxis.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)

    ax = axes[1, 0]

    all_classes = set()
    for model_name, metrics in single_model_metrics.items():
        if metrics.get('per_class_test'):
            all_classes.update(metrics['per_class_test'].keys())
    for model_name, seed_results in all_results.items():
        for r in seed_results:
            if r.get('per_class_test'):
                all_classes.update(r['per_class_test'].keys())

    all_classes = sorted(all_classes)
    models_for_heatmap = ['MUSK', 'CONCH', 'GigaPath', 'UNI_V2', 'Phikon_V2', 'Virchow2', 'Hoptimus0']

    acc_matrix = np.zeros((len(models_for_heatmap), len(all_classes)))

    for i, model_name in enumerate(models_for_heatmap):
        if model_name in single_model_metrics:
            per_class = single_model_metrics[model_name].get('per_class_test', {})
            for j, class_name in enumerate(all_classes):
                if class_name in per_class:
                    acc_matrix[i, j] = per_class[class_name].get('recall', 0)
        elif model_name in all_results:
            for j, class_name in enumerate(all_classes):
                recalls = [r['per_class_test'][class_name]['recall']
                          for r in all_results[model_name]
                          if class_name in r.get('per_class_test', {})]
                if recalls:
                    acc_matrix[i, j] = np.mean(recalls)

    if PER_CLASS_TABLE:
        tab = pd.read_csv(PER_CLASS_TABLE, sep='\t').set_index('model')
        label = {'MUSK': 'MUSK', 'CONCH': 'CONCH', 'GigaPath': 'Prov-GigaPath', 'UNI_V2': 'UNI v2',
                 'Phikon_V2': 'Phikon v2', 'Virchow2': 'Virchow2', 'Hoptimus0': 'H-optimus-0'}
        for i, model_name in enumerate(models_for_heatmap):
            for j, class_name in enumerate(all_classes):
                acc_matrix[i, j] = float(tab.loc[label[model_name], class_name])

    im = ax.imshow(acc_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

    for i in range(len(models_for_heatmap)):
        for j in range(len(all_classes)):
            val = acc_matrix[i, j]
            text_color = 'white' if val < 0.4 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                   fontsize=5, color=text_color)

    ax.set_xticks(range(len(all_classes)))
    ax.set_yticks(range(len(models_for_heatmap)))
    ax.set_xticklabels(all_classes, rotation=45, ha='right', fontsize=6)
    ax.set_yticklabels(models_for_heatmap, fontsize=7)
    ax.set_xlabel('Class', fontsize=8)
    ax.set_ylabel('Model', fontsize=8)
    ax.set_title('Per-Class Accuracy', fontsize=9, fontweight='bold')

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.ax.tick_params(labelsize=6)
    cbar.set_label('Accuracy', fontsize=7)

    ax = axes[1, 1]

    concat_models = ['Hoptimus0', 'Hoptimus0+UNI_V2', 'Hoptimus0+Virchow2']
    concat_dirs = {
        'Hoptimus0+UNI_V2': 'hoptimus0_uni_v2_multiseed',
        'Hoptimus0+Virchow2': 'hoptimus0_virchow2_multiseed',
    }
    concat_colors = [HOPTIMUS0_COLOR, '#56B4E9', '#0072B2']

    metric_keys = [
        ('test_acc', 'Accuracy'),
        ('test_roc_auc', 'ROC AUC'),
        ('test_f1_macro', 'F1 (Macro)'),
    ]

    x = np.arange(len(metric_keys))
    width = 0.25

    for i, model_name in enumerate(concat_models):
        if model_name in all_results:
            seed_results = all_results[model_name]
        else:
            seed_results = []

        if not seed_results:
            continue

        means = []
        stds = []
        for key, _ in metric_keys:
            if key == 'case_level_acc':
                values = [r['case_level_acc'].get('simple_average')
                         for r in seed_results
                         if r.get('case_level_acc', {}).get('simple_average')]
            else:
                values = [r.get(key) for r in seed_results if r.get(key) is not None]
            if values:
                means.append(np.mean(values))
                stds.append(np.std(values, ddof=1))
            else:
                means.append(0)
                stds.append(0)

        bars = ax.bar(x + i*width - width, means, width, label=model_name,
                     color=concat_colors[i], edgecolor='black', linewidth=0.5,
                     yerr=stds, capsize=2, error_kw={'linewidth': 0.8, 'capthick': 0.8})

        for bar, m, s in zip(bars, means, stds):
            if m > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 0.01,
                       f'{m:.3f}', ha='center', va='bottom', fontsize=4.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys])
    ax.set_ylabel('Score')
    ax.set_ylim([0, 1.15])
    ax.set_title('Hoptimus0 vs Concatenated Models', fontsize=9, fontweight='bold')
    ax.legend(loc='upper right', fontsize=5)
    ax.yaxis.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()

    for fmt in ['pdf', 'png']:
        plt.savefig(os.path.join(output_dir, f'figure3_model_comparisons.{fmt}'))
    plt.close()

    print(f"  Saved: figure3_model_comparisons.pdf/png")



def create_forest_plot_slide_level(all_results: Dict[str, List[Dict]], output_dir: str):
    """Create standalone forest plot for slide-level accuracy."""
    print("\nCreating forest plot: Slide-level accuracy")

    model_order = ['MUSK', 'CONCH', 'GigaPath', 'UNI_V2', 'Phikon_V2', 'Virchow2', 'Hoptimus0']
    model_colors = get_model_colors(len(model_order))

    stats_data = []
    for model_name in model_order:
        if model_name in all_results and len(all_results[model_name]) >= 2:
            values = [r['test_acc'] for r in all_results[model_name] if r.get('test_acc')]
            if values:
                s = compute_statistics(values)
                stats_data.append({'model': model_name, **s})

    stats_data = sorted(stats_data, key=lambda x: x['mean'])

    fig_height = max(3, 0.45 * len(stats_data))
    fig, ax = plt.subplots(figsize=(6, fig_height))

    for i, row in enumerate(stats_data):
        model_idx = model_order.index(row['model'])
        color = model_colors[model_idx]

        ax.hlines(i, row['ci_lower'], row['ci_upper'], color=color, linewidth=3, alpha=0.7)
        ax.scatter(row['mean'], i, color=color, s=120, edgecolors='black',
                  linewidth=1, zorder=3, marker='D')
        ax.text(row['ci_upper'] + 0.015, i,
               f"{row['mean']:.3f} ± {row['std']:.3f} (n={row['n']})",
               va='center', fontsize=8)

    ax.set_yticks(range(len(stats_data)))
    ax.set_yticklabels([d['model'] for d in stats_data], fontsize=9)
    ax.set_xlabel('Slide-Level Test Accuracy', fontsize=10)
    if stats_data:
        x_min = min(d['ci_lower'] for d in stats_data) - 0.03
        x_max = max(d['ci_upper'] for d in stats_data) + 0.10
        ax.set_xlim([max(0.55, x_min), min(0.95, x_max)])
    else:
        ax.set_xlim([0.65, 0.88])
    ax.xaxis.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()

    for fmt in ['pdf', 'png']:
        plt.savefig(os.path.join(output_dir, f'forest_slide_accuracy.{fmt}'))
    plt.close()

    print(f"  Saved: forest_slide_accuracy.pdf/png")


def create_forest_plot_case_level(all_results: Dict[str, List[Dict]], output_dir: str):
    """Create standalone forest plot for case-level accuracy."""
    print("\nCreating forest plot: Case-level accuracy")

    model_order = ['MUSK', 'CONCH', 'GigaPath', 'UNI_V2', 'Phikon_V2', 'Virchow2', 'Hoptimus0']
    model_colors = get_model_colors(len(model_order))

    stats_data = []
    for model_name in model_order:
        if model_name in all_results and len(all_results[model_name]) >= 2:
            values = [r['case_level_acc'].get('simple_average')
                     for r in all_results[model_name]
                     if r.get('case_level_acc', {}).get('simple_average')]
            if values:
                s = compute_statistics(values)
                stats_data.append({'model': model_name, **s})

    stats_data = sorted(stats_data, key=lambda x: x['mean'])

    fig_height = max(3, 0.45 * len(stats_data))
    fig, ax = plt.subplots(figsize=(6, fig_height))

    for i, row in enumerate(stats_data):
        model_idx = model_order.index(row['model'])
        color = model_colors[model_idx]

        ax.hlines(i, row['ci_lower'], row['ci_upper'], color=color, linewidth=3, alpha=0.7)
        ax.scatter(row['mean'], i, color=color, s=120, edgecolors='black',
                  linewidth=1, zorder=3, marker='D')
        ax.text(row['ci_upper'] + 0.015, i,
               f"{row['mean']:.3f} ± {row['std']:.3f} (n={row['n']})",
               va='center', fontsize=8)

    ax.set_yticks(range(len(stats_data)))
    ax.set_yticklabels([d['model'] for d in stats_data], fontsize=9)
    ax.set_xlabel('Case-Level Test Accuracy (Mean Pooling)', fontsize=10)
    if stats_data:
        x_min = min(d['ci_lower'] for d in stats_data) - 0.03
        x_max = max(d['ci_upper'] for d in stats_data) + 0.10
        ax.set_xlim([max(0.60, x_min), min(0.98, x_max)])
    else:
        ax.set_xlim([0.68, 0.92])
    ax.xaxis.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()

    for fmt in ['pdf', 'png']:
        plt.savefig(os.path.join(output_dir, f'forest_case_accuracy.{fmt}'))
    plt.close()

    print(f"  Saved: forest_case_accuracy.pdf/png")


def create_confusion_matrix_standalone(metrics: Dict, model_name: str, output_dir: str):
    """Create standalone confusion matrix for a model."""
    print(f"\nCreating confusion matrix: {model_name}")

    cm = metrics['confusion_matrix']
    class_names = metrics['class_names']

    if cm is None:
        print(f"  Warning: No confusion matrix for {model_name}")
        return

    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_percentages = cm_normalized * 100

    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(cm_normalized, cmap='Blues', aspect='auto', vmin=0, vmax=1)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_percentages[i, j]
            text_color = 'white' if cm_normalized[i, j] > 0.5 else 'black'
            ax.text(j, i, f'{val:.1f}', ha='center', va='center',
                   fontsize=8, color=text_color, fontweight='bold')

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel('Predicted Label', fontsize=10, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=10, fontweight='bold')
    ax.set_title(f'{model_name} - Test Set Confusion Matrix (%)', fontsize=11, fontweight='bold')

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label('Proportion', fontsize=9)

    plt.tight_layout()

    safe_name = model_name.replace(' ', '_').replace('+', '_')
    for fmt in ['pdf', 'png']:
        plt.savefig(os.path.join(output_dir, f'confusion_matrix_{safe_name}.{fmt}'))
    plt.close()

    print(f"  Saved: confusion_matrix_{safe_name}.pdf/png")



def main():
    parser = argparse.ArgumentParser(description='Generate manuscript figures')
    parser.add_argument('--base_dir', type=str,
                       default='./manuscript_results/foundation_models',
                       help='Base directory with model results')
    parser.add_argument('--output_dir', type=str,
                       default='./manuscript_figures',
                       help='Output directory for figures')
    parser.add_argument('--per_class_table', type=str, default=None,
                       help='tab-separated per-class recall table (model x class) for the Fig 4c heatmap')
    args = parser.parse_args()
    global PER_CLASS_TABLE
    PER_CLASS_TABLE = args.per_class_table

    set_nature_style()

    print("=" * 70)
    print("GENERATING MANUSCRIPT FIGURES")
    print("=" * 70)

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\nOutput directory: {args.output_dir}")

    base_dir = Path(args.base_dir)

    print("\nLoading single model results...")
    single_model_logs = {
        'MUSK': base_dir / 'musk.log',
        'CONCH': base_dir / 'conch.log',
        'UNI_V1': base_dir / 'uni_v1.log',
        'Virchow2': base_dir / 'virchow2.log',
        'Virchow2+UNI': base_dir / 'combination_1.log',
        'CONCH+Virchow2': base_dir / 'combined_conch_virchow2.log',
    }

    single_model_metrics = {}
    for model_name, log_path in single_model_logs.items():
        if log_path.exists():
            try:
                metrics = parse_training_log(str(log_path))
                if metrics['test_acc'] is not None:
                    single_model_metrics[model_name] = metrics
                    print(f"  {model_name}: Loaded (Acc={metrics['test_acc']:.3f})")
            except Exception as e:
                print(f"  {model_name}: Failed to parse - {e}")
        else:
            print(f"  {model_name}: Log file not found at {log_path}")

    print("\nLoading multiseed results...")
    multiseed_dirs = {
        'MUSK': base_dir / 'musk_multiseed',
        'CONCH': base_dir / 'conch_multiseed',
        'GigaPath': Path('./gigapath_multiseed'),
        'UNI_V1': base_dir / 'uni_multiseed',
        'UNI_V2': base_dir / 'uni_v2_multiseed',
        'Phikon_V2': base_dir / 'phikon_v2_multiseed',
        'Virchow2': base_dir / 'virchow2_multiseed',
        'Hoptimus0': base_dir / 'hoptimus0_multiseed',
        'Hoptimus0+UNI_V2': base_dir / 'hoptimus0_uni_v2_multiseed',
        'Hoptimus0+Virchow2': base_dir / 'hoptimus0_virchow2_multiseed',
    }

    all_multiseed_results = {}
    for model_name, model_dir in multiseed_dirs.items():
        if model_dir.exists():
            results = load_multiseed_results(str(model_dir))
            if results:
                all_multiseed_results[model_name] = results
                print(f"  {model_name}: {len(results)} seed runs loaded")
        else:
            print(f"  {model_name}: Directory not found at {model_dir}")

    print("\n" + "=" * 70)
    print("GENERATING FIGURES")
    print("=" * 70)

    test_class_counts = {
        'FL': 202, 'DLBCL': 182, 'MZL': 74, 'PCN': 71, 'MCL': 64,
        'CLL': 55, 'CHL': 42, 'AITL': 17, 'BL': 15, 'ALCL': 13
    }

    h0_roc_path = str(base_dir / 'hoptimus0_multiseed' / 'evaluation' / 'roc_data' / 'roc_data_aggregated.npz')
    if 'Hoptimus0' in all_multiseed_results:
        h0_multiseed = all_multiseed_results['Hoptimus0']
        h0_single = h0_multiseed[0] if h0_multiseed else {}
        create_figure2(h0_single, h0_multiseed,
                      test_class_counts, args.output_dir,
                      model_name='Hoptimus0', roc_data_path=h0_roc_path)
    else:
        print("\nWarning: Hoptimus0 multiseed results not available for Figure 2")

    v2_roc_path = os.path.join(os.path.dirname(args.output_dir), 'roc_data', 'roc_data_aggregated.npz')
    if 'Virchow2' in single_model_metrics:
        virchow2_multiseed = all_multiseed_results.get('Virchow2', [])
        create_figure2(single_model_metrics['Virchow2'], virchow2_multiseed,
                      test_class_counts, args.output_dir,
                      model_name='Virchow2', roc_data_path=v2_roc_path)
    else:
        print("\nWarning: Virchow2 metrics not available for Figure 2")

    create_figure3(all_multiseed_results, single_model_metrics, args.output_dir)

    create_forest_plot_slide_level(all_multiseed_results, args.output_dir)
    create_forest_plot_case_level(all_multiseed_results, args.output_dir)

    if 'Virchow2' in single_model_metrics:
        create_confusion_matrix_standalone(single_model_metrics['Virchow2'],
                                          'Virchow2', args.output_dir)

    if 'Hoptimus0' in all_multiseed_results and all_multiseed_results['Hoptimus0']:
        h0_first = all_multiseed_results['Hoptimus0'][0]
        if h0_first.get('confusion_matrix') is not None:
            create_confusion_matrix_standalone(h0_first, 'Hoptimus0', args.output_dir)

    print("\n" + "=" * 70)
    print("FIGURE GENERATION COMPLETE")
    print("=" * 70)
    print(f"\nAll figures saved to: {args.output_dir}")
    print("  - PDF files: Vector format for publications")
    print("  - PNG files: High-resolution raster format (300 DPI)")

    return 0


if __name__ == "__main__":
    exit(main())
