#!/usr/bin/env python3
"""Generates the clinical validation figure."""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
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


SUBTYPE_COLORS = {
    'FL':    '#0072B2',
    'DLBCL': '#E69F00',
    'BL':    '#009E73',
    'MZL':   '#CC79A7',
    'MCL':   '#56B4E9',
    'CLL':   '#D55E00',
    'CHL':   '#F0E442',
    'PCN':   '#4C72B0',
    'ALCL':  '#C44E52',
    'AITL':  '#55A868',
    'Other': '#999999',
    'OOD':   '#999999',
}

OUTCOME_COLORS = {
    'sufficient': '#55A868',
    'more': '#E69F00',
    'wrong': '#C44E52',
}


def draw_box(ax, x, y, width, height, text, color='#E8E8E8', text_color='black', fontsize=8):
    """Draw a rounded box with centered text."""
    box = FancyBboxPatch((x - width/2, y - height/2), width, height,
                         boxstyle="round,pad=0.02,rounding_size=0.05",
                         facecolor=color, edgecolor='black', linewidth=1)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            color=text_color, wrap=True, fontweight='bold')


def draw_arrow(ax, start, end, color='black'):
    """Draw an arrow between two points."""
    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle='->', color=color, lw=1.5))


def create_panel_a_pie(ax, df):
    """Panel a: Pie chart of diagnosis distribution.

    Large slices + CLL/MCL/CHL have labels inside, tiny slices go outside.
    """
    known_subtypes = ['FL', 'DLBCL', 'CLL', 'MCL', 'MZL', 'CHL', 'PCN', 'AITL', 'ALCL', 'BL']

    case_diag = df.groupby('case_id')['diagnosis'].first()
    case_diag_grouped = case_diag.apply(lambda x: x if x in known_subtypes else 'Other')
    counts = case_diag_grouped.value_counts()

    labels = [s for s in known_subtypes if s in counts.index]
    labels = sorted(labels, key=lambda x: counts[x], reverse=True)
    if 'Other' in counts.index:
        labels.append('Other')

    sizes = [counts[l] for l in labels]
    colors = [SUBTYPE_COLORS[l] for l in labels]
    total = sum(sizes)

    force_inside = ['CLL', 'MCL', 'CHL']
    small_threshold = 0.08
    outside_labels = [labels[i] for i, s in enumerate(sizes)
                      if s / total < small_threshold and labels[i] not in force_inside]

    pie_radius = 1.2
    wedges, _ = ax.pie(sizes, labels=None, colors=colors,
                       startangle=180, counterclock=True,
                       wedgeprops={'linewidth': 0.5, 'edgecolor': 'black'},
                       radius=pie_radius)

    for i, (wedge, label, size) in enumerate(zip(wedges, labels, sizes)):
        ang = (wedge.theta2 - wedge.theta1) / 2.0 + wedge.theta1
        x = np.cos(np.deg2rad(ang))
        y = np.sin(np.deg2rad(ang))

        label_text = f'{label}\n({counts[label]})'

        if label in outside_labels:
            label_x = 1.7 * x
            label_y = 1.7 * y

            if label == 'AITL':
                label_y += 0.25

            ha = 'left' if x > 0 else 'right'

            ax.annotate(label_text,
                        xy=(1.15 * x, 1.15 * y),
                        xytext=(label_x, label_y),
                        fontsize=6, fontweight='bold',
                        ha=ha, va='center',
                        arrowprops=dict(arrowstyle='-', color='gray', lw=0.5))
        else:
            label_x = 0.75 * x
            label_y = 0.75 * y

            dark_colors = ['ALCL', 'Other', 'PCN', 'CLL', 'DLBCL']
            text_color = 'white' if label in dark_colors else 'black'

            fontsize = 7 if label == 'Other' else 6

            ax.text(label_x, label_y, label_text,
                    ha='center', va='center',
                    fontsize=fontsize, fontweight='bold', color=text_color)

    ax.set_title('Case Distribution by Diagnosis',
                 fontsize=9, fontweight='bold')


def create_panel_b_flowchart(ax, df):
    """Panel b: Flowchart showing triaging workflow."""
    ax.set_xlim(0, 12)
    ax.set_ylim(2, 12)
    ax.axis('off')

    total_slides = len(df)
    total_cases = df['case_id'].nunique()

    pred_col = 'H-Optimus-0_Top1' if 'H-Optimus-0_Top1' in df.columns else 'Diagnosis_Slide'
    scant_mask = df[pred_col].isna()
    scant_slides = scant_mask.sum()

    text_col = df['text'].fillna('')
    gross_mask = text_col.str.contains('gross evaluation only|gross examination only', case=False)

    manual_mask = scant_mask | gross_mask
    manual_slides = manual_mask.sum()

    remaining = df[~manual_mask]
    remaining_slides = len(remaining)
    remaining_cases = remaining['case_id'].nunique()
    manual_cases = total_cases - remaining_cases

    pct_manual = manual_cases / total_cases * 100
    pct_auto = remaining_cases / total_cases * 100

    swm_col = 'h0_swm' if 'h0_swm' in df.columns else 'sufficient/ wrong/ more'

    def worst_outcome(vals):
        vals = set(vals.dropna().str.strip())
        if 'w' in vals: return 'w'
        if 'm' in vals: return 'm'
        if 's' in vals: return 's'
        return None

    case_swm = remaining.groupby('case_id')[swm_col].apply(
        lambda v: worst_outcome(v.str.strip()))

    n_sufficient = (case_swm == 's').sum() + case_swm.isna().sum()
    n_more = (case_swm == 'm').sum()
    n_wrong = (case_swm == 'w').sum()

    pct_sufficient = n_sufficient / remaining_cases * 100
    pct_more = n_more / remaining_cases * 100
    pct_wrong = n_wrong / remaining_cases * 100

    draw_box(ax, 6, 11, 5.0, 1.7, f'Real-world cohort\n{total_slides} WSIs, {total_cases} cases',
             color='#D4E6F1', fontsize=8)

    draw_arrow(ax, (4.0, 10.1), (2.8, 9.1))
    draw_arrow(ax, (8.0, 10.1), (9.2, 9.1))

    draw_box(ax, 2.8, 8.1, 4.2, 1.7,
             f'Scant tissue\n{manual_slides} WSIs, {manual_cases} cases\n({pct_manual:.1f}%)',
             color='#FADBD8', fontsize=8)

    draw_box(ax, 9.2, 8.1, 4.2, 1.7,
             f'Automated triaging\n{remaining_slides} WSIs, {remaining_cases} cases\n({pct_auto:.1f}%)',
             color='#D5F5E3', fontsize=8)

    draw_arrow(ax, (7.5, 7.2), (1.8, 5.9))
    draw_arrow(ax, (9.2, 7.2), (6.0, 5.9))
    draw_arrow(ax, (10.9, 7.2), (10.2, 5.9))

    draw_box(ax, 1.8, 4.8, 3.4, 1.8, f'Sufficient\n{n_sufficient} cases\n({pct_sufficient:.1f}%)',
             color=OUTCOME_COLORS['sufficient'], text_color='white', fontsize=8)

    draw_box(ax, 6.0, 4.8, 3.4, 1.8, f'More IHC needed\n{n_more} cases\n({pct_more:.1f}%)',
             color=OUTCOME_COLORS['more'], text_color='black', fontsize=8)

    draw_box(ax, 10.2, 4.8, 3.4, 1.8, f'Wrong panel\n{n_wrong} cases\n({pct_wrong:.1f}%)',
             color=OUTCOME_COLORS['wrong'], text_color='white', fontsize=8)



def draw_bar_with_error_fill(ax, x, height, width, error, color, alpha=0.85):
    """Draw bar with error fill (matches generate_panel_accuracy_figure.py)."""
    bar = ax.bar(x, height, width, color=color, alpha=alpha, edgecolor='none')

    if error > 0:
        upper = min(height + error, 100.0)
        lower = max(height - error, 0.0)
        ax.fill_between([x - width/2, x + width/2], [height, height], [upper, upper],
                        color=color, alpha=0.3, edgecolor='none')
        ax.fill_between([x - width/2, x + width/2], [lower, lower], [height, height],
                        color=color, alpha=0.4, edgecolor='none')
        yerr_upper = min(error, 100.0 - height)
        yerr_lower = min(error, height)
        ax.errorbar(x, height, yerr=[[yerr_lower], [yerr_upper]], fmt='none',
                    ecolor='black', capsize=2, capthick=0.5, elinewidth=0.5, alpha=0.6)
    return bar


def create_panel_d_wrong_cases_pie(ax, wrong_cases_csv_path):
    """Panel d: Pie chart of true diagnosis distribution for wrong cases.

    Proportionally hatches the portion of each slice where 2nd prediction helped.
    Small slices have labels outside with connecting lines.
    """
    from matplotlib.patches import Wedge, ConnectionPatch
    import matplotlib.patches as mpatches

    df = pd.read_csv(wrong_cases_csv_path)

    if 'h0_swm' in df.columns:
        df = df[df['h0_swm'].str.strip() == 'w']
    else:
        df = df[df['sufficient/ wrong/ more'].str.strip() != 'm']

    def any_yes(series):
        return 'y' if 'y' in series.str.lower().fillna('').values else 'n'

    case_info = df.groupby('case_id').agg({
        'diagnosis': 'first',
        '2nd dx help?': any_yes
    }).reset_index()

    counts = case_info['diagnosis'].value_counts()

    helped_counts = case_info[case_info['2nd dx help?'] == 'y']['diagnosis'].value_counts()

    known_subtypes = ['ALCL', 'AITL', 'CHL', 'FL', 'CLL']
    labels = [s for s in known_subtypes if s in counts.index]
    labels = sorted(labels, key=lambda x: counts[x], reverse=True)
    if 'other' in counts.index:
        labels.append('other')

    sizes = [counts[l] for l in labels]

    colors = []
    for l in labels:
        if l == 'other':
            colors.append('#999999')
        else:
            colors.append(SUBTYPE_COLORS.get(l, '#999999'))

    small_slices = ['CHL', 'FL', 'CLL']

    wedges, _ = ax.pie(
        sizes, labels=None, colors=colors,
        startangle=90, counterclock=True,
        wedgeprops={'linewidth': 0.5, 'edgecolor': 'black'},
        radius=1.2,
    )

    pie_radius = 1.2
    total = sum(sizes)
    for i, (wedge, label, size) in enumerate(zip(wedges, labels, sizes)):
        ang = (wedge.theta2 - wedge.theta1) / 2.0 + wedge.theta1
        x = np.cos(np.deg2rad(ang))
        y = np.sin(np.deg2rad(ang))

        label_text = f'{label}\n({counts[label]})'

        if label in small_slices:
            label_x = 1.55 * x
            label_y = 1.55 * y

            ha = 'left' if x > 0 else 'right'

            ax.annotate(label_text,
                        xy=(1.1 * x, 1.1 * y),
                        xytext=(label_x, label_y),
                        fontsize=7, fontweight='bold',
                        ha=ha, va='center',
                        arrowprops=dict(arrowstyle='-', color='gray', lw=0.5))
        else:
            label_x = 0.75 * x
            label_y = 0.75 * y

            text_color = 'white' if label in ['ALCL', 'other'] else 'black'

            ax.text(label_x, label_y, label_text,
                    ha='center', va='center',
                    fontsize=7, fontweight='bold', color=text_color)



    ax.set_title('Wrong Predictions by True Diagnosis',
                 fontsize=9, fontweight='bold')
    ax.set_aspect('equal')


def create_panel_c_accuracy(ax, realworld_csv_path, panel_table=None):
    """Panel c: Per-subtype panel accuracy bar chart using real-world trial data."""
    df = pd.read_csv(realworld_csv_path)
    if panel_table:
        pt = pd.read_csv(panel_table, dtype=str).set_index('case_id')['HATS_Panel']
        df['H-Optimus-0_Panel'] = df['case_id'].astype(str).map(pt).fillna(df['H-Optimus-0_Panel'])
        print(f"  panel c: panels from {panel_table} for {df['case_id'].astype(str).isin(pt.index).sum()} of {len(df)} rows")

    excluded_cases = [l.strip() for l in open('excluded_cases.txt')] if os.path.exists('excluded_cases.txt') else []
    df = df[~df['case_id'].isin(excluded_cases)]

    case_df = df.groupby('case_id').agg({
        'diagnosis': 'first',
        'H-Optimus-0_Panel': 'first',
        'h0_swm': lambda x: x.dropna().iloc[0] if len(x.dropna()) > 0 else None
    }).reset_index()

    panel_map = {
        'FL': ['Panel 1', 'Panel 2'],
        'DLBCL': ['Panel 1'], 'BL': ['Panel 1'],
        'MZL': ['Panel 2'], 'MCL': ['Panel 2'], 'CLL': ['Panel 2'],
        'AITL': ['AITL'], 'ALCL': ['ALCL'], 'CHL': ['CHL'], 'PCN': ['PCN']
    }

    known = list(panel_map.keys())
    in_dist = case_df[case_df['diagnosis'].isin(known)]
    ood = case_df[~case_df['diagnosis'].isin(known)]

    def wilson_ci(k, n, z=1.96):
        """Return (lower, upper) of Wilson score interval in %."""
        if n == 0:
            return 0, 0
        p = k / n
        denom = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / denom
        margin = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
        return max(centre - margin, 0) * 100, min(centre + margin, 1) * 100

    subtypes_data = {}
    for diag in known:
        sub = in_dist[in_dist['diagnosis'] == diag]
        if len(sub) == 0:
            continue
        correct = sub[sub['H-Optimus-0_Panel'].isin(panel_map[diag])]
        k, n = len(correct), len(sub)
        acc = k / n * 100
        lo, hi = wilson_ci(k, n)
        subtypes_data[diag] = {'accuracy': acc, 'n': n, 'ci_lo': lo, 'ci_hi': hi}

    subtypes = sorted(subtypes_data.keys(),
                      key=lambda s: subtypes_data[s]['accuracy'], reverse=True)
    means = np.array([subtypes_data[s]['accuracy'] for s in subtypes])
    ci_lo = np.array([subtypes_data[s]['ci_lo'] for s in subtypes])
    ci_hi = np.array([subtypes_data[s]['ci_hi'] for s in subtypes])

    ood_sufficient = (ood['h0_swm'] == 's').sum()
    ood_total = len(ood)
    ood_rate = ood_sufficient / ood_total * 100 if ood_total > 0 else 0
    ood_lo, ood_hi = wilson_ci(ood_sufficient, ood_total)

    all_labels = subtypes + ['OOD']
    all_means = np.append(means, ood_rate)
    all_err_lo = np.append(means - ci_lo, ood_rate - ood_lo)
    all_err_hi = np.append(ci_hi - means, ood_hi - ood_rate)
    colors = [SUBTYPE_COLORS.get(s, '#999999') for s in all_labels]

    x = np.arange(len(all_labels))
    width = 0.7

    for i in range(len(all_labels)):
        err = (all_err_lo[i] + all_err_hi[i]) / 2
        draw_bar_with_error_fill(ax, x[i], all_means[i], width, err, colors[i])

    ax.axvline(x=len(subtypes) - 0.5, color='gray', linestyle='--',
               linewidth=0.8, alpha=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(all_labels, rotation=45, ha='right', fontsize=6)
    ax.set_ylabel('Panel Accuracy (%)', fontsize=7)
    ax.set_ylim([0, 105])
    ax.set_title('Panel Accuracy by Subtype', fontsize=9, fontweight='bold')


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel_table', default=None, help='per-case table with case_id and HATS_Panel (panel c)')
    ap.add_argument('--output_dir', default='./manuscript_figures')
    args = ap.parse_args()
    set_nature_style()

    realworld_csv_path = './manuscript_results/foundation_models/hoptimus0_multiseed/evaluation/hoptimus0_realworld_slide_review.csv'
    wrong_cases_csv = realworld_csv_path

    df = pd.read_csv(realworld_csv_path)

    fig = plt.figure(figsize=(9, 7))

    from matplotlib.gridspec import GridSpec
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    for ax, label in zip([ax_a, ax_b, ax_c, ax_d], ['a', 'b', 'c', 'd']):
        ax.text(-0.1, 1.1, label, transform=ax.transAxes, fontsize=12,
                fontweight='bold', va='top', ha='left')

    create_panel_a_pie(ax_a, df)
    create_panel_b_flowchart(ax_b, df)
    create_panel_c_accuracy(ax_c, realworld_csv_path, args.panel_table)

    create_panel_d_wrong_cases_pie(ax_d, wrong_cases_csv)

    plt.tight_layout()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    for fmt in ['pdf', 'png']:
        plt.savefig(os.path.join(output_dir, f'realworld_validation_figure.{fmt}'),
                    dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f'Saved: {output_dir}/realworld_validation_figure.pdf/.png')


if __name__ == '__main__':
    main()
