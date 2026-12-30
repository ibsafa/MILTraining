
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from typing import Dict, Any, List


def plot_attention_distribution_analysis(diagnostic_results: Dict[str, Any], output_dir: str):
    """
    Create comprehensive attention distribution plots.
    
    Args:
        diagnostic_results: Results from MIL diagnostics
        output_dir: Directory to save plots
    """
    attention_data = diagnostic_results['attention_collapse']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    entropies = attention_data['entropies']
    axes[0, 0].hist(entropies, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].axvline(np.mean(entropies), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(entropies):.2f}')
    axes[0, 0].axvline(1.0, color='orange', linestyle='--', alpha=0.7,
                       label='Low entropy threshold')
    axes[0, 0].set_xlabel('Attention Entropy')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Attention Entropy Distribution\n(Lower = More Collapsed)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    max_attentions = attention_data['max_attentions']
    axes[0, 1].hist(max_attentions, bins=30, alpha=0.7, color='lightcoral', edgecolor='black')
    axes[0, 1].axvline(np.mean(max_attentions), color='red', linestyle='--',
                       label=f'Mean: {np.mean(max_attentions):.2f}')
    axes[0, 1].axvline(0.7, color='orange', linestyle='--', alpha=0.7,
                       label='High attention threshold')
    axes[0, 1].set_xlabel('Maximum Attention Weight')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Maximum Attention Distribution\n(Higher = More Collapsed)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    if attention_data['top_k_percentages']:
        top_k_percentages = attention_data['top_k_percentages']
        axes[1, 0].hist(top_k_percentages, bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[1, 0].axvline(np.mean(top_k_percentages), color='red', linestyle='--',
                           label=f'Mean: {np.mean(top_k_percentages):.2f}')
        axes[1, 0].set_xlabel('Top-3 Attention Percentage')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Top-3 Instance Attention Share\n(Higher = More Concentrated)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, 'Not enough instances\nfor top-3 analysis', 
                        transform=axes[1, 0].transAxes, ha='center', va='center',
                        fontsize=12)
        axes[1, 0].set_title('Top-3 Instance Attention Share')
    
    axes[1, 1].scatter(entropies, max_attentions, alpha=0.6, color='purple')
    axes[1, 1].set_xlabel('Attention Entropy')
    axes[1, 1].set_ylabel('Maximum Attention Weight')
    axes[1, 1].set_title('Entropy vs Max Attention\n(Bottom-right = Most Collapsed)')
    
    axes[1, 1].axhline(0.7, color='orange', linestyle='--', alpha=0.5)
    axes[1, 1].axvline(1.0, color='orange', linestyle='--', alpha=0.5)
    axes[1, 1].grid(True, alpha=0.3)
    
    correlation = np.corrcoef(entropies, max_attentions)[0, 1]
    axes[1, 1].text(0.05, 0.95, f'Correlation: {correlation:.3f}', 
                    transform=axes[1, 1].transAxes, fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.suptitle('Attention Distribution Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/attention_distribution_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()


def plot_instance_ablation_results(diagnostic_results: Dict[str, Any], output_dir: str):
    """
    Visualize instance ablation test results.
    
    Args:
        diagnostic_results: Results from MIL diagnostics  
        output_dir: Directory to save plots
    """
    ablation_data = diagnostic_results['instance_ablation']
    
    k_values = []
    accuracies = []
    accuracy_drops = []
    relative_drops = []
    
    original_acc = ablation_data['original_accuracy']
    
    for key, value in ablation_data.items():
        if key.startswith('top_') and key.endswith('_removed'):
            k = int(key.split('_')[1])
            k_values.append(k)
            accuracies.append(value['accuracy'])
            accuracy_drops.append(value['accuracy_drop'])
            relative_drops.append(value['relative_drop_percent'])
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    axes[0].plot([0] + k_values, [original_acc] + accuracies, 'o-', 
                 linewidth=2, markersize=8, color='steelblue')
    axes[0].axhline(original_acc, color='red', linestyle='--', alpha=0.7, 
                    label=f'Original: {original_acc:.3f}')
    axes[0].set_xlabel('Number of Top Instances Removed')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Accuracy After Instance Removal')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks([0] + k_values)
    
    axes[1].bar(k_values, accuracy_drops, alpha=0.7, color='orange', edgecolor='black')
    axes[1].set_xlabel('Number of Top Instances Removed')
    axes[1].set_ylabel('Accuracy Drop')
    axes[1].set_title('Absolute Accuracy Drop')
    axes[1].grid(True, alpha=0.3)
    
    for i, v in enumerate(accuracy_drops):
        axes[1].text(k_values[i], v + 0.005, f'{v:.3f}', 
                     ha='center', va='bottom', fontweight='bold')
    
    colors = ['green' if x < 10 else 'orange' if x < 30 else 'red' for x in relative_drops]
    bars = axes[2].bar(k_values, relative_drops, alpha=0.7, color=colors, edgecolor='black')
    axes[2].set_xlabel('Number of Top Instances Removed')
    axes[2].set_ylabel('Relative Accuracy Drop (%)')
    axes[2].set_title('Relative Accuracy Drop')
    axes[2].grid(True, alpha=0.3)
    
    axes[2].axhline(10, color='orange', linestyle='--', alpha=0.7, label='Moderate concern')
    axes[2].axhline(30, color='red', linestyle='--', alpha=0.7, label='High concern')
    axes[2].legend()
    
    for i, v in enumerate(relative_drops):
        axes[2].text(k_values[i], v + 1, f'{v:.1f}%', 
                     ha='center', va='bottom', fontweight='bold')
    
    plt.suptitle('Instance Ablation Test Results', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/instance_ablation_results.png", dpi=300, bbox_inches='tight')
    plt.close()


def plot_bag_size_analysis(diagnostic_results: Dict[str, Any], output_dir: str):
    """
    Visualize bag size correlation analysis.
    
    Args:
        diagnostic_results: Results from MIL diagnostics
        output_dir: Directory to save plots  
    """
    bag_data = diagnostic_results['bag_size_correlation']
    
    bag_sizes = np.array(bag_data['raw_bag_sizes'])
    accuracies = np.array(bag_data['raw_accuracies'])
    correlation = bag_data['correlation']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    axes[0, 0].scatter(bag_sizes, accuracies, alpha=0.6, color='steelblue')
    
    z = np.polyfit(bag_sizes, accuracies, 1)
    p = np.poly1d(z)
    axes[0, 0].plot(bag_sizes, p(bag_sizes), "r--", alpha=0.8, linewidth=2)
    
    axes[0, 0].set_xlabel('Bag Size (Number of Instances)')
    axes[0, 0].set_ylabel('Accuracy (1=Correct, 0=Incorrect)')
    axes[0, 0].set_title(f'Bag Size vs Accuracy\nCorrelation: {correlation:.3f}')
    axes[0, 0].grid(True, alpha=0.3)
    
    if abs(correlation) > 0.3:
        color = 'red'
        interpretation = 'Strong correlation - concerning!'
    elif abs(correlation) > 0.15:
        color = 'orange'  
        interpretation = 'Moderate correlation'
    else:
        color = 'green'
        interpretation = 'Weak correlation - good!'
    
    axes[0, 0].text(0.05, 0.95, interpretation, transform=axes[0, 0].transAxes, 
                    fontsize=10, color=color, fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    axes[0, 1].hist(bag_sizes, bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
    axes[0, 1].axvline(np.mean(bag_sizes), color='red', linestyle='--',
                       label=f'Mean: {np.mean(bag_sizes):.1f}')
    axes[0, 1].axvline(np.median(bag_sizes), color='orange', linestyle='--',
                       label=f'Median: {np.median(bag_sizes):.1f}')
    axes[0, 1].set_xlabel('Bag Size')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Bag Size Distribution')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    bin_stats = bag_data['bin_analysis']
    if bin_stats:
        bin_labels = [stat['bin_range'] for stat in bin_stats]
        bin_accuracies = [stat['accuracy'] for stat in bin_stats]
        bin_counts = [stat['count'] for stat in bin_stats]
        
        bars = axes[1, 0].bar(range(len(bin_labels)), bin_accuracies, 
                             alpha=0.7, color='coral', edgecolor='black')
        axes[1, 0].set_xlabel('Bag Size Bins')
        axes[1, 0].set_ylabel('Mean Accuracy')
        axes[1, 0].set_title('Accuracy by Bag Size Bins')
        axes[1, 0].set_xticks(range(len(bin_labels)))
        axes[1, 0].set_xticklabels(bin_labels, rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        for i, (bar, count) in enumerate(zip(bars, bin_counts)):
            height = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'n={count}', ha='center', va='bottom', fontsize=9)
    
    q1, q2, q3 = np.percentile(bag_sizes, [25, 50, 75])
    
    groups = []
    group_labels = []
    
    mask_q1 = bag_sizes <= q1
    if np.sum(mask_q1) > 0:
        groups.append(accuracies[mask_q1])
        group_labels.append(f'Q1\n(≤{q1:.0f})')
    
    mask_q2 = (bag_sizes > q1) & (bag_sizes <= q2)
    if np.sum(mask_q2) > 0:
        groups.append(accuracies[mask_q2])
        group_labels.append(f'Q2\n({q1:.0f}-{q2:.0f})')
    
    mask_q3 = (bag_sizes > q2) & (bag_sizes <= q3)
    if np.sum(mask_q3) > 0:
        groups.append(accuracies[mask_q3])
        group_labels.append(f'Q3\n({q2:.0f}-{q3:.0f})')
    
    mask_q4 = bag_sizes > q3
    if np.sum(mask_q4) > 0:
        groups.append(accuracies[mask_q4])
        group_labels.append(f'Q4\n(>{q3:.0f})')
    
    if groups:
        bp = axes[1, 1].boxplot(groups, labels=group_labels, patch_artist=True)
        
        colors = ['lightblue', 'lightgreen', 'lightyellow', 'lightcoral']
        for patch, color in zip(bp['boxes'], colors[:len(groups)]):
            patch.set_facecolor(color)
        
        axes[1, 1].set_xlabel('Bag Size Quartiles')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].set_title('Accuracy Distribution by Bag Size Quartiles')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Bag Size Correlation Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/bag_size_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()


def plot_instance_memorization_analysis(diagnostic_results: Dict[str, Any], output_dir: str):
    """
    Visualize instance memorization analysis.
    
    Args:
        diagnostic_results: Results from MIL diagnostics
        output_dir: Directory to save plots
    """
    memorization_data = diagnostic_results['instance_memorization']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    feature_stats = memorization_data['feature_similarity_stats']
    high_attn_stats = memorization_data['high_attention_similarity']
    attention_stats = memorization_data['attention_stats']
    
    mean_sim = feature_stats['mean_similarity']
    std_sim = feature_stats['std_similarity']
    
    n_comparisons = memorization_data['total_comparisons']
    approx_similarities = np.random.normal(mean_sim, std_sim, n_comparisons)
    approx_similarities = np.clip(approx_similarities, -1, 1)
    
    axes[0, 0].hist(approx_similarities, bins=30, alpha=0.7, color='lightblue', edgecolor='black')
    axes[0, 0].axvline(mean_sim, color='red', linestyle='--',
                       label=f'Mean: {mean_sim:.3f}')
    axes[0, 0].axvline(0.8, color='orange', linestyle='--', alpha=0.7,
                       label='High similarity threshold')
    axes[0, 0].set_xlabel('Feature Similarity (Cosine)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Top-Instance Feature Similarity Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    total_pairs = memorization_data['total_comparisons']
    high_sim_pairs = feature_stats['high_similarity_pairs']
    high_sim_percentage = (high_sim_pairs / total_pairs) * 100
    
    categories = ['Low Similarity\n(<0.8)', 'High Similarity\n(≥0.8)']
    values = [total_pairs - high_sim_pairs, high_sim_pairs]
    colors = ['lightgreen', 'lightcoral']
    
    wedges, texts, autotexts = axes[0, 1].pie(values, labels=categories, colors=colors,
                                             autopct='%1.1f%%', startangle=90)
    axes[0, 1].set_title(f'Feature Similarity Distribution\n{high_sim_pairs}/{total_pairs} High Similarity Pairs')
    
    mean_top_attn = attention_stats['mean_top_attention']
    std_top_attn = attention_stats['std_top_attention']
    high_attn_instances = attention_stats['high_attention_instances']
    
    n_bags = len(diagnostic_results['attention_collapse']['entropies'])
    approx_attentions = np.random.normal(mean_top_attn, std_top_attn, n_bags)
    approx_attentions = np.clip(approx_attentions, 0, 1)
    
    axes[1, 0].hist(approx_attentions, bins=30, alpha=0.7, color='lightyellow', edgecolor='black')
    axes[1, 0].axvline(mean_top_attn, color='red', linestyle='--',
                       label=f'Mean: {mean_top_attn:.3f}')
    axes[1, 0].axvline(0.5, color='orange', linestyle='--', alpha=0.7,
                       label='High attention threshold')
    axes[1, 0].set_xlabel('Top Instance Attention Weight')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Top-Attended Instance Weights')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].axis('off')
    
    summary_text = f"""
INSTANCE MEMORIZATION SUMMARY

Feature Similarity:
• Mean similarity: {mean_sim:.3f}
• High similarity pairs: {high_sim_pairs}/{total_pairs} ({high_sim_percentage:.1f}%)

High-Attention Pairs:
• Count: {high_attn_stats['count_pairs']}
• Mean similarity: {high_attn_stats['mean_similarity']:.3f}

Attention Statistics:
• Mean top attention: {mean_top_attn:.3f}
• High attention instances: {high_attn_instances}

INTERPRETATION:
{memorization_data['interpretation']['message']}
    """
    
    axes[1, 1].text(0.1, 0.9, summary_text, transform=axes[1, 1].transAxes,
                    fontsize=11, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.suptitle('Instance Memorization Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/instance_memorization_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()


def create_diagnostic_summary_plot(diagnostic_results: Dict[str, Any], output_dir: str):
    """
    Create a comprehensive summary plot of all diagnostic results.
    
    Args:
        diagnostic_results: Results from MIL diagnostics
        output_dir: Directory to save plots
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    tests = ['Attention\nCollapse', 'Instance\nAblation', 'Bag Size\nCorrelation', 'Instance\nMemorization']
    severities = []
    colors = []
    
    for test_key in ['attention_collapse', 'instance_ablation', 'bag_size_correlation', 'instance_memorization']:
        severity = diagnostic_results[test_key]['interpretation']['severity']
        if severity == 'high':
            severities.append(3)
            colors.append('red')
        elif severity == 'moderate':
            severities.append(2)
            colors.append('orange')
        else:
            severities.append(1)
            colors.append('green')
    
    bars = axes[0, 0].bar(tests, severities, color=colors, alpha=0.7, edgecolor='black')
    axes[0, 0].set_ylabel('Severity Level')
    axes[0, 0].set_title('Diagnostic Test Severity Overview')
    axes[0, 0].set_ylim(0, 3.5)
    axes[0, 0].grid(True, alpha=0.3)
    
    severity_labels = ['Low', 'Medium', 'High']
    for bar, severity in zip(bars, severities):
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width()/2., height + 0.05,
                       severity_labels[severity-1], ha='center', va='bottom', fontweight='bold')
    
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='green', alpha=0.7, label='Low'),
                      Patch(facecolor='orange', alpha=0.7, label='Medium'),
                      Patch(facecolor='red', alpha=0.7, label='High')]
    axes[0, 0].legend(handles=legend_elements, loc='upper right')
    
    key_metrics = {
        'Attention Collapse %': diagnostic_results['attention_collapse']['interpretation']['collapse_percentage'],
        'Top-1 Ablation Drop %': diagnostic_results['instance_ablation']['interpretation']['top_1_drop_percent'],
        'Bag Size Correlation': abs(diagnostic_results['bag_size_correlation']['correlation']) * 100,
        'High Similarity %': diagnostic_results['instance_memorization']['interpretation']['high_similarity_percentage']
    }
    
    metric_names = list(key_metrics.keys())
    metric_values = list(key_metrics.values())
    metric_colors = ['red' if v > 30 else 'orange' if v > 15 else 'green' for v in metric_values]
    
    bars = axes[0, 1].barh(metric_names, metric_values, color=metric_colors, alpha=0.7, edgecolor='black')
    axes[0, 1].set_xlabel('Percentage / Score')
    axes[0, 1].set_title('Key Diagnostic Metrics')
    axes[0, 1].grid(True, alpha=0.3)
    
    for bar, value in zip(bars, metric_values):
        width = bar.get_width()
        axes[0, 1].text(width + 1, bar.get_y() + bar.get_height()/2.,
                       f'{value:.1f}', ha='left', va='center', fontweight='bold')
    
    overall = diagnostic_results['overall_assessment']
    
    axes[1, 0].axis('off')
    assessment_text = f"""
OVERALL ASSESSMENT: {overall['overall_severity'].upper()}

{overall['overall_message']}

ISSUES DETECTED:
"""
    
    if overall['issues_detected']:
        for issue in overall['issues_detected']:
            assessment_text += f"• {issue}\n"
    else:
        assessment_text += "• None detected\n"
    
    assessment_text += f"""
RECOMMENDATIONS:
"""
    
    if overall['recommendations']:
        for rec in overall['recommendations']:
            assessment_text += f"• {rec}\n"
    else:
        assessment_text += "• Continue current approach\n"
    
    if overall['overall_severity'] == 'high':
        text_color = 'red'
        bg_color = 'mistyrose'
    elif overall['overall_severity'] == 'moderate':
        text_color = 'darkorange'
        bg_color = 'papayawhip'
    else:
        text_color = 'darkgreen'
        bg_color = 'lightgreen'
    
    axes[1, 0].text(0.05, 0.95, assessment_text, transform=axes[1, 0].transAxes,
                    fontsize=10, verticalalignment='top', color=text_color,
                    bbox=dict(boxstyle='round', facecolor=bg_color, alpha=0.8))
    
    severity_counts = [severities.count(1), severities.count(2), severities.count(3)]
    severity_labels_pie = ['Low', 'Medium', 'High']
    colors_pie = ['green', 'orange', 'red']
    
    non_zero_indices = [i for i, count in enumerate(severity_counts) if count > 0]
    severity_counts_filtered = [severity_counts[i] for i in non_zero_indices]
    severity_labels_filtered = [severity_labels_pie[i] for i in non_zero_indices]
    colors_filtered = [colors_pie[i] for i in non_zero_indices]
    
    if severity_counts_filtered:
        wedges, texts, autotexts = axes[1, 1].pie(severity_counts_filtered, 
                                                 labels=severity_labels_filtered,
                                                 colors=colors_filtered,
                                                 autopct='%1.0f', startangle=90)
        axes[1, 1].set_title('Severity Distribution\n(Number of Tests)')
    else:
        axes[1, 1].text(0.5, 0.5, 'No Data', transform=axes[1, 1].transAxes,
                       ha='center', va='center', fontsize=16)
        axes[1, 1].set_title('Severity Distribution')
    
    plt.suptitle('MIL Diagnostic Summary Dashboard', fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/diagnostic_summary_dashboard.png", dpi=300, bbox_inches='tight')
    plt.close()


def create_all_diagnostic_visualizations(diagnostic_results: Dict[str, Any], output_dir: str):
    """
    Create all diagnostic visualizations.
    
    Args:
        diagnostic_results: Complete diagnostic results from MILDiagnostics
        output_dir: Directory to save all plots
    """
    print("Creating comprehensive diagnostic visualizations...")
    
    plot_attention_distribution_analysis(diagnostic_results, output_dir)
    plot_instance_ablation_results(diagnostic_results, output_dir)
    plot_bag_size_analysis(diagnostic_results, output_dir)
    plot_instance_memorization_analysis(diagnostic_results, output_dir)
    create_diagnostic_summary_plot(diagnostic_results, output_dir)
    
    print(f"✅ All diagnostic visualizations saved to {output_dir}")
    print("📊 Files created:")
    print("   • attention_distribution_analysis.png")
    print("   • instance_ablation_results.png") 
    print("   • bag_size_analysis.png")
    print("   • instance_memorization_analysis.png")
    print("   • diagnostic_summary_dashboard.png")

def plot_confusion_matrix(cm, class_names, title, output_path, normalize='row'):
    """
    Plot and save confusion matrix with row-wise or column-wise percentage normalization.
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        title: Plot title
        output_path: Output file path
        normalize: 'row' (default) or 'col' - whether to normalize by rows or columns
    """
    plt.figure(figsize=(10, 8))
    
    if normalize == 'row':
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_norm = np.nan_to_num(cm_norm, nan=0.0) * 100
        axis_label = 'Predicted'
        y_axis_label = 'Actual'
    elif normalize == 'col':
        cm_norm = cm.astype('float') / cm.sum(axis=0)[np.newaxis, :]
        cm_norm = np.nan_to_num(cm_norm, nan=0.0) * 100
        axis_label = 'Predicted'
        y_axis_label = 'Actual'
    else:
        raise ValueError("normalize must be 'row' or 'col'")
    
    annot = np.empty_like(cm_norm).astype(str)
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            annot[i, j] = f"{cm_norm[i, j]:.1f}%"
    
    sns.heatmap(cm_norm, annot=annot, fmt='', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel(axis_label)
    plt.ylabel(y_axis_label)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_per_class_metrics(metrics_df, title, output_path):
    """Plot per-class precision, recall, and F1-score."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    axes[0].bar(metrics_df.index, metrics_df['precision'])
    axes[0].set_title('Precision by Class')
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Precision')
    axes[0].tick_params(axis='x', rotation=45)
    for label in axes[0].get_xticklabels():
        label.set_ha('right')
    
    axes[1].bar(metrics_df.index, metrics_df['recall'])
    axes[1].set_title('Recall by Class')
    axes[1].set_xlabel('Class')
    axes[1].set_ylabel('Recall')
    axes[1].tick_params(axis='x', rotation=45)
    for label in axes[1].get_xticklabels():
        label.set_ha('right')
    
    axes[2].bar(metrics_df.index, metrics_df['f1'])
    axes[2].set_title('F1-Score by Class')
    axes[2].set_xlabel('Class')
    axes[2].set_ylabel('F1-Score')
    axes[2].tick_params(axis='x', rotation=45)
    for label in axes[2].get_xticklabels():
        label.set_ha('right')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_training_metrics(train_metrics, val_metrics, metric_name, title, output_path, val_full_metrics=None):
    """Plot training and validation metrics over epochs."""
    plt.figure(figsize=(12, 6))

    if train_metrics:
        plt.plot(train_metrics, label=f'Training {metric_name}', marker='o', alpha=0.8)

    plt.plot(val_metrics, label=f'Validation {metric_name}', marker='s', alpha=0.8)

    if val_full_metrics is not None and len(val_full_metrics) > 0:
        plt.plot(val_full_metrics, label=f'Validation Full-Slide {metric_name}',
                marker='^', linestyle='--', alpha=0.8)

    plt.xlabel('Epoch')
    plt.ylabel(metric_name)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_roc_curve(y_true, y_proba, class_names, title, output_path):
    """
    Plot ROC curve for binary classification.
    
    Args:
        y_true: True binary labels (0, 1)
        y_proba: Predicted probabilities for the positive class
        class_names: List of class names [negative_class, positive_class]
        title: Plot title
        output_path: Output file path
    
    Returns:
        float: ROC AUC score
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return roc_auc


def plot_precision_recall_curve(y_true, y_proba, class_names, title, output_path):
    """
    Plot Precision-Recall curve for binary classification.
    
    Args:
        y_true: True binary labels (0, 1)
        y_proba: Predicted probabilities for the positive class
        class_names: List of class names [negative_class, positive_class]
        title: Plot title
        output_path: Output file path
    
    Returns:
        float: Average Precision (AUPRC) score
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    average_precision = average_precision_score(y_true, y_proba)
    
    positive_ratio = np.mean(y_true)
    
    plt.figure(figsize=(8, 8))
    plt.plot(recall, precision, color='darkorange', lw=2, 
             label=f'PR curve (AP = {average_precision:.3f})')
    plt.axhline(y=positive_ratio, color='navy', lw=2, linestyle='--', 
                label=f'Random classifier (AP = {positive_ratio:.3f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall (Sensitivity)')
    plt.ylabel('Precision')
    plt.title(title)
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    
    plt.text(0.02, 0.95, f'Positive class: {class_names[1]}', 
             transform=plt.gca().transAxes, fontsize=10,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    plt.text(0.02, 0.88, f'Prevalence: {positive_ratio:.1%}', 
             transform=plt.gca().transAxes, fontsize=10,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return average_precision
