
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from sklearn.metrics import accuracy_score, f1_score
import os
import json
from typing import Dict, List, Tuple, Optional, Any


class MILDiagnostics:
    """Comprehensive diagnostic analysis for Multiple Instance Learning models."""
    
    def __init__(self, model, dataloader, class_names, device=None):
        """
        Initialize MIL diagnostics.
        
        Args:
            model: Trained MIL model with attention mechanism
            dataloader: DataLoader for evaluation (validation or test set)
            class_names: List of class names
            device: PyTorch device
        """
        self.model = model
        self.dataloader = dataloader
        self.class_names = class_names
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.attention_data = []
        self.bag_data = []
        self.predictions_data = []
        
    def extract_attention_and_predictions(self):
        """Extract attention weights, predictions, and bag information from the model."""
        print("Extracting attention weights and predictions...")
        
        self.model.eval()
        
        with torch.no_grad():
            for batch_idx, (features, labels) in enumerate(self.dataloader):
                features = features.to(self.device)
                labels = labels.to(self.device).long()
                
                attention_weights = self.model.compute_attention(features)
                outputs = self.model(features)
                
                probs = F.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)
                
                for i in range(features.size(0)):
                    bag_features = features[i]
                    bag_attention = attention_weights[i]
                    bag_label = labels[i].item()
                    bag_pred = preds[i].item()
                    bag_probs = probs[i]
                    
                    non_zero_mask = torch.any(bag_features != 0, dim=1)
                    actual_instances = torch.sum(non_zero_mask).item()
                    
                    self.attention_data.append({
                        'bag_idx': batch_idx * self.dataloader.batch_size + i,
                        'attention_weights': bag_attention[:actual_instances].cpu().numpy(),
                        'actual_instances': actual_instances,
                        'label': bag_label,
                        'prediction': bag_pred,
                        'probabilities': bag_probs.cpu().numpy(),
                        'features': bag_features[:actual_instances].cpu().numpy()
                    })
        
        print(f"Extracted data from {len(self.attention_data)} bags")
        
    def analyze_attention_collapse(self) -> Dict[str, Any]:
        """
        Analyze attention collapse - when model focuses on too few instances.
        
        Returns:
            Dictionary with attention collapse metrics
        """
        print("Analyzing attention collapse...")
        
        entropies = []
        max_attentions = []
        top_k_percentages = []
        
        for bag_data in self.attention_data:
            attention = bag_data['attention_weights']
            
            entropy = -np.sum(attention * np.log(attention + 1e-8))
            entropies.append(entropy)
            
            max_attention = np.max(attention)
            max_attentions.append(max_attention)
            
            if len(attention) >= 3:
                top_3_percentage = np.sum(np.sort(attention)[-3:])
                top_k_percentages.append(top_3_percentage)
        
        results = {
            'mean_entropy': np.mean(entropies),
            'std_entropy': np.std(entropies),
            'mean_max_attention': np.mean(max_attentions),
            'std_max_attention': np.std(max_attentions),
            'mean_top3_percentage': np.mean(top_k_percentages) if top_k_percentages else 0,
            'attention_collapse_score': np.mean(max_attentions),
            'low_entropy_bags': np.sum(np.array(entropies) < 1.0),
            'high_max_attention_bags': np.sum(np.array(max_attentions) > 0.7),
            'total_bags': len(entropies),
            'entropies': entropies,
            'max_attentions': max_attentions,
            'top_k_percentages': top_k_percentages
        }
        collapse_percentage = (results['high_max_attention_bags'] / results['total_bags']) * 100
        results['interpretation'] = {
           'severity': 'high' if collapse_percentage > 50 else 'medium' if collapse_percentage > 20 else 'low',
           'collapse_percentage': collapse_percentage,
           'recommendation': self._get_attention_collapse_recommendation(collapse_percentage)
        }
       
        return results
    def _get_attention_collapse_recommendation(self, collapse_percentage):
        """Get recommendations based on attention collapse analysis."""
        collapse_pct = collapse_percentage 
        
        if collapse_pct > 50:
            return (
                "SEVERE attention collapse detected! Consider: "
                "1) Increase attention dropout, "
                "2) Add attention regularization losses, "
                "3) Use attention smoothing techniques, "
                "4) Reduce model capacity"
            )
        elif collapse_pct > 20:
            return (
                "MODERATE attention collapse. Consider: "
                "1) Slight increase in attention dropout, "
                "2) Monitor attention diversity during training, "
                "3) Consider attention entropy regularization"
            )
        else:
            return "Attention distribution looks healthy!"
    
    def instance_ablation_test(self, top_k_values=[1, 2, 3, 5]) -> Dict[str, Any]:
        """
        Test model robustness by removing top-k attended instances.
        
        Args:
            top_k_values: List of k values to test
            
        Returns:
            Dictionary with ablation test results
        """
        print("Running instance ablation test...")
        
        self.model.eval()
        original_accuracy = self._calculate_current_accuracy()
        
        ablation_results = {'original_accuracy': original_accuracy}
        
        for k in top_k_values:
            print(f"  Testing removal of top-{k} instances...")
            accuracies_per_k = []
            
            with torch.no_grad():
                for batch_idx, (features, labels) in enumerate(self.dataloader):
                    features = features.to(self.device)
                    labels = labels.to(self.device).long()
                    
                    attention_weights = self.model.compute_attention(features)
                    
                    ablated_features = features.clone()
                    
                    for i in range(features.size(0)):
                        bag_attention = attention_weights[i]
                        bag_features = features[i]
                        
                        non_zero_mask = torch.any(bag_features != 0, dim=1)
                        actual_instances = torch.sum(non_zero_mask).item()
                        
                        if actual_instances > k:
                            _, top_k_indices = torch.topk(bag_attention[:actual_instances], k)
                            
                            ablated_features[i, top_k_indices] = 0
                    
                    ablated_outputs = self.model(ablated_features)
                    ablated_preds = torch.argmax(ablated_outputs, dim=1)
                    
                    batch_accuracy = accuracy_score(
                        labels.cpu().numpy(), 
                        ablated_preds.cpu().numpy()
                    )
                    accuracies_per_k.append(batch_accuracy)
            
            avg_accuracy_k = np.mean(accuracies_per_k)
            accuracy_drop = original_accuracy - avg_accuracy_k
            relative_drop = (accuracy_drop / original_accuracy) * 100
            
            ablation_results[f'top_{k}_removed'] = {
                'accuracy': avg_accuracy_k,
                'accuracy_drop': accuracy_drop,
                'relative_drop_percent': relative_drop
            }
        
        ablation_results['interpretation'] = self._interpret_ablation_results(ablation_results)
        
        return ablation_results
    
    def _interpret_ablation_results(self, results):
        """Interpret ablation test results."""
        top_1_drop = results.get('top_1_removed', {}).get('relative_drop_percent', 0)
        
        if top_1_drop > 40:
            severity = 'severe'
            message = "SEVERE dependency on single instances! Model likely memorizing specific instances."
        elif top_1_drop > 20:
            severity = 'moderate'
            message = "MODERATE dependency on top instances. Some overfitting to specific instances likely."
        else:
            severity = 'low'
            message = "Good robustness! Model doesn't over-depend on specific instances."
        
        return {
            'severity': severity,
            'message': message,
            'top_1_drop_percent': top_1_drop
        }
    
    def analyze_bag_size_correlation(self) -> Dict[str, Any]:
        """
        Analyze correlation between bag size and model performance.
        
        Returns:
            Dictionary with bag size analysis results
        """
        print("Analyzing bag size correlation...")
        
        bag_sizes = []
        accuracies = []
        predictions = []
        labels = []
        
        for bag_data in self.attention_data:
            bag_sizes.append(bag_data['actual_instances'])
            predictions.append(bag_data['prediction'])
            labels.append(bag_data['label'])
            accuracies.append(int(bag_data['prediction'] == bag_data['label']))
        
        bag_sizes = np.array(bag_sizes)
        accuracies = np.array(accuracies)
        
        correlation = np.corrcoef(bag_sizes, accuracies)[0, 1]
        
        bin_edges = np.percentile(bag_sizes, [0, 25, 50, 75, 100])
        bin_stats = []
        
        for i in range(len(bin_edges) - 1):
            mask = (bag_sizes >= bin_edges[i]) & (bag_sizes < bin_edges[i + 1])
            if i == len(bin_edges) - 2:
                mask = (bag_sizes >= bin_edges[i]) & (bag_sizes <= bin_edges[i + 1])
            
            if np.sum(mask) > 0:
                bin_stats.append({
                    'bin_range': f"{bin_edges[i]:.0f}-{bin_edges[i+1]:.0f}",
                    'count': np.sum(mask),
                    'accuracy': np.mean(accuracies[mask]),
                    'mean_bag_size': np.mean(bag_sizes[mask])
                })
        
        results = {
            'correlation': correlation,
            'bag_size_stats': {
                'mean': np.mean(bag_sizes),
                'std': np.std(bag_sizes),
                'min': np.min(bag_sizes),
                'max': np.max(bag_sizes),
                'median': np.median(bag_sizes)
            },
            'bin_analysis': bin_stats,
            'raw_bag_sizes': bag_sizes.tolist(),
            'raw_accuracies': accuracies.tolist()
        }
        
        if abs(correlation) > 0.3:
            severity = 'high'
            message = f"STRONG correlation ({correlation:.3f}) between bag size and performance! Model may not be learning proper aggregation."
        elif abs(correlation) > 0.15:
            severity = 'moderate'
            message = f"MODERATE correlation ({correlation:.3f}) detected. Monitor bag size effects."
        else:
            severity = 'low'
            message = f"Low correlation ({correlation:.3f}). Good bag-level aggregation."
        
        results['interpretation'] = {
            'severity': severity,
            'message': message,
            'correlation_strength': abs(correlation)
        }
        
        return results
    
    def analyze_instance_memorization(self) -> Dict[str, Any]:
        """
        Analyze if the model is memorizing specific instances across different bags.
        
        Returns:
            Dictionary with instance memorization analysis
        """
        print("Analyzing instance memorization patterns...")
        
        top_instance_features = []
        top_instance_attentions = []
        
        for bag_data in self.attention_data:
            features = bag_data['features']
            attention = bag_data['attention_weights']
            
            top_idx = np.argmax(attention)
            top_feature = features[top_idx]
            top_attention = attention[top_idx]
            
            top_instance_features.append(top_feature)
            top_instance_attentions.append(top_attention)
        
        feature_similarities = []
        high_attention_pairs = []
        
        for i in range(len(top_instance_features)):
            for j in range(i + 1, len(top_instance_features)):
                feat_i = top_instance_features[i]
                feat_j = top_instance_features[j]
                
                similarity = np.dot(feat_i, feat_j) / (np.linalg.norm(feat_i) * np.linalg.norm(feat_j) + 1e-8)
                feature_similarities.append(similarity)
                
                if top_instance_attentions[i] > 0.5 and top_instance_attentions[j] > 0.5:
                    high_attention_pairs.append(similarity)
        
        attention_stats = {
            'mean_top_attention': np.mean(top_instance_attentions),
            'std_top_attention': np.std(top_instance_attentions),
            'high_attention_instances': np.sum(np.array(top_instance_attentions) > 0.5)
        }
        
        results = {
            'feature_similarity_stats': {
                'mean_similarity': np.mean(feature_similarities),
                'std_similarity': np.std(feature_similarities),
                'high_similarity_pairs': np.sum(np.array(feature_similarities) > 0.8)
            },
            'high_attention_similarity': {
                'mean_similarity': np.mean(high_attention_pairs) if high_attention_pairs else 0,
                'count_pairs': len(high_attention_pairs)
            },
            'attention_stats': attention_stats,
            'total_comparisons': len(feature_similarities)
        }
        
        high_sim_percentage = (results['feature_similarity_stats']['high_similarity_pairs'] / 
                             len(feature_similarities)) * 100
        
        if high_sim_percentage > 20:
            severity = 'high'
            message = f"LIKELY instance memorization! {high_sim_percentage:.1f}% of top-attended instances are highly similar."
        elif high_sim_percentage > 10:
            severity = 'moderate'
            message = f"POSSIBLE instance memorization. {high_sim_percentage:.1f}% similarity in top instances."
        else:
            severity = 'low'
            message = f"Low instance memorization risk. {high_sim_percentage:.1f}% high similarity."
        
        results['interpretation'] = {
            'severity': severity,
            'message': message,
            'high_similarity_percentage': high_sim_percentage
        }
        
        return results
    
    def _calculate_current_accuracy(self):
        """Calculate current model accuracy on the dataset."""
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for features, labels in self.dataloader:
                features = features.to(self.device)
                labels = labels.to(self.device).long()
                
                outputs = self.model(features)
                preds = torch.argmax(outputs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        return accuracy_score(all_labels, all_preds)
    
    def run_comprehensive_diagnostics(self) -> Dict[str, Any]:
        """
        Run all diagnostic tests and return comprehensive results.
        
        Returns:
            Dictionary with all diagnostic results
        """
        print("Running comprehensive MIL diagnostics...")
        print("=" * 60)
        
        self.extract_attention_and_predictions()
        
        results = {
            'attention_collapse': self.analyze_attention_collapse(),
            'instance_ablation': self.instance_ablation_test(),
            'bag_size_correlation': self.analyze_bag_size_correlation(),
            'instance_memorization': self.analyze_instance_memorization()
        }
        
        results['overall_assessment'] = self._generate_overall_assessment(results)
        
        return results
    
    def _generate_overall_assessment(self, results):
        """Generate overall assessment and recommendations."""
        issues = []
        recommendations = []
        
        if results['attention_collapse']['interpretation']['severity'] == 'high':
            issues.append("Severe attention collapse")
            recommendations.append("Increase attention dropout and add attention regularization")
        elif results['attention_collapse']['interpretation']['severity'] == 'medium':
            issues.append("Moderate attention collapse")
            recommendations.append("Consider attention dropout or entropy regularization")
        
        if results['instance_ablation']['interpretation']['severity'] == 'severe':
            issues.append("Over-dependence on specific instances")
            recommendations.append("Add instance-level dropout and data augmentation")
        elif results['instance_ablation']['interpretation']['severity'] == 'moderate':
            issues.append("Some dependence on top instances")
            recommendations.append("Monitor instance importance and consider regularization")
        
        if results['bag_size_correlation']['interpretation']['severity'] == 'high':
            issues.append("Strong bag size correlation")
            recommendations.append("Improve bag-level aggregation and add bag size regularization")
        
        if results['instance_memorization']['interpretation']['severity'] == 'high':
            issues.append("Likely instance memorization")
            recommendations.append("Add feature noise, instance dropout, and stronger regularization")
        
        high_severity_count = sum(1 for test in ['attention_collapse', 'instance_ablation', 
                                               'bag_size_correlation', 'instance_memorization']
                                if results[test]['interpretation']['severity'] == 'high')
        
        if high_severity_count >= 2:
            overall_severity = 'high'
            overall_message = "SIGNIFICANT overfitting detected across multiple tests!"
        elif high_severity_count == 1:
            overall_severity = 'moderate'
            overall_message = "Some overfitting patterns detected."
        else:
            overall_severity = 'low'
            overall_message = "Model appears to generalize well."
        
        return {
            'overall_severity': overall_severity,
            'overall_message': overall_message,
            'issues_detected': issues,
            'recommendations': recommendations,
            'high_severity_tests': high_severity_count
        }
    
    def save_diagnostic_report(self, results, output_path):
        """Save comprehensive diagnostic report to JSON."""
        print(f"Saving diagnostic report to {output_path}")
        
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {key: convert_numpy(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            else:
                return obj
        
        serializable_results = convert_numpy(results)
        
        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Diagnostic report saved successfully!")


def print_diagnostic_summary(results: Dict[str, Any]):
    """Print a comprehensive summary of diagnostic results."""
    print("\n" + "=" * 80)
    print("MIL DIAGNOSTIC RESULTS SUMMARY")
    print("=" * 80)
    
    overall = results['overall_assessment']
    print(f"📊 OVERALL ASSESSMENT: {overall['overall_severity'].upper()}")
    print(f"   {overall['overall_message']}")
    
    if overall['issues_detected']:
        print(f"\n❌ ISSUES DETECTED:")
        for issue in overall['issues_detected']:
            print(f"   • {issue}")
    
    if overall['recommendations']:
        print(f"\n💡 RECOMMENDATIONS:")
        for rec in overall['recommendations']:
            print(f"   • {rec}")
    
    print(f"\n" + "=" * 80)
    print("DETAILED TEST RESULTS")
    print("=" * 80)
    
    attn_collapse = results['attention_collapse']
    print(f"\n🔍 ATTENTION COLLAPSE ANALYSIS:")
    print(f"   Severity: {attn_collapse['interpretation']['severity'].upper()}")
    print(f"   Collapse percentage: {attn_collapse['interpretation']['collapse_percentage']:.1f}%")
    print(f"   Mean attention entropy: {attn_collapse['mean_entropy']:.3f}")
    print(f"   Mean max attention: {attn_collapse['mean_max_attention']:.3f}")
    print(f"   Recommendation: {attn_collapse['interpretation']['recommendation']}")
    
    ablation = results['instance_ablation']
    print(f"\n🧪 INSTANCE ABLATION TEST:")
    print(f"   Severity: {ablation['interpretation']['severity'].upper()}")
    print(f"   Original accuracy: {ablation['original_accuracy']:.3f}")
    for key, value in ablation.items():
        if key.startswith('top_') and key.endswith('_removed'):
            k = key.split('_')[1]
            print(f"   Top-{k} removed: {value['accuracy']:.3f} "
                  f"(drop: {value['relative_drop_percent']:.1f}%)")
    print(f"   Assessment: {ablation['interpretation']['message']}")
    
    bag_corr = results['bag_size_correlation']
    print(f"\n📏 BAG SIZE CORRELATION:")
    print(f"   Severity: {bag_corr['interpretation']['severity'].upper()}")
    print(f"   Correlation coefficient: {bag_corr['correlation']:.3f}")
    print(f"   Mean bag size: {bag_corr['bag_size_stats']['mean']:.1f} ± {bag_corr['bag_size_stats']['std']:.1f}")
    print(f"   Assessment: {bag_corr['interpretation']['message']}")
    
    memorization = results['instance_memorization']
    print(f"\n🧠 INSTANCE MEMORIZATION:")
    print(f"   Severity: {memorization['interpretation']['severity'].upper()}")
    print(f"   High similarity pairs: {memorization['interpretation']['high_similarity_percentage']:.1f}%")
    print(f"   Mean feature similarity: {memorization['feature_similarity_stats']['mean_similarity']:.3f}")
    print(f"   Assessment: {memorization['interpretation']['message']}")
    
    print(f"\n" + "=" * 80)
