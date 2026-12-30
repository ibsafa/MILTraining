
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import os
from collections import defaultdict


class CaseAggregator:
    """Base class for case-level aggregation methods."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.name = "base"

    def aggregate(self, slide_predictions: torch.Tensor,
                 slide_attentions: Optional[List[torch.Tensor]] = None,
                 slide_metadata: Optional[Dict] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Aggregate slide-level predictions to case-level.

        Args:
            slide_predictions: [num_slides, num_classes] - softmax probabilities
            slide_attentions: List of attention tensors (variable sizes, optional)
            slide_metadata: Additional information about slides (optional)

        Returns:
            case_prediction: [num_classes] - case-level probabilities
            info: Dictionary with aggregation information
        """
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.aggregate(*args, **kwargs)


class AttentionWeightedAggregator(CaseAggregator):
    """
    Aggregates slides based on attention confidence.

    Slides with more focused attention patterns (lower entropy) are given
    higher weight in the final case-level decision.
    """

    def __init__(self, num_classes: int, temperature: float = 1.0,
                 confidence_threshold: float = 0.1):
        super().__init__(num_classes)
        self.name = "attention_weighted"
        self.temperature = temperature
        self.confidence_threshold = confidence_threshold

    def aggregate(self, slide_predictions: torch.Tensor,
                 slide_attentions: List[torch.Tensor],
                 slide_metadata: Optional[Dict] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Aggregate using attention entropy as confidence measure.

        Args:
            slide_predictions: [num_slides, num_classes]
            slide_attentions: List of attention tensors, one per slide (variable sizes)
            slide_metadata: Optional metadata (not used)

        Returns:
            case_prediction: [num_classes]
            info: Dict with weights and entropy information
        """
        if slide_attentions is None:
            raise ValueError("AttentionWeightedAggregator requires slide_attentions")

        num_slides = slide_predictions.size(0)

        attention_entropies = []
        for i in range(num_slides):
            attention = slide_attentions[i]
            valid_attention = attention[attention > 1e-8]
            if len(valid_attention) > 0:
                entropy = -torch.sum(valid_attention * torch.log(valid_attention + 1e-8))
            else:
                entropy = torch.tensor(float('inf'))
            attention_entropies.append(entropy)

        attention_entropies = torch.stack(attention_entropies)

        confidence_scores = 1.0 / (attention_entropies + self.confidence_threshold)

        confidence_weights = F.softmax(confidence_scores / self.temperature, dim=0)

        case_prediction = torch.sum(slide_predictions * confidence_weights.unsqueeze(1), dim=0)

        info = {
            'method': self.name,
            'slide_weights': confidence_weights.cpu().numpy(),
            'attention_entropies': attention_entropies.cpu().numpy(),
            'confidence_scores': confidence_scores.cpu().numpy(),
            'num_slides': num_slides,
            'most_confident_slide': torch.argmin(attention_entropies).item(),
            'weight_distribution': {
                'max_weight': torch.max(confidence_weights).item(),
                'min_weight': torch.min(confidence_weights).item(),
                'weight_entropy': -torch.sum(confidence_weights * torch.log(confidence_weights + 1e-8)).item()
            }
        }

        return case_prediction, info


class MaxConfidenceAggregator(CaseAggregator):
    """
    Takes the prediction from the slide with highest confidence.

    Confidence is measured as the maximum probability in the prediction vector.
    This is the "winner-takes-all" approach where the most confident slide
    determines the case-level decision.
    """

    def __init__(self, num_classes: int):
        super().__init__(num_classes)
        self.name = "max_confidence"

    def aggregate(self, slide_predictions: torch.Tensor,
                 slide_attentions: Optional[List[torch.Tensor]] = None,
                 slide_metadata: Optional[Dict] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Take prediction from slide with highest max probability.

        Args:
            slide_predictions: [num_slides, num_classes]
            slide_attentions: Not used but accepted for API consistency
            slide_metadata: Optional metadata (not used)

        Returns:
            case_prediction: [num_classes] - prediction from most confident slide
            info: Dict with confidence information
        """
        slide_confidences = torch.max(slide_predictions, dim=1)[0]

        most_confident_idx = torch.argmax(slide_confidences)

        case_prediction = slide_predictions[most_confident_idx]

        info = {
            'method': self.name,
            'slide_confidences': slide_confidences.cpu().numpy(),
            'most_confident_slide': most_confident_idx.item(),
            'most_confident_value': slide_confidences[most_confident_idx].item(),
            'num_slides': slide_predictions.size(0),
            'confidence_distribution': {
                'max_confidence': torch.max(slide_confidences).item(),
                'min_confidence': torch.min(slide_confidences).item(),
                'mean_confidence': torch.mean(slide_confidences).item(),
                'std_confidence': torch.std(slide_confidences).item()
            }
        }

        return case_prediction, info



class SimpleAverageAggregator(CaseAggregator):
    """
    Simple averaging of slide predictions (baseline method).
    """

    def __init__(self, num_classes: int):
        super().__init__(num_classes)
        self.name = "simple_average"

    def aggregate(self, slide_predictions: torch.Tensor,
                 slide_attentions: Optional[List[torch.Tensor]] = None,
                 slide_metadata: Optional[Dict] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Simple average of all slide predictions.

        Args:
            slide_predictions: [num_slides, num_classes]
            slide_attentions: Not used but accepted for API consistency
            slide_metadata: Optional metadata (not used)

        Returns:
            case_prediction: [num_classes] - average of slide predictions
            info: Dict with basic information
        """
        case_prediction = torch.mean(slide_predictions, dim=0)

        info = {
            'method': self.name,
            'num_slides': slide_predictions.size(0),
            'slide_weights': torch.ones(slide_predictions.size(0)).cpu().numpy() / slide_predictions.size(0)
        }

        return case_prediction, info


class MajorityVoteAggregator(CaseAggregator):
    """
    Majority vote aggregation based on predicted classes.

    Each slide votes for its most likely class, and the case-level prediction
    is determined by the class that gets the most votes. In case of ties,
    the average probabilities are used as a tiebreaker.
    """

    def __init__(self, num_classes: int, tie_breaking_method: str = 'average'):
        super().__init__(num_classes)
        self.name = "majority_vote"
        self.tie_breaking_method = tie_breaking_method

    def aggregate(self, slide_predictions: torch.Tensor,
                 slide_attentions: Optional[List[torch.Tensor]] = None,
                 slide_metadata: Optional[Dict] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Aggregate using majority vote of predicted classes.

        Args:
            slide_predictions: [num_slides, num_classes] - softmax probabilities
            slide_attentions: Not used but accepted for API consistency
            slide_metadata: Optional metadata (not used)

        Returns:
            case_prediction: [num_classes] - majority vote result
            info: Dict with voting information
        """
        slide_classes = torch.argmax(slide_predictions, dim=1)

        vote_counts = torch.bincount(slide_classes, minlength=self.num_classes)

        max_votes = torch.max(vote_counts)
        winning_classes = (vote_counts == max_votes).nonzero(as_tuple=True)[0]

        if len(winning_classes) == 1:
            winning_class = winning_classes[0]
            case_prediction = torch.zeros(self.num_classes)
            case_prediction[winning_class] = 1.0
            tie_broken_by = None
        else:
            if self.tie_breaking_method == 'average':
                case_prediction = torch.mean(slide_predictions, dim=0)
                tie_broken_by = 'average_probabilities'
            elif self.tie_breaking_method == 'highest_confidence':
                tied_confidences = torch.zeros(len(winning_classes))
                for i, class_idx in enumerate(winning_classes):
                    class_voters = (slide_classes == class_idx)
                    if torch.sum(class_voters) > 0:
                        tied_confidences[i] = torch.max(slide_predictions[class_voters, class_idx])

                best_tied_class_idx = torch.argmax(tied_confidences)
                winning_class = winning_classes[best_tied_class_idx]
                case_prediction = torch.zeros(self.num_classes)
                case_prediction[winning_class] = 1.0
                tie_broken_by = 'highest_confidence'
            else:
                raise ValueError(f"Unknown tie-breaking method: {self.tie_breaking_method}")

        info = {
            'method': self.name,
            'num_slides': slide_predictions.size(0),
            'slide_votes': slide_classes.cpu().numpy(),
            'vote_counts': vote_counts.cpu().numpy(),
            'max_votes': max_votes.item(),
            'tied_classes': winning_classes.cpu().numpy() if len(winning_classes) > 1 else None,
            'tie_broken_by': tie_broken_by,
            'tie_breaking_method': self.tie_breaking_method
        }

        return case_prediction, info


class CaseLevelPredictor:
    """
    Main class for performing case-level predictions using different aggregation methods.
    """

    def __init__(self, slide_model, device: Optional[torch.device] = None):
        """
        Initialize case-level predictor.

        Args:
            slide_model: Trained slide-level MIL model
            device: Device for computation
        """
        self.slide_model = slide_model
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.slide_model.to(self.device)

        self.aggregators = {
            'attention_weighted': AttentionWeightedAggregator,
            'max_confidence': MaxConfidenceAggregator,
            'simple_average': SimpleAverageAggregator,
            'majority_vote': MajorityVoteAggregator
        }

    def predict_case(self, case_slide_features: List[torch.Tensor],
                    aggregation_method: str = 'attention_weighted',
                    return_slide_predictions: bool = False,
                    **aggregator_kwargs) -> Dict:
        """
        Make case-level prediction from multiple slides.

        Args:
            case_slide_features: List of [num_patches, feature_dim] tensors, one per slide
            aggregation_method: 'attention_weighted', 'max_confidence', 'simple_average', or 'majority_vote'
            return_slide_predictions: Whether to include individual slide predictions
            **aggregator_kwargs: Additional arguments for the aggregator

        Returns:
            Dict with case prediction, slide predictions, and aggregation info
        """
        if aggregation_method not in self.aggregators:
            raise ValueError(f"Unknown aggregation method: {aggregation_method}. "
                           f"Available: {list(self.aggregators.keys())}")

        self.slide_model.eval()

        slide_predictions = []
        slide_attentions = []
        slide_info = []

        with torch.no_grad():
            for slide_idx, slide_features in enumerate(case_slide_features):
                slide_features = slide_features.to(self.device).unsqueeze(0)

                outputs = self.slide_model(slide_features)
                slide_pred = F.softmax(outputs, dim=1).squeeze(0)

                attention = self.slide_model.compute_attention(slide_features).squeeze(0)

                slide_predictions.append(slide_pred)
                slide_attentions.append(attention)

                slide_info.append({
                    'slide_idx': slide_idx,
                    'prediction': slide_pred.cpu().numpy(),
                    'attention': attention.cpu().numpy(),
                    'max_attention': torch.max(attention).item(),
                    'attention_entropy': -torch.sum(attention * torch.log(attention + 1e-8)).item(),
                    'prediction_confidence': torch.max(slide_pred).item(),
                    'predicted_class': torch.argmax(slide_pred).item()
                })

        slide_predictions = torch.stack(slide_predictions)

        num_classes = slide_predictions.size(1)
        aggregator = self.aggregators[aggregation_method](num_classes, **aggregator_kwargs)

        case_prediction, aggregation_info = aggregator.aggregate(
            slide_predictions, slide_attentions
        )

        results = {
            'case_prediction': case_prediction.cpu().numpy(),
            'case_predicted_class': torch.argmax(case_prediction).item(),
            'case_confidence': torch.max(case_prediction).item(),
            'aggregation_method': aggregation_method,
            'aggregation_info': aggregation_info,
            'num_slides': len(case_slide_features)
        }

        if return_slide_predictions:
            results['slide_predictions'] = slide_predictions.cpu().numpy()
            results['slide_attentions'] = [att.cpu().numpy() for att in slide_attentions]
            results['slide_info'] = slide_info

        return results

    def evaluate_case_dataset(self, case_data: Dict,
                            aggregation_methods: List[str] = None,
                            class_names: List[str] = None,
                            compute_topk_metrics: bool = True,
                            k_values: List[int] = [2, 3]) -> Dict:
        """
        Evaluate case-level predictions on a dataset.

        Args:
            case_data: Dict mapping case_id to {'features': List[torch.Tensor], 'label': int}
            aggregation_methods: List of methods to evaluate (default: all)
            class_names: List of class names for reporting
            compute_topk_metrics: Whether to compute top-k accuracy metrics
            k_values: List of k values to compute (e.g., [2, 3] for top-2 and top-3)

        Returns:
            Dict with evaluation results for each aggregation method
        """
        if aggregation_methods is None:
            aggregation_methods = list(self.aggregators.keys())

        results = {}

        for method in aggregation_methods:
            print(f"\nEvaluating {method} aggregation...")

            case_predictions = []
            case_prediction_vectors = []
            case_labels = []
            case_details = []

            slide_topk_stats = {k: [] for k in k_values} if compute_topk_metrics else {}

            for case_id, case_info in case_data.items():
                case_features = case_info['features']
                case_label = case_info['label']

                pred_results = self.predict_case(
                    case_features,
                    aggregation_method=method,
                    return_slide_predictions=True
                )

                case_predictions.append(pred_results['case_predicted_class'])
                case_prediction_vectors.append(pred_results['case_prediction'])
                case_labels.append(case_label)

                if compute_topk_metrics:
                    slide_preds = pred_results['slide_predictions']
                    for k in k_values:
                        topk_indices = np.argsort(slide_preds, axis=1)[:, -k:]
                        slides_with_label_in_topk = np.any(topk_indices == case_label, axis=1)
                        slide_topk_stats[k].append(np.mean(slides_with_label_in_topk))

                case_details.append({
                    'case_id': case_id,
                    'true_label': case_label,
                    'predicted_label': pred_results['case_predicted_class'],
                    'case_prediction_vector': pred_results['case_prediction'],
                    'case_confidence': pred_results['case_confidence'],
                    'num_slides': pred_results['num_slides'],
                    'aggregation_info': pred_results['aggregation_info'],
                    'slide_predictions': pred_results['slide_predictions']
                })

            case_predictions = np.array(case_predictions)
            case_prediction_vectors = np.array(case_prediction_vectors)
            case_labels = np.array(case_labels)

            accuracy = np.mean(case_predictions == case_labels)

            topk_accuracies = {}
            if compute_topk_metrics:
                for k in k_values:
                    topk_case_preds = np.argsort(case_prediction_vectors, axis=1)[:, -k:]
                    in_topk = np.any(topk_case_preds == case_labels[:, np.newaxis], axis=1)
                    topk_accuracies[k] = np.mean(in_topk)

            unique_labels = np.unique(case_labels)
            per_class_acc = {}
            per_class_topk_acc = {k: {} for k in k_values} if compute_topk_metrics else {}

            for label in unique_labels:
                mask = case_labels == label
                if np.sum(mask) > 0:
                    per_class_acc[label] = np.mean(case_predictions[mask] == case_labels[mask])

                    if compute_topk_metrics:
                        for k in k_values:
                            topk_case_preds = np.argsort(case_prediction_vectors[mask], axis=1)[:, -k:]
                            in_topk = np.any(topk_case_preds == case_labels[mask][:, np.newaxis], axis=1)
                            per_class_topk_acc[k][label] = np.mean(in_topk)

            results[method] = {
                'accuracy': accuracy,
                'per_class_accuracy': per_class_acc,
                'case_predictions': case_predictions,
                'case_labels': case_labels,
                'case_details': case_details,
                'num_cases': len(case_data)
            }

            if compute_topk_metrics:
                results[method]['topk_accuracy'] = topk_accuracies
                results[method]['per_class_topk_accuracy'] = per_class_topk_acc
                results[method]['slide_level_topk_stats'] = {
                    k: {
                        'mean': np.mean(slide_topk_stats[k]),
                        'std': np.std(slide_topk_stats[k]),
                        'min': np.min(slide_topk_stats[k]),
                        'max': np.max(slide_topk_stats[k])
                    } for k in k_values
                }

            print(f"  {method} top-1 accuracy: {accuracy:.4f}")

            if compute_topk_metrics:
                for k in k_values:
                    print(f"  {method} top-{k} accuracy: {topk_accuracies[k]:.4f}")

                print(f"\n  Slide-level top-k statistics (% of slides with correct label in top-k):")
                for k in k_values:
                    stats = results[method]['slide_level_topk_stats'][k]
                    print(f"    Top-{k}: {stats['mean']:.1%} ± {stats['std']:.1%} (range: {stats['min']:.1%}-{stats['max']:.1%})")

            if class_names:
                print(f"\n  Per-class performance:")
                for label in unique_labels:
                    label_name = class_names[label]
                    top1 = per_class_acc[label]
                    print(f"    {label_name}: top-1={top1:.4f}", end="")

                    if compute_topk_metrics:
                        for k in k_values:
                            topk = per_class_topk_acc[k][label]
                            print(f", top-{k}={topk:.4f}", end="")
                    print()

        return results


def create_case_data_from_slides(slide_features_dict: Dict[str, torch.Tensor],
                               slide_labels_dict: Dict[str, int],
                               case_mapping: Dict[str, List[str]]) -> Dict:
    """
    Helper function to create case-level data structure from slide-level data.

    Args:
        slide_features_dict: Dict mapping slide_id to features tensor
        slide_labels_dict: Dict mapping slide_id to label
        case_mapping: Dict mapping case_id to list of slide_ids

    Returns:
        Dict mapping case_id to {'features': List[torch.Tensor], 'label': int}
    """
    case_data = {}

    for case_id, slide_ids in case_mapping.items():
        case_features = []
        case_labels = []

        for slide_id in slide_ids:
            if slide_id in slide_features_dict:
                case_features.append(slide_features_dict[slide_id])
                case_labels.append(slide_labels_dict[slide_id])

        if case_features:
            unique_labels = set(case_labels)
            if len(unique_labels) == 1:
                case_data[case_id] = {
                    'features': case_features,
                    'label': case_labels[0]
                }
            else:
                print(f"Warning: Case {case_id} has mixed labels {unique_labels}. Using majority vote.")
                from collections import Counter
                label_counts = Counter(case_labels)
                majority_label = label_counts.most_common(1)[0][0]
                case_data[case_id] = {
                    'features': case_features,
                    'label': majority_label
                }

    return case_data
