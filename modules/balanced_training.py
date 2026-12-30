
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import WeightedRandomSampler
from collections import Counter
from .focal_loss import FocalLoss, AdaptiveFocalLoss, create_focal_loss


class FocalLoss(nn.Module):
    """
    Focal Loss implementation for addressing class imbalance.

    Focal Loss: FL(p_t) = -α(1-p_t)^γ log(p_t)

    Args:
        alpha (float or torch.Tensor): Weighting factor for rare class (default=1.0)
        gamma (float): Focusing parameter (default=2.0)
        weight (torch.Tensor): Manual rescaling weight given to each class
        reduction (str): Specifies the reduction to apply to the output
    """
    def __init__(self, alpha=1.0, gamma=2.0, weight=None, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')

        pt = torch.exp(-ce_loss)

        if isinstance(self.alpha, (float, int)):
            alpha_t = self.alpha
        else:
            alpha_t = self.alpha.gather(0, targets)

        focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingLoss(nn.Module):
    """
    Label Smoothing Cross Entropy Loss for better calibration.

    Instead of using hard targets (one-hot), label smoothing distributes
    a small amount of probability mass to non-target classes:
    - True class gets: 1 - smoothing + smoothing/num_classes
    - Other classes get: smoothing/num_classes

    This prevents the model from becoming overconfident and improves
    calibration, which can help with top-k predictions.

    Args:
        smoothing (float): Label smoothing factor (typically 0.1-0.2)
        num_classes (int): Number of classes
        weight (torch.Tensor): Optional per-class weights
        reduction (str): Specifies the reduction to apply to the output
    """
    def __init__(self, smoothing=0.1, num_classes=None, weight=None, reduction='mean'):
        super(LabelSmoothingLoss, self).__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes
        self.weight = weight
        self.reduction = reduction
        self.confidence = 1.0 - smoothing

    def forward(self, inputs, targets):
        """
        Args:
            inputs: [batch_size, num_classes] logits (before softmax)
            targets: [batch_size] class indices
        """
        if self.num_classes is None:
            num_classes = inputs.size(-1)
        else:
            num_classes = self.num_classes

        log_probs = F.log_softmax(inputs, dim=-1)

        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / num_classes)
            true_dist.scatter_(1, targets.unsqueeze(1), self.confidence + self.smoothing / num_classes)

        if self.weight is not None:
            weight_mask = self.weight[targets].unsqueeze(1)
            loss = -torch.sum(true_dist * log_probs * weight_mask, dim=-1)
        else:
            loss = -torch.sum(true_dist * log_probs, dim=-1)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class SoftTopKLoss(nn.Module):
    """
    Soft Top-K Loss for training models to optimize top-k predictions.

    This loss combines standard cross-entropy with a reward for having the
    correct class in the top-k predictions. It's useful when you care about
    whether the model has the correct answer in its top-k predictions, not
    just the top-1.

    Loss = (1 - alpha) * CE_loss + alpha * TopK_penalty

    Where TopK_penalty encourages the sum of probabilities for the correct
    class to be high when considering top-k predictions.

    Args:
        k (int): Number of top predictions to consider (default=2)
        alpha (float): Weight for top-k component (default=0.3)
        weight (torch.Tensor): Optional per-class weights
        reduction (str): Specifies the reduction to apply to the output
    """
    def __init__(self, k=2, alpha=0.3, weight=None, reduction='mean'):
        super(SoftTopKLoss, self).__init__()
        self.k = k
        self.alpha = alpha
        self.weight = weight
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Args:
            inputs: [batch_size, num_classes] logits (before softmax)
            targets: [batch_size] class indices
        """
        batch_size = inputs.size(0)
        num_classes = inputs.size(1)

        probs = F.softmax(inputs, dim=-1)
        log_probs = F.log_softmax(inputs, dim=-1)

        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')

        topk_probs, topk_indices = torch.topk(probs, k=min(self.k, num_classes), dim=1)

        targets_expanded = targets.unsqueeze(1).expand(-1, min(self.k, num_classes))
        in_topk = (topk_indices == targets_expanded).any(dim=1).float()

        correct_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        topk_penalty = -torch.log(correct_probs + 1e-10) * (1.0 + (1.0 - in_topk))

        combined_loss = (1.0 - self.alpha) * ce_loss + self.alpha * topk_penalty

        if self.reduction == 'mean':
            return combined_loss.mean()
        elif self.reduction == 'sum':
            return combined_loss.sum()
        else:
            return combined_loss


def calculate_class_weights(labels, method='inverse_frequency', smooth=0.0):
    """
    Calculate class weights for balanced training.
    
    Args:
        labels (list or array): Class labels for the dataset
        method (str): Method for calculating weights
            - 'inverse_frequency': 1 / class_frequency
            - 'effective_samples': Effective number of samples approach
            - 'balanced': sklearn-style balanced weights
        smooth (float): Smoothing factor to prevent extreme weights
    
    Returns:
        torch.Tensor: Class weights tensor
    """
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    unique_classes = np.unique(labels)
    class_counts = np.array([np.sum(labels == cls) for cls in unique_classes])
    n_samples = len(labels)
    n_classes = len(unique_classes)
    
    if method == 'inverse_frequency':
        weights = 1.0 / (class_counts + smooth)
    elif method == 'balanced':
        weights = n_samples / (n_classes * class_counts)
    elif method == 'effective_samples':
        beta = 0.999
        effective_num = 1.0 - np.power(beta, class_counts)
        weights = (1.0 - beta) / effective_num
    else:
        raise ValueError(f"Unknown weighting method: {method}")
    
    weights = weights / weights.sum() * n_classes
    
    return torch.FloatTensor(weights)


def create_weighted_sampler(labels, replacement=True):
    """
    Create a WeightedRandomSampler for balanced sampling.
    
    Args:
        labels (list or array): Class labels for the dataset
        replacement (bool): Whether to sample with replacement
    
    Returns:
        WeightedRandomSampler: Configured sampler for balanced sampling
    """
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    class_counts = Counter(labels)
    class_weights = {cls: 1.0/count for cls, count in class_counts.items()}
    sample_weights = [class_weights[label] for label in labels]
    
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(labels),
        replacement=replacement
    )


def get_balanced_loss_function(class_counts=None, class_weights=None,
                             weight_method='balanced', pos_weight=None,
                             loss_type='crossentropy', device=None,
                             focal_alpha=1.0, focal_gamma=2.0,
                             adaptive_focal=False,
                             label_smoothing=0.0, num_classes=None,
                             topk_k=2, topk_alpha=0.3):
    """
    Get a loss function configured for class imbalance.

    Supports CrossEntropyLoss, FocalLoss, AdaptiveFocalLoss, LabelSmoothingLoss,
    and SoftTopKLoss since our models output [batch_size, num_classes] even for
    binary classification.


    Args:
        class_counts (dict or list): Dictionary {class: count} or list of counts
        class_weights (torch.Tensor): Pre-computed class weights
        weight_method (str): Method for calculating weights if class_weights not provided
        pos_weight (float): For binary classification (converted to class weights)
        loss_type (str): Type of loss function ('crossentropy', 'focal', 'adaptive_focal', 'label_smoothing', 'soft_topk')
        adaptive_focal (bool): Whether to use adaptive focal loss
        device (torch.device): Device to move weights to
        focal_alpha (float): Alpha parameter for focal loss (default=1.0)
        focal_gamma (float): Gamma parameter for focal loss (default=2.0)
        label_smoothing (float): Label smoothing factor (default=0.0, typical: 0.1-0.2)
        num_classes (int): Number of classes (required for label smoothing)
        topk_k (int): K value for soft top-k loss (default=2)
        topk_alpha (float): Alpha weight for soft top-k loss (default=0.3)

    Returns:
        nn.Module: Configured loss function
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if loss_type == 'adaptive_focal' or adaptive_focal:
        if num_classes is None:
            if class_counts is not None:
                num_classes = len(class_counts) if isinstance(class_counts, dict) else len(class_counts)
            else:
                num_classes = 2
        focal_alpha_weights = focal_alpha if isinstance(focal_alpha, str) else focal_alpha
        return create_focal_loss(
            num_classes=num_classes,
            alpha=focal_alpha_weights,
            gamma=focal_gamma,
            class_counts=class_counts,
            weight_method=focal_alpha if isinstance(focal_alpha, str) and focal_alpha in ['balanced', 'inverse_frequency', 'effective_samples'] else weight_method,
            adaptive=True,
            device=device
        )

    if class_weights is not None:
        weights = class_weights.to(device)
    elif class_counts is not None:
        if isinstance(class_counts, dict):
            labels = []
            for cls, count in class_counts.items():
                labels.extend([cls] * count)
        else:
            labels = []
            for cls_idx, count in enumerate(class_counts):
                labels.extend([cls_idx] * count)
        weights = calculate_class_weights(labels, method=weight_method).to(device)
    elif pos_weight is not None:
        weights = torch.tensor([1.0, pos_weight]).to(device)
    else:
        weights = None

    if loss_type.lower() == 'focal':
        return FocalLoss(alpha=focal_alpha, gamma=focal_gamma, weight=weights)
    elif loss_type.lower() == 'label_smoothing':
        if num_classes is None:
            raise ValueError("num_classes must be provided for label smoothing loss")
        return LabelSmoothingLoss(smoothing=label_smoothing, num_classes=num_classes, weight=weights)
    elif loss_type.lower() == 'soft_topk':
        return SoftTopKLoss(k=topk_k, alpha=topk_alpha, weight=weights)
    else:
        return nn.CrossEntropyLoss(weight=weights)


class BalancedTrainingConfig:
    """Configuration class for balanced training options."""

    def __init__(self,
                 enable_balancing=False,
                 balancing_method='class_weighted_loss',
                 sampling_strategy='natural',
                 weight_method='balanced',
                 pos_weight=None,
                 smooth_weights=0.0,
                 loss_type='crossentropy',
                 focal_alpha=1.0,
                 focal_gamma=2.0,
                 adaptive_focal=False,
                 label_smoothing=0.0,
                 topk_k=2,
                 topk_alpha=0.3):
        """
        Initialize balanced training configuration.

        Args:
            enable_balancing (bool): Whether to enable class balancing
            balancing_method (str): Method for balancing
                - 'class_weighted_loss': Use class weights in loss function
                - 'weighted_sampling': Use weighted random sampling
                - 'both': Use both weighted loss and sampling
            sampling_strategy (str): Sampling strategy
                - 'natural': Natural distribution sampling
                - 'balanced': Balanced sampling (requires weighted_sampling)
            weight_method (str): Method for calculating class weights
            pos_weight (float): Specific positive class weight for binary classification
            smooth_weights (float): Smoothing factor for class weights
            loss_type (str): Type of loss function ('crossentropy', 'focal', 'adaptive_focal', 'label_smoothing', 'soft_topk')
            focal_alpha (float): Alpha parameter for focal loss (default=1.0)
            focal_gamma (float): Gamma parameter for focal loss (default=2.0)
            adaptive_focal (bool): Use adaptive focal loss with dynamic gamma adjustment
            label_smoothing (float): Label smoothing factor (default=0.0, typical: 0.1-0.2)
            topk_k (int): K value for soft top-k loss (default=2)
            topk_alpha (float): Alpha weight for soft top-k loss (default=0.3)
        """
        self.enable_balancing = enable_balancing
        self.balancing_method = balancing_method
        self.sampling_strategy = sampling_strategy
        self.weight_method = weight_method
        self.pos_weight = pos_weight
        self.smooth_weights = smooth_weights
        self.loss_type = loss_type
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.adaptive_focal = adaptive_focal
        self.label_smoothing = label_smoothing
        self.topk_k = topk_k
        self.topk_alpha = topk_alpha

    def get_loss_function(self, class_counts, num_classes, device=None):
        """Get appropriate loss function based on configuration."""

        if self.loss_type == 'adaptive_focal' or self.adaptive_focal:
            return get_balanced_loss_function(
                class_counts=class_counts,
                weight_method=self.weight_method,
                loss_type=self.loss_type,
                focal_gamma=self.focal_gamma,
                focal_alpha=self.focal_alpha,
                adaptive_focal=True,
                device=device
            )

        if not self.enable_balancing or self.balancing_method == 'weighted_sampling':
            if self.loss_type.lower() == 'focal':
                return FocalLoss(alpha=self.focal_alpha, gamma=self.focal_gamma)
            elif self.loss_type.lower() == 'label_smoothing':
                return LabelSmoothingLoss(smoothing=self.label_smoothing, num_classes=num_classes)
            elif self.loss_type.lower() == 'soft_topk':
                return SoftTopKLoss(k=self.topk_k, alpha=self.topk_alpha)
            else:
                return nn.CrossEntropyLoss()

        return get_balanced_loss_function(
            class_counts=class_counts,
            weight_method=self.weight_method,
            loss_type=self.loss_type,
            device=device,
            focal_alpha=self.focal_alpha,
            focal_gamma=self.focal_gamma,
            label_smoothing=self.label_smoothing,
            num_classes=num_classes,
            topk_k=self.topk_k,
            topk_alpha=self.topk_alpha
        )
    
    def get_sampler(self, labels):
        """Get appropriate sampler based on configuration."""
        if (not self.enable_balancing or 
            self.balancing_method == 'class_weighted_loss' or
            self.sampling_strategy == 'natural'):
            return None
        
        return create_weighted_sampler(labels, replacement=True)
    
    def print_config(self):
        """Print the current configuration."""
        print(f"Balanced Training Configuration:")
        print(f"  Loss function: {self.loss_type}")
        
        if self.loss_type in ['focal', 'adaptive_focal']:
            print(f"  Focal gamma: {self.focal_gamma}")
            print(f"  Focal alpha: {self.focal_alpha}")
            if self.adaptive_focal:
                print(f"  Adaptive focal: Enabled")
        
        print(f"  Balancing enabled: {self.enable_balancing}")
        print(f"  Loss type: {self.loss_type}")
        if self.loss_type.lower() == 'focal':
            print(f"  Focal alpha: {self.focal_alpha}")
            print(f"  Focal gamma: {self.focal_gamma}")
        elif self.loss_type.lower() == 'label_smoothing':
            print(f"  Label smoothing: {self.label_smoothing}")
        elif self.loss_type.lower() == 'soft_topk':
            print(f"  Top-K k: {self.topk_k}")
            print(f"  Top-K alpha: {self.topk_alpha}")
        if self.enable_balancing:
            print(f"  Balancing method: {self.balancing_method}")
            print(f"  Sampling strategy: {self.sampling_strategy}")
            print(f"  Weight method: {self.weight_method}")
            if self.pos_weight is not None:
                print(f"  Positive class weight: {self.pos_weight}")
            print(f"  Weight smoothing: {self.smooth_weights}")


def get_metric_recommendations_for_imbalance(imbalance_ratio, num_classes):
    """
    Get metric recommendations based on imbalance ratio and number of classes.
    
    Args:
        imbalance_ratio (float): Ratio of majority to minority class
        num_classes (int): Number of classes
    
    Returns:
        dict: Recommendations for metrics and training strategies
    """
    recommendations = {
        'primary_metric': 'val_f1_macro',
        'secondary_metrics': ['val_auprc_macro', 'val_mcc'],
        'balancing_method': 'class_weighted_loss',
        'weight_method': 'balanced'
    }
    
    if num_classes == 2:
        if imbalance_ratio < 3:
            recommendations.update({
                'primary_metric': 'val_f1_macro',
                'secondary_metrics': ['val_auprc_macro', 'val_roc_auc_macro'],
                'balancing_method': None,
                'message': '🟢 Relatively balanced - standard training should work well'
            })
        elif imbalance_ratio < 10:
            recommendations.update({
                'primary_metric': 'val_auprc_macro',
                'secondary_metrics': ['val_f1_macro', 'val_mcc', 'val_sensitivity'],
                'balancing_method': 'class_weighted_loss',
                'message': '🟡 Moderate imbalance - use AUPRC and class weighting'
            })
        else:
            recommendations.update({
                'primary_metric': 'val_auprc_macro',
                'secondary_metrics': ['val_sensitivity', 'val_specificity', 'val_mcc'],
                'balancing_method': 'class_weighted_loss',
                'weight_method': 'effective_samples',
                'message': '🔴 High imbalance - AUPRC critical, consider effective samples weighting'
            })
    else:
        if imbalance_ratio < 3:
            recommendations.update({
                'primary_metric': 'val_f1_macro',
                'secondary_metrics': ['val_f1_micro', 'val_acc'],
                'balancing_method': None,
                'message': '🟢 Relatively balanced multiclass - macro F1 should work well'
            })
        elif imbalance_ratio < 10:
            recommendations.update({
                'primary_metric': 'val_f1_macro',
                'secondary_metrics': ['val_auprc_macro', 'val_mcc'],
                'balancing_method': 'class_weighted_loss',
                'message': '🟡 Imbalanced multiclass - use macro F1 and class weighting'
            })
        else:
            recommendations.update({
                'primary_metric': 'val_f1_macro',
                'secondary_metrics': ['val_auprc_macro', 'val_mcc'],
                'balancing_method': 'class_weighted_loss',
                'weight_method': 'effective_samples',
                'message': '🔴 Highly imbalanced multiclass - macro F1 + effective samples weighting'
            })
    
    return recommendations


def analyze_class_distribution(labels, class_names=None):
    """
    Analyze and print class distribution statistics.
    
    Args:
        labels (list or array): Class labels
        class_names (list): Optional class names for better reporting
    
    Returns:
        dict: Class distribution statistics with recommendations
    """
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    unique_classes, counts = np.unique(labels, return_counts=True)
    total_samples = len(labels)
    
    print(f"\nClass Distribution Analysis:")
    print(f"Total samples: {total_samples}")
    print(f"Number of classes: {len(unique_classes)}")
    
    distribution = {}
    for i, (cls, count) in enumerate(zip(unique_classes, counts)):
        class_name = class_names[cls] if class_names else f"Class {cls}"
        percentage = (count / total_samples) * 100
        ratio = total_samples / count
        
        distribution[cls] = {
            'count': count,
            'percentage': percentage,
            'inverse_ratio': ratio
        }
        
        print(f"  {class_name}: {count} samples ({percentage:.1f}%) - ratio 1:{ratio:.1f}")
    
    max_count = max(counts)
    min_count = min(counts)
    imbalance_ratio = max_count / min_count
    num_classes = len(unique_classes)
    
    print(f"\nImbalance Metrics:")
    print(f"  Imbalance ratio (max/min): {imbalance_ratio:.2f}")
    print(f"  Number of classes: {num_classes}")
    
    recommendations = get_metric_recommendations_for_imbalance(imbalance_ratio, num_classes)
    
    print(f"\n📊 RECOMMENDATIONS:")
    print(f"  {recommendations['message']}")
    print(f"  Recommended primary metric: {recommendations['primary_metric']}")
    print(f"  Secondary metrics: {', '.join(recommendations['secondary_metrics'])}")
    
    if recommendations['balancing_method']:
        print(f"  Recommended balancing: {recommendations['balancing_method']}")
        if 'weight_method' in recommendations:
            print(f"  Weight method: {recommendations['weight_method']}")
    else:
        print(f"  Balancing: Not needed")
    
    distribution.update({
        'imbalance_ratio': imbalance_ratio,
        'num_classes': num_classes,
        'recommendations': recommendations
    })
    
    return distribution
