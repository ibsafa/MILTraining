
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FocalLoss(nn.Module):
    """
    Focal Loss implementation for multi-class classification.
    
    Focal Loss is designed to address class imbalance by down-weighting
    easy examples and focusing on hard examples.
    
    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    
    where:
    - p_t is the model's estimated probability for the true class
    - α_t is the weighting factor for class t
    - γ (gamma) is the focusing parameter that adjusts how much to down-weight easy examples
    """
    
    def __init__(self, alpha=None, gamma=2.0, reduction='mean', class_weights=None):
        """
        Initialize Focal Loss.
        
        Args:
            alpha (float, list, or torch.Tensor): Weighting factor for rare class.
                - If float: alpha for positive class, (1-alpha) for negative class (binary only)
                - If list/tensor: per-class weights [weight_class_0, weight_class_1, ...]
                - If None: no alpha weighting
            gamma (float): Focusing parameter. Higher gamma puts more focus on hard examples.
                - γ = 0: Focal Loss = CrossEntropy Loss
                - γ = 1: Moderate focusing on hard examples
                - γ = 2: Standard focal loss (recommended)
                - γ = 5: Strong focusing on hard examples
            reduction (str): Reduction method ('mean', 'sum', 'none')
            class_weights (torch.Tensor): Alternative way to specify class weights
        """
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        
        if alpha is not None:
            if isinstance(alpha, (list, np.ndarray)):
                self.alpha = torch.tensor(alpha, dtype=torch.float32)
            elif isinstance(alpha, torch.Tensor):
                self.alpha = alpha.float()
            else:
                self.alpha = torch.tensor([1-alpha, alpha], dtype=torch.float32)
        elif class_weights is not None:
            self.alpha = class_weights.float()
        else:
            self.alpha = None
    
    def forward(self, inputs, targets):
        """
        Forward pass of focal loss.
        
        Args:
            inputs (torch.Tensor): Raw logits from model [batch_size, num_classes]
            targets (torch.Tensor): Ground truth class indices [batch_size]
        
        Returns:
            torch.Tensor: Computed focal loss
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        
        p = torch.exp(-ce_loss)
        
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * (1 - p) ** self.gamma * ce_loss
        else:
            focal_loss = (1 - p) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class AdaptiveFocalLoss(nn.Module):
    """
    Adaptive Focal Loss that automatically adjusts gamma based on class difficulty.
    
    This variant dynamically adjusts the focusing parameter based on the
    prediction confidence, making it more robust across different datasets.
    """
    
    def __init__(self, alpha=None, gamma_pos=2.0, gamma_neg=4.0, 
                 reduction='mean', class_weights=None):
        """
        Initialize Adaptive Focal Loss.
        
        Args:
            alpha: Same as FocalLoss
            gamma_pos (float): Focusing parameter for positive (minority) classes
            gamma_neg (float): Focusing parameter for negative (majority) classes
            reduction (str): Reduction method
            class_weights: Same as FocalLoss
        """
        super(AdaptiveFocalLoss, self).__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.reduction = reduction
        
        if alpha is not None:
            if isinstance(alpha, (list, np.ndarray)):
                self.alpha = torch.tensor(alpha, dtype=torch.float32)
            elif isinstance(alpha, torch.Tensor):
                self.alpha = alpha.float()
            else:
                self.alpha = torch.tensor([1-alpha, alpha], dtype=torch.float32)
        elif class_weights is not None:
            self.alpha = class_weights.float()
        else:
            self.alpha = None
    
    def forward(self, inputs, targets):
        """Forward pass with adaptive gamma."""
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p = torch.exp(-ce_loss)
        
        gamma = torch.where(p > 0.5, self.gamma_neg, self.gamma_pos)
        
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * (1 - p) ** gamma * ce_loss
        else:
            focal_loss = (1 - p) ** gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def create_focal_loss(num_classes, alpha=None, gamma=2.0, class_counts=None, 
                     weight_method='balanced', adaptive=False, device=None):
    """
    Factory function to create a properly configured Focal Loss.
    
    Args:
        num_classes (int): Number of classes
        alpha (float or list): Alpha parameter for class weighting
        gamma (float): Focusing parameter
        class_counts (dict or list): Class counts for automatic alpha calculation
        weight_method (str): Method for calculating alpha from class_counts
        adaptive (bool): Whether to use adaptive focal loss
        device (torch.device): Device to place the loss on
    
    Returns:
        FocalLoss or AdaptiveFocalLoss: Configured focal loss instance
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if alpha is None and class_counts is not None:
        if isinstance(class_counts, dict):
            counts = np.array([class_counts[i] for i in range(num_classes)])
        else:
            counts = np.array(class_counts)
        
        if weight_method == 'inverse_frequency':
            alpha = 1.0 / counts
        elif weight_method == 'balanced':
            total_samples = counts.sum()
            alpha = total_samples / (num_classes * counts)
        elif weight_method == 'effective_samples':
            beta = 0.999
            effective_num = 1.0 - np.power(beta, counts)
            alpha = (1.0 - beta) / effective_num
        else:
            raise ValueError(f"Unknown weight_method: {weight_method}")
        
        alpha = alpha / alpha.sum() * num_classes
        alpha = torch.tensor(alpha, dtype=torch.float32).to(device)
    elif alpha is not None:
        if isinstance(alpha, str) and alpha in ['balanced', 'inverse_frequency', 'effective_samples']:
            if class_counts is not None:
                if isinstance(class_counts, dict):
                    counts = np.array([class_counts[i] for i in range(num_classes)])
                else:
                    counts = np.array(class_counts)
                
                if alpha == 'inverse_frequency':
                    alpha_vals = 1.0 / counts
                elif alpha == 'balanced':
                    total_samples = counts.sum()
                    alpha_vals = total_samples / (num_classes * counts)
                elif alpha == 'effective_samples':
                    beta = 0.999
                    effective_num = 1.0 - np.power(beta, counts)
                    alpha_vals = (1.0 - beta) / effective_num
                
                alpha_vals = alpha_vals / alpha_vals.sum() * num_classes
                alpha = torch.tensor(alpha_vals, dtype=torch.float32).to(device)
            else:
                alpha = None
        elif not isinstance(alpha, torch.Tensor):
            alpha = torch.tensor(alpha, dtype=torch.float32).to(device)
        else:
            alpha = alpha.to(device)
    
    if adaptive:
        focal_loss = AdaptiveFocalLoss(alpha=alpha, gamma_pos=gamma, 
                                     gamma_neg=gamma*2, reduction='mean')
    else:
        focal_loss = FocalLoss(alpha=alpha, gamma=gamma, reduction='mean')
    
    return focal_loss


FOCAL_LOSS_CONFIGS = {
    'mild_imbalance': {
        'gamma': 1.0,
        'alpha': None,
        'description': 'For datasets with mild class imbalance (2:1 to 5:1 ratio)'
    },
    'moderate_imbalance': {
        'gamma': 2.0,
        'alpha': 'balanced',
        'description': 'For datasets with moderate imbalance (5:1 to 20:1 ratio)'
    },
    'severe_imbalance': {
        'gamma': 3.0,
        'alpha': 'effective_samples',
        'description': 'For datasets with severe imbalance (>20:1 ratio)'
    },
    'binary_default': {
        'gamma': 2.0,
        'alpha': 0.25,
        'description': 'Standard focal loss for binary classification'
    },
    'adaptive_default': {
        'gamma': 2.0,
        'alpha': 'balanced',
        'adaptive': True,
        'description': 'Adaptive focal loss that adjusts gamma based on difficulty'
    }
}


def get_recommended_focal_config(imbalance_ratio, num_classes=2):
    """
    Get recommended focal loss configuration based on dataset characteristics.
    
    Args:
        imbalance_ratio (float): Ratio of majority to minority class
        num_classes (int): Number of classes
    
    Returns:
        dict: Recommended configuration
    """
    if imbalance_ratio <= 5:
        return FOCAL_LOSS_CONFIGS['mild_imbalance']
    elif imbalance_ratio <= 20:
        return FOCAL_LOSS_CONFIGS['moderate_imbalance']  
    else:
        return FOCAL_LOSS_CONFIGS['severe_imbalance']
