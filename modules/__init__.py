

from .mil_diagnostics import MILDiagnostics, print_diagnostic_summary
from .visualization import create_all_diagnostic_visualizations
from .feature_dataset_phase_2 import FeatureDataset, create_patient_level_dataloaders, collate_fn, collate_fn_with_mask
from .gated_attn_pool import GatedMILClassifier
from .metrics import calculate_binary_metrics, calculate_comprehensive_metrics
from .visualization import (
    plot_confusion_matrix, plot_per_class_metrics,
    plot_training_metrics, plot_roc_curve, plot_precision_recall_curve
)
from .training import train_model, evaluate_model
from .utils import set_seed, detect_feature_dim
from .balanced_training import (
    BalancedTrainingConfig, calculate_class_weights, create_weighted_sampler,
    get_balanced_loss_function, analyze_class_distribution,
    get_metric_recommendations_for_imbalance, FocalLoss, LabelSmoothingLoss, SoftTopKLoss
)
from .case_aggregation import (
    CaseLevelPredictor, AttentionWeightedAggregator, MaxConfidenceAggregator,
    SimpleAverageAggregator, create_case_data_from_slides
)
from .case_aware_dataset import (
    CaseAwareFeatureDataset, create_case_level_data_for_evaluation,
    load_case_mapping_from_csv
)
from .synthetic_bag_generator import (
    InstancePoolManager, SyntheticBagGenerator,
    calculate_average_bag_size, get_class_counts
)
from .synthetic_bag_dataset import (
    SyntheticBagDataset, EpochBasedSyntheticDataset,
    VirtualBagDataset, create_synthetic_dataloader
)
from .embedding_augmenter import (
    EmbAugmenterGAN, IndependentMLP, ExpressiveMLP,
    Discriminator, cosine_similarity_loss, create_emb_augmenter
)
from .mil_augmentation import (
    PatchSubsampling, FeatureNoise, BagMixing, EmbAugmenterAugmentation,
    Compose, RandomChoice, AugmentationScheduler, get_default_augmentations
)
from .focal_loss import FocalLoss, AdaptiveFocalLoss, create_focal_loss

__all__ = [
    'FeatureDataset', 'create_patient_level_dataloaders', 'collate_fn', 'collate_fn_with_mask',
    'GatedMILClassifier',
    'calculate_binary_metrics', 'calculate_comprehensive_metrics',
    'plot_confusion_matrix', 'plot_per_class_metrics',
    'plot_training_metrics', 'plot_roc_curve', 'plot_precision_recall_curve',
    'train_model', 'evaluate_model',
    'set_seed', 'detect_feature_dim',
    'BalancedTrainingConfig', 'calculate_class_weights', 'create_weighted_sampler',
    'get_balanced_loss_function', 'analyze_class_distribution',
    'get_metric_recommendations_for_imbalance', 'FocalLoss', 'LabelSmoothingLoss', 'SoftTopKLoss',
    'AdaptiveFocalLoss', 'create_focal_loss',
    'CaseLevelPredictor', 'AttentionWeightedAggregator', 'MaxConfidenceAggregator',
    'SimpleAverageAggregator', 'create_case_data_from_slides',
    'CaseAwareFeatureDataset', 'create_case_level_data_for_evaluation',
    'load_case_mapping_from_csv',
    'InstancePoolManager', 'SyntheticBagGenerator',
    'calculate_average_bag_size', 'get_class_counts',
    'SyntheticBagDataset', 'EpochBasedSyntheticDataset',
    'VirtualBagDataset', 'create_synthetic_dataloader',
    'EmbAugmenterGAN', 'IndependentMLP', 'ExpressiveMLP',
    'Discriminator', 'cosine_similarity_loss', 'create_emb_augmenter',
    'PatchSubsampling', 'FeatureNoise', 'BagMixing', 'EmbAugmenterAugmentation',
    'Compose', 'RandomChoice', 'AugmentationScheduler', 'get_default_augmentations'
]
