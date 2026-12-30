"""Trains and evaluates the gated-attention MIL classifier on patch features, with patient-level splits and case-level aggregation."""
import torch
import pandas as pd
import numpy as np
import os
import sys
import json
import argparse
import time
import functools
from collections import defaultdict
from torch.utils.data import DataLoader

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from modules import (
    GatedMILClassifier, FeatureDataset, create_patient_level_dataloaders, collate_fn, collate_fn_with_mask,
    evaluate_model,
    plot_confusion_matrix, plot_per_class_metrics, plot_training_metrics,
    plot_roc_curve, plot_precision_recall_curve,
    set_seed, detect_feature_dim,
    InstancePoolManager, SyntheticBagGenerator,
    calculate_average_bag_size, get_class_counts,
    SyntheticBagDataset,
    BalancedTrainingConfig, FocalLoss, LabelSmoothingLoss, SoftTopKLoss
)

from modules.case_aggregation import CaseLevelPredictor
from modules.case_aware_dataset import create_case_level_data_for_evaluation

import warnings
warnings.filterwarnings('ignore')


def timer(func):
    """Decorator to time function execution."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"⏱️  {func.__name__}: {end - start:.2f}s")
        return result
    return wrapper


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train MIL model with synthetic bag generation for rare classes'
    )

    parser.add_argument('--h5_directory', type=str, required=True,
                       help='Directory containing H5 feature files')
    parser.add_argument('--master_df_path', type=str, required=True,
                       help='Path to master CSV file')
    parser.add_argument('--output_dir', type=str,
                       default='synthetic_bag_training_results',
                       help='Output directory for results')
    parser.add_argument('--load_checkpoint', type=str, default=None,
                       help='Path to checkpoint file to resume training from (e.g., best_model.pt from Phase 1)')
    parser.add_argument('--start_epoch', type=int, default=1,
                       help='Starting epoch number (use with --load_checkpoint to continue from specific epoch)')

    parser.add_argument('--num_epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                       help='Weight decay')
    parser.add_argument('--val_split', type=float, default=0.2,
                       help='Validation split fraction')
    parser.add_argument('--test_split', type=float, default=0.0,
                       help='Test split fraction (0.0 = no test set)')
    parser.add_argument('--random_state', type=int, default=43,
                       help='Random seed')

    parser.add_argument('--use_lr_scheduler', action='store_true',
                       help='Use LR scheduler (type set by --scheduler_type, after warmup if single-phase, or both phases if two-phase)')
    parser.add_argument('--use_two_phase_scheduler', action='store_true',
                       help='Use two separate schedulers: one for warmup, one for post-warmup (resets LR at warmup transition)')
    parser.add_argument('--scheduler_min_lr', type=float, default=1e-6,
                       help='Minimum learning rate for post-warmup scheduler')
    parser.add_argument('--warmup_scheduler_min_lr', type=float, default=1e-4,
                       help='Minimum learning rate for warmup scheduler (only used with --use_two_phase_scheduler)')
    parser.add_argument('--scheduler_type', type=str, default='cosine',
                       choices=['cosine', 'linear', 'step', 'exponential', 'cyclic', 'cosine_restarts', 'onecycle'],
                       help='Type of LR scheduler: cosine, linear, step, exponential, cyclic, cosine_restarts, or onecycle')
    parser.add_argument('--linear_scheduler_direction', type=str, default='decay', choices=['decay', 'warmup'],
                       help='For linear scheduler: decay (decrease LR) or warmup (increase LR)')
    parser.add_argument('--step_milestones', type=str, default='25,38',
                       help='Epochs for step scheduler to drop LR (comma-separated, relative to Phase 2 start)')
    parser.add_argument('--step_gamma', type=float, default=0.5,
                       help='Multiplicative factor for step scheduler')
    parser.add_argument('--exponential_gamma', type=float, default=0.95,
                       help='Multiplicative factor for exponential scheduler')
    parser.add_argument('--cyclic_base_lr', type=float, default=None,
                       help='Base LR for cyclic scheduler (default: scheduler_min_lr)')
    parser.add_argument('--cyclic_max_lr', type=float, default=None,
                       help='Max LR for cyclic scheduler (default: phase2_start_lr)')
    parser.add_argument('--cyclic_step_size', type=int, default=5,
                       help='Half-period for cyclic scheduler (epochs)')
    parser.add_argument('--cosine_restarts_t0', type=int, default=5,
                       help='Period for cosine annealing with warm restarts')
    parser.add_argument('--cosine_restarts_tmult', type=int, default=1,
                       help='Factor to grow period after each restart')
    parser.add_argument('--phase2_start_lr', type=float, default=None,
                       help='Learning rate to reset to at Phase 2 start (default: use --learning_rate)')

    parser.add_argument('--phase1_loss_type', type=str, default='cross_entropy',
                       choices=['cross_entropy', 'focal', 'label_smoothing', 'soft_topk'],
                       help='Loss function for Phase 1 (warmup)')
    parser.add_argument('--phase2_loss_type', type=str, default='cross_entropy',
                       choices=['cross_entropy', 'focal', 'label_smoothing', 'soft_topk'],
                       help='Loss function for Phase 2 (with synthetic bags)')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                       help='Gamma parameter for Focal Loss (focusing parameter)')
    parser.add_argument('--focal_alpha', type=float, default=1.0,
                       help='Alpha parameter for Focal Loss (class weighting)')
    parser.add_argument('--label_smoothing', type=float, default=0.1,
                       help='Label smoothing factor for label smoothing loss (typical: 0.1-0.2)')
    parser.add_argument('--topk_k', type=int, default=2,
                       help='K value for soft top-k loss (number of top predictions to consider)')
    parser.add_argument('--topk_alpha', type=float, default=0.3,
                       help='Alpha weight for soft top-k loss (balance between CE and top-k reward)')

    parser.add_argument('--enable_plateau_class_weighting', action='store_true',
                       help='Enable class weighting when validation performance plateaus')
    parser.add_argument('--plateau_patience', type=int, default=5,
                       help='Number of epochs with no improvement to trigger class weighting')
    parser.add_argument('--plateau_threshold', type=float, default=0.001,
                       help='Minimum improvement to count as progress (e.g., 0.001 = 0.1%)')
    parser.add_argument('--plateau_metric', type=str, default='val_loss',
                       choices=['val_loss', 'val_acc', 'val_f1_macro'],
                       help='Metric to monitor for plateau detection')
    parser.add_argument('--plateau_weight_method', type=str, default='balanced',
                       choices=['balanced', 'inverse_frequency', 'effective_samples'],
                       help='Method for calculating class weights when plateau detected')

    parser.add_argument('--enable_adaptive_class_weighting', action='store_true',
                       help='Enable dynamic per-class loss weighting based on validation F1')
    parser.add_argument('--adaptive_start_epoch', type=int, default=10,
                       help='Epoch to start adaptive weighting (allow initial learning first)')
    parser.add_argument('--adaptive_target_f1', type=float, default=0.70,
                       help='Target F1 per class; classes below this get boosted')
    parser.add_argument('--adaptive_max_boost', type=float, default=5.0,
                       help='Maximum weight multiplier for underperforming classes')
    parser.add_argument('--adaptive_window', type=int, default=5,
                       help='Rolling window size for smoothing per-class F1')

    parser.add_argument('--enable_full_slide_validation', action='store_true',
                       help='Use full slides (no sampling) for validation during training epochs')
    parser.add_argument('--enable_full_slide_final_eval', action='store_true',
                       help='Use full slides (no sampling) for final evaluation')
    parser.add_argument('--enable_val_epoch_sampling', action='store_true',
                       help='Update validation dataset epoch counter to get different patch samples each epoch')

    parser.add_argument('--enable_synthetic_bags', action='store_true',
                       help='Enable synthetic bag generation')
    parser.add_argument('--alpha', type=float, default=0.025,
                       help='Proportion of key instances (default: 0.025 from paper)')
    parser.add_argument('--gamma', type=float, default=0.2,
                       help='Proportion of regular instances to save (default: 0.2)')
    parser.add_argument('--warmup_epochs', type=int, default=26,
                       help='Warmup epochs before generating synthetic bags (default: 26 from paper)')
    parser.add_argument('--rare_class_threshold', type=int, default=None,
                       help='Classes with fewer samples are considered rare (None=auto-detect)')
    parser.add_argument('--synthetic_bags_per_case', type=int, default=100,
                       help='Number of synthetic bags to generate per case (fixed number)')
    parser.add_argument('--min_confidence', type=float, default=0.7,
                       help='Minimum prediction confidence to add instances to pools')
    parser.add_argument('--augment_all_classes', action='store_true',
                       help='Augment all classes instead of only rare classes')
    parser.add_argument('--synthetic_bag_refresh_interval', type=int, default=5,
                       help='Regenerate synthetic bags every N epochs (default: 5)')

    parser.add_argument('--enable_emb_augmenter', action='store_true',
                       help='Enable EmbAugmenter GAN-based augmentation')
    parser.add_argument('--emb_augmenter_path', type=str, default=None,
                       help='Path to trained EmbAugmenter checkpoint')
    parser.add_argument('--emb_augmenter_p', type=float, default=0.5,
                       help='Probability of applying EmbAugmenter (0-1)')
    parser.add_argument('--emb_augmenter_warmup_epochs', type=int, default=0,
                       help='Number of warmup epochs before enabling EmbAugmenter (0=no warmup)')

    parser.add_argument('--latent_dim', type=int, default=128,
                       help='Latent dimension for attention mechanism')
    parser.add_argument('--dropout', type=float, default=0.0,
                       help='Dropout rate')
    parser.add_argument('--attention_dropout', type=float, default=0.0,
                       help='Attention dropout rate')
    parser.add_argument('--use_batch_norm', action='store_true',
                       help='Use batch normalization in the model')

    parser.add_argument('--gpu_device', type=int, default=0,
                       help='GPU device number (use -1 for CPU)')

    parser.add_argument('--min_patches', type=int, default=50,
                       help='Minimum number of patches required per slide')
    parser.add_argument('--max_patches', type=int, default=1000,
                       help='Maximum number of patches to sample from each slide')
    parser.add_argument('--disable_bag_stratification', action='store_true',
                       help='Disable bag size stratified sampling')
    parser.add_argument('--stratification_bins', type=int, default=4,
                       help='Number of bins for bag size stratification')

    parser.add_argument('--pathologist_review_file', type=str, default=None,
                       help='Path to pathologist review file (JSON or txt). Slides in this file will be '
                            'held out from training/validation and used as a separate test set for '
                            'comparing model predictions against pathologist diagnoses.')

    parser.add_argument('--holdout_slides_file', type=str, default=None,
                       help='Path to a plain text file listing slide names (one per line) to be held out '
                            'from training/validation BEFORE the train/val split. After training, the '
                            'model is evaluated on these slides as a fixed test set (slide-level metrics '
                            'and case-level aggregation). Useful for keeping the evaluation yardstick '
                            'constant across data-scaling or hyperparameter sweeps. Cannot be combined '
                            'with --pathologist_review_file.')

    parser.add_argument('--use_attention_mask', action='store_true',
                       help='Mask zero-padded instances before the attention softmax (training batches). '
                            'Validation/test/holdout run at batch size 1, where the mask is all-true.')
    parser.add_argument('--fixed_subsample', action='store_true',
                       help='Slides above max_patches use ONE fixed random patch subset for all epochs '
                            '(seeded by slide name) instead of a fresh subset each epoch.')
    parser.add_argument('--class_weight_method', type=str, default='none',
                       choices=['none', 'inverse_frequency', 'effective_samples', 'balanced'],
                       help='Static per-class loss weights from the training-set slide counts, applied from '
                            'epoch 1 (cross-entropy weight, or focal alpha when the phase-1 loss is focal).')
    parser.add_argument('--oversample_sqrt', action='store_true',
                       help='Square-root class-balanced oversampling: each training slide of class c is '
                            'repeated round(sqrt(n_max / n_c)) times before bag-size-stratified batching.')

    return parser.parse_args()


def get_device(gpu_device):
    """Get the appropriate device."""
    if gpu_device == -1:
        return torch.device('cpu')
    elif torch.cuda.is_available():
        return torch.device(f'cuda:{gpu_device}')
    else:
        print(f"CUDA not available, falling back to CPU")
        return torch.device('cpu')


def load_pathologist_review(file_path, master_df):
    """
    Load pathologist review file and extract slide names for holdout set.

    The file should be JSON format (or JSON lines) with entries containing:
    - "slide": slide identifier (will be matched to slide_name in master_df)
    - "true_label": ground truth label
    - "diagnosis_label": pathologist's diagnosis

    Args:
        file_path: Path to pathologist review file
        master_df: Master dataframe with slide_name column (used to match slide IDs)

    Returns:
        tuple: (holdout_slide_names, pathologist_data)
            - holdout_slide_names: set of slide names to hold out
            - pathologist_data: dict mapping slide_name to {true_label, diagnosis_label}
    """
    print(f"\n{'='*60}")
    print("LOADING PATHOLOGIST REVIEW FILE")
    print(f"{'='*60}")
    print(f"File: {file_path}")

    with open(file_path, 'r') as f:
        content = f.read().strip()
        if content.startswith('['):
            reviews = json.loads(content)
        else:
            reviews = [json.loads(line) for line in content.split('\n') if line.strip()]

    print(f"Loaded {len(reviews)} review entries")

    pathologist_data = {}
    slide_ids = set()

    for review in reviews:
        slide_id = str(review['slide'])
        slide_ids.add(slide_id)

        if slide_id not in pathologist_data:
            pathologist_data[slide_id] = {
                'true_label': review['true_label'],
                'diagnosis_label': review['diagnosis_label'],
                'reviews': []
            }
        pathologist_data[slide_id]['reviews'].append(review['diagnosis_label'])

    print(f"Unique slides in review file: {len(slide_ids)}")

    master_slide_names = set(master_df['slide_name'])
    holdout_slide_names = set()
    matched_pathologist_data = {}

    for slide_id in slide_ids:
        matched = False

        if slide_id in master_slide_names:
            holdout_slide_names.add(slide_id)
            matched_pathologist_data[slide_id] = pathologist_data[slide_id]
            matched = True

        elif f"{slide_id}.svs" in master_slide_names:
            slide_name = f"{slide_id}.svs"
            holdout_slide_names.add(slide_name)
            matched_pathologist_data[slide_name] = pathologist_data[slide_id]
            matched = True

        else:
            for master_name in master_slide_names:
                if slide_id in master_name:
                    holdout_slide_names.add(master_name)
                    matched_pathologist_data[master_name] = pathologist_data[slide_id]
                    matched = True
                    break

        if not matched:
            print(f"  Warning: Could not match slide {slide_id} to any slide in master_df")

    print(f"Matched {len(holdout_slide_names)} slides to master_df")

    if matched_pathologist_data:
        true_label_counts = defaultdict(int)
        diagnosis_label_counts = defaultdict(int)
        for data in matched_pathologist_data.values():
            true_label_counts[data['true_label']] += 1
            diagnosis_label_counts[data['diagnosis_label']] += 1

        print(f"\nTrue label distribution in holdout set:")
        for label, count in sorted(true_label_counts.items()):
            print(f"  {label}: {count}")

        print(f"\nPathologist diagnosis distribution:")
        for label, count in sorted(diagnosis_label_counts.items()):
            print(f"  {label}: {count}")

    print(f"{'='*60}\n")

    return holdout_slide_names, matched_pathologist_data


def load_holdout_slides_file(file_path, master_df):
    """
    Load a plain text file of slide names to use as a fixed holdout test set.

    Format: one slide name per line. Lines beginning with '#' and blank lines
    are ignored. Both bare IDs (e.g. "1234567") and full names (e.g.
    "1234567.svs") are accepted; names are matched against master_df['slide_name']
    using the same strategies as load_pathologist_review.

    Args:
        file_path: Path to the holdout slides file
        master_df: Master dataframe with a slide_name column

    Returns:
        set: slide names (as they appear in master_df) to hold out
    """
    print(f"\n{'='*60}")
    print("LOADING FIXED HOLDOUT SLIDES FILE")
    print(f"{'='*60}")
    print(f"File: {file_path}")

    requested_ids = []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            requested_ids.append(line)

    print(f"Loaded {len(requested_ids)} slide entries")

    master_slide_names = set(master_df['slide_name'])
    holdout_slide_names = set()
    unmatched = []

    for slide_id in requested_ids:
        if slide_id in master_slide_names:
            holdout_slide_names.add(slide_id)
        elif f"{slide_id}.svs" in master_slide_names:
            holdout_slide_names.add(f"{slide_id}.svs")
        else:
            matched = False
            for master_name in master_slide_names:
                if slide_id in master_name:
                    holdout_slide_names.add(master_name)
                    matched = True
                    break
            if not matched:
                unmatched.append(slide_id)

    print(f"Matched {len(holdout_slide_names)} slides to master_df")
    if unmatched:
        print(f"  Warning: {len(unmatched)} entries could not be matched (showing up to 5):")
        for s in unmatched[:5]:
            print(f"    {s}")

    if holdout_slide_names:
        holdout_df = master_df[master_df['slide_name'].isin(holdout_slide_names)]
        print(f"\nHoldout class distribution (slides):")
        for diagnosis, count in holdout_df['diagnosis'].value_counts().items():
            print(f"  {diagnosis}: {count}")
        if 'case_id' in holdout_df.columns:
            print(f"Holdout cases: {holdout_df['case_id'].nunique()}")
    print(f"{'='*60}\n")

    return holdout_slide_names


@timer
def create_loss_function(loss_type, num_classes=None, focal_gamma=2.0, focal_alpha=1.0,
                        label_smoothing=0.1, topk_k=2, topk_alpha=0.3, device=None):
    """
    Create loss function based on type.

    Args:
        loss_type: 'cross_entropy', 'focal', 'label_smoothing', or 'soft_topk'
        num_classes: Number of classes (required for label_smoothing)
        focal_gamma: Gamma parameter for Focal Loss
        focal_alpha: Alpha parameter for Focal Loss
        label_smoothing: Label smoothing factor (for label_smoothing loss)
        topk_k: K value for soft top-k loss
        topk_alpha: Alpha weight for soft top-k loss
        device: Device to move loss to

    Returns:
        Loss function (nn.Module)
    """
    if loss_type == 'focal':
        if focal_alpha == 1.0:
            alpha = None
        else:
            if num_classes is None:
                raise ValueError("num_classes must be provided for focal loss with focal_alpha != 1")
            alpha = [float(focal_alpha)] * num_classes
        criterion = FocalLoss(gamma=focal_gamma, alpha=alpha)
        print(f"Using Focal Loss (gamma={focal_gamma}, alpha={focal_alpha})")
    elif loss_type == 'label_smoothing':
        if num_classes is None:
            raise ValueError("num_classes required for label_smoothing loss")
        criterion = LabelSmoothingLoss(smoothing=label_smoothing, num_classes=num_classes)
        print(f"Using Label Smoothing Loss (smoothing={label_smoothing})")
    elif loss_type == 'soft_topk':
        criterion = SoftTopKLoss(k=topk_k, alpha=topk_alpha)
        print(f"Using Soft Top-K Loss (k={topk_k}, alpha={topk_alpha})")
    elif loss_type == 'cross_entropy':
        criterion = torch.nn.CrossEntropyLoss()
        print("Using Cross Entropy Loss")
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    if device is not None:
        criterion = criterion.to(device)

    return criterion


def compute_adaptive_class_weights(per_class_f1_history, class_names, target_f1=0.70,
                                    max_boost=5.0, window=5, device=None):
    """
    Compute dynamic per-class loss weights based on rolling validation F1.

    Classes already at or above target_f1 get weight 1.0 (no change).
    Classes below target_f1 get a proportional boost: 1 + max_boost * gap/target_f1.
    Uses a rolling window to smooth out epoch-to-epoch noise.

    Args:
        per_class_f1_history: dict mapping class_name -> list of F1 scores across epochs
        class_names: list of class names (in label order)
        target_f1: target F1 threshold; classes below get boosted
        max_boost: maximum additional weight for worst-performing classes
        window: rolling average window size
        device: torch device

    Returns:
        torch.Tensor of shape (num_classes,) with per-class weights
    """
    weights = []
    for cls in class_names:
        history = per_class_f1_history.get(cls, [0.0])
        recent = history[-window:]
        rolling_f1 = np.mean(recent)
        gap = max(0.0, target_f1 - rolling_f1) / target_f1
        w = 1.0 + max_boost * gap
        weights.append(w)

    weights = torch.tensor(weights, dtype=torch.float32)
    if device is not None:
        weights = weights.to(device)
    return weights


def identify_rare_classes(train_loader, class_names, threshold=None, augment_all=False):
    """
    Identify rare classes from training data.

    Args:
        train_loader: Training DataLoader
        class_names: List of class names
        threshold: Sample count threshold (if None, auto-detect)
        augment_all: If True, return all classes (no thresholding)

    Returns:
        Set of rare class indices
    """
    if augment_all:
        num_classes = len(class_names)
        rare_classes = set(range(num_classes))
        print(f"\n📊 Class distribution analysis:")
        print(f"   Mode: AUGMENT ALL CLASSES")
        print(f"   Will augment all {num_classes} classes: {class_names}")
        return rare_classes

    class_counts = get_class_counts(train_loader)

    if threshold is None:
        median_count = np.median(list(class_counts.values()))
        threshold = int(median_count * 0.5)

    rare_classes = {cls for cls, count in class_counts.items() if count < threshold}

    print(f"\n📊 Class distribution analysis:")
    print(f"   Rare class threshold: {threshold} samples")
    for cls in sorted(class_counts.keys()):
        count = class_counts[cls]
        class_name = class_names[cls]
        marker = " [RARE]" if cls in rare_classes else ""
        print(f"   {class_name}: {count} samples{marker}")

    return rare_classes


def evaluate_case_level_performance(model, val_loader, master_df, class_names, device, output_dir):
    """
    Evaluate case-level aggregation performance on validation data.
    Uses existing CaseLevelPredictor functionality.

    Args:
        model: Trained MIL model
        val_loader: Validation dataloader
        master_df: Master dataframe with case_id column
        class_names: List of class names
        device: Torch device
        output_dir: Directory to save results

    Returns:
        Dictionary with case-level results for all aggregation methods
    """
    print("Collecting slide-level features from validation set...")

    slide_features_dict = {}
    slide_labels_dict = {}

    model.eval()
    val_dataset = val_loader.dataset

    with torch.no_grad():
        for idx in range(len(val_dataset)):
            features, label = val_dataset[idx]

            h5_file = val_dataset.h5_files[idx]
            slide_name = os.path.basename(h5_file).replace('.h5', '.svs')

            slide_features_dict[slide_name] = features
            slide_labels_dict[slide_name] = label

    print(f"Collected features for {len(slide_features_dict)} validation slides")

    if 'case_id' not in master_df.columns:
        print("Warning: No case_id column in master_df. Each slide treated as separate case.")
        case_data = {
            slide_name: {
                'features': [slide_features_dict[slide_name]],
                'label': slide_labels_dict[slide_name]
            }
            for slide_name in slide_features_dict.keys()
        }
    else:
        print("Grouping slides by case_id...")
        slide_to_case = dict(zip(master_df['slide_name'], master_df['case_id']))

        case_data = {}
        for slide_name in slide_features_dict.keys():
            if slide_name not in slide_to_case:
                continue

            case_id = slide_to_case[slide_name]

            if case_id not in case_data:
                case_data[case_id] = {
                    'features': [],
                    'label': slide_labels_dict[slide_name]
                }

            case_data[case_id]['features'].append(slide_features_dict[slide_name])

    print(f"Found {len(case_data)} unique cases in validation set")

    predictor = CaseLevelPredictor(model, device)

    results = predictor.evaluate_case_dataset(
        case_data=case_data,
        aggregation_methods=['attention_weighted', 'max_confidence', 'simple_average', 'majority_vote'],
        class_names=class_names
    )

    results_path = os.path.join(output_dir, 'case_aggregation_results.json')

    serializable_results = {}
    for method, method_results in results.items():
        serializable_results[method] = {
            'accuracy': float(method_results['accuracy']),
            'per_class_accuracy': {str(k): float(v) for k, v in method_results['per_class_accuracy'].items()},
            'num_cases': int(method_results['num_cases'])
        }

    with open(results_path, 'w') as f:
        json.dump(serializable_results, f, indent=2)

    print(f"\nCase aggregation results saved to: {results_path}")

    return serializable_results


def train_with_synthetic_bags(model,
                              train_loader,
                              val_loader,
                              pool_manager,
                              generator,
                              class_names,
                              master_df,
                              args,
                              device,
                              emb_augmenter=None):
    """
    Training loop with synthetic bag generation.

    This implements the paper's approach:
    - Epochs 0-warmup: Train on real bags only, build instance pools
    - Epochs >warmup: Train on real + virtual bags from previous epoch
    """
    print("\n" + "="*80)
    print("TRAINING WITH SYNTHETIC BAG GENERATION")
    print("="*80)

    num_classes = len(class_names)

    feature_dim = model.d_model

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    start_epoch = 0
    loaded_val_acc = 0.0
    if args.load_checkpoint:
        print(f"\n📂 Loading checkpoint from: {args.load_checkpoint}")
        checkpoint = torch.load(args.load_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = args.start_epoch - 1
        loaded_val_acc = checkpoint.get('val_acc', 0.0)
        print(f"   ✓ Resumed from epoch {checkpoint['epoch']+1}, val_acc: {loaded_val_acc:.4f}")
        print(f"   ✓ Starting training from epoch {start_epoch+1}")

    if args.enable_adaptive_class_weighting:
        print(f"\n🎯 Adaptive per-class weighting: ENABLED")
        print(f"   Start epoch: {args.adaptive_start_epoch}")
        print(f"   Target F1: {args.adaptive_target_f1}")
        print(f"   Max boost: {args.adaptive_max_boost}x")
        print(f"   Rolling window: {args.adaptive_window} epochs")

    print(f"\n📊 Phase 1 Loss Function:")
    criterion = create_loss_function(
        args.phase1_loss_type,
        num_classes=len(class_names),
        focal_gamma=args.focal_gamma,
        focal_alpha=args.focal_alpha,
        label_smoothing=args.label_smoothing,
        topk_k=args.topk_k,
        topk_alpha=args.topk_alpha,
        device=device
    )

    if getattr(args, 'class_weight_method', 'none') != 'none':
        from modules.balanced_training import calculate_class_weights
        _ds = train_loader.dataset
        _train_labels = [_ds.label_dict[os.path.basename(f).replace('.h5', '.svs')] for f in _ds.h5_files]
        static_class_weights = calculate_class_weights(_train_labels, method=args.class_weight_method).to(device)
        if len(static_class_weights) != len(class_names):
            raise ValueError(f"class weights cover {len(static_class_weights)} classes, expected {len(class_names)} "
                             "(a class is missing from the training split)")
        print(f"\n⚖️  Static class weights ({args.class_weight_method}) from {len(_train_labels)} training slides:")
        for i, w in enumerate(static_class_weights):
            print(f"     {class_names[i]}: {float(w):.3f}")
        if args.phase1_loss_type == 'focal':
            criterion = FocalLoss(gamma=args.focal_gamma, alpha=static_class_weights).to(device)
            print("   applied as focal-loss alpha")
        elif args.phase1_loss_type == 'cross_entropy':
            criterion = torch.nn.CrossEntropyLoss(weight=static_class_weights).to(device)
            print("   applied as cross-entropy class weights")
        else:
            raise ValueError("--class_weight_method requires phase1_loss_type cross_entropy or focal")

    scheduler = None
    use_two_phase = args.use_two_phase_scheduler and args.use_lr_scheduler

    if args.use_lr_scheduler:
        if use_two_phase:
            if args.scheduler_type == 'cosine':
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=args.warmup_epochs,
                    eta_min=args.warmup_scheduler_min_lr
                )
                scheduler_name = "CosineAnnealingLR"
            else:
                start_factor = 1.0
                end_factor = args.warmup_scheduler_min_lr / args.learning_rate
                scheduler = torch.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=start_factor,
                    end_factor=end_factor,
                    total_iters=args.warmup_epochs
                )
                scheduler_name = "LinearLR"

            print(f"\n📉 Learning rate scheduler: Two-Phase {scheduler_name}")
            print(f"   Phase 1 (Warmup - epochs 0-{args.warmup_epochs-1}):")
            print(f"      Initial LR: {args.learning_rate}")
            print(f"      Target LR: {args.warmup_scheduler_min_lr}")
            print(f"   Phase 2 (Post-warmup - epochs {args.warmup_epochs}-{args.num_epochs-1}):")
            print(f"      Reset LR to: {args.learning_rate}")
            print(f"      Min LR: {args.scheduler_min_lr}")
        else:
            if args.scheduler_type == 'cosine':
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=args.num_epochs - args.warmup_epochs,
                    eta_min=args.scheduler_min_lr
                )
                scheduler_name = "CosineAnnealingLR"
            else:
                total_iters = args.num_epochs - args.warmup_epochs
                if args.linear_scheduler_direction == 'decay':
                    start_factor = 1.0
                    end_factor = args.scheduler_min_lr / args.learning_rate
                    scheduler = torch.optim.lr_scheduler.LinearLR(
                        optimizer,
                        start_factor=start_factor,
                        end_factor=end_factor,
                        total_iters=total_iters
                    )
                    scheduler_name = "LinearLR (decay)"
                    target_desc = f"Min LR: {args.scheduler_min_lr}"
                else:
                    max_lr = args.scheduler_min_lr
                    base_lr = args.learning_rate
                    scheduler = torch.optim.lr_scheduler.LambdaLR(
                        optimizer,
                        lr_lambda=lambda epoch: min(max_lr / base_lr, 1.0 + (max_lr / base_lr - 1.0) * (epoch / total_iters))
                    )
                    scheduler_name = "LambdaLR (warmup)"
                    target_desc = f"Max LR: {args.scheduler_min_lr}"

            print(f"\n📉 Learning rate scheduler: Single-Phase {scheduler_name}")
            print(f"   Warmup (epochs 0-{args.warmup_epochs-1}): Fixed LR at {args.learning_rate}")
            print(f"   Post-warmup (epochs {args.warmup_epochs}-{args.num_epochs-1}):")
            print(f"      Initial LR: {args.learning_rate}")
            print(f"      {target_desc}")
    else:
        print(f"\n📉 Learning rate: Fixed at {args.learning_rate}")

    training_metrics = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1_macro': [],
        'synthetic_bags_per_epoch': [],
        'learning_rate': []
    }

    best_val_acc = loaded_val_acc
    best_epoch = start_epoch

    plateau_counter = 0
    plateau_triggered = False
    best_plateau_metric = float('inf') if args.plateau_metric == 'val_loss' else 0.0
    plateau_metric_is_loss = args.plateau_metric == 'val_loss'

    per_class_f1_history = {cls: [] for cls in class_names}

    if generator is not None and generator.average_bag_size is None:
        avg_bag_size = calculate_average_bag_size(train_loader)
        generator.average_bag_size = avg_bag_size
        print(f"Calculated average bag size: {avg_bag_size}")

    cached_virtual_bags = None
    cached_synthetic_dataset = None
    cached_train_loader = None
    last_generation_epoch = -1

    for epoch in range(start_epoch, args.num_epochs):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{args.num_epochs}")
        print(f"{'='*80}")

        in_warmup = epoch < args.warmup_epochs
        use_synthetic = args.enable_synthetic_bags and not in_warmup

        if use_two_phase and epoch == args.warmup_epochs:
            print(f"\n🔄 SCHEDULER RESET: Transitioning from warmup to post-warmup phase")
            phase2_lr = args.phase2_start_lr if args.phase2_start_lr is not None else args.learning_rate
            print(f"   Resetting learning rate from {optimizer.param_groups[0]['lr']:.6f} to {phase2_lr}")
            for param_group in optimizer.param_groups:
                param_group['lr'] = phase2_lr
            total_iters = args.num_epochs - args.warmup_epochs

            if args.scheduler_type == 'cosine':
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=total_iters,
                    eta_min=args.scheduler_min_lr
                )
                scheduler_name = "CosineAnnealingLR"
                target_desc = f"min LR {args.scheduler_min_lr}"

            elif args.scheduler_type == 'linear':
                if args.linear_scheduler_direction == 'decay':
                    start_factor = 1.0
                    end_factor = args.scheduler_min_lr / phase2_lr
                    scheduler = torch.optim.lr_scheduler.LinearLR(
                        optimizer,
                        start_factor=start_factor,
                        end_factor=end_factor,
                        total_iters=total_iters
                    )
                    scheduler_name = "LinearLR (decay)"
                    target_desc = f"min LR {args.scheduler_min_lr}"
                else:
                    max_lr = args.scheduler_min_lr
                    base_lr = phase2_lr
                    scheduler = torch.optim.lr_scheduler.LambdaLR(
                        optimizer,
                        lr_lambda=lambda epoch: min(max_lr / base_lr, 1.0 + (max_lr / base_lr - 1.0) * (epoch / total_iters))
                    )
                    scheduler_name = "LambdaLR (warmup)"
                    target_desc = f"max LR {args.scheduler_min_lr}"

            elif args.scheduler_type == 'step':
                milestones = [int(m) for m in args.step_milestones.split(',')]
                scheduler = torch.optim.lr_scheduler.MultiStepLR(
                    optimizer,
                    milestones=milestones,
                    gamma=args.step_gamma
                )
                scheduler_name = "MultiStepLR"
                target_desc = f"drops at epochs {milestones}, gamma={args.step_gamma}"

            elif args.scheduler_type == 'exponential':
                scheduler = torch.optim.lr_scheduler.ExponentialLR(
                    optimizer,
                    gamma=args.exponential_gamma
                )
                scheduler_name = "ExponentialLR"
                target_desc = f"gamma={args.exponential_gamma} per epoch"

            elif args.scheduler_type == 'cyclic':
                base_lr = args.cyclic_base_lr if args.cyclic_base_lr is not None else args.scheduler_min_lr
                max_lr = args.cyclic_max_lr if args.cyclic_max_lr is not None else phase2_lr
                scheduler = torch.optim.lr_scheduler.CyclicLR(
                    optimizer,
                    base_lr=base_lr,
                    max_lr=max_lr,
                    step_size_up=args.cyclic_step_size,
                    mode='triangular',
                    cycle_momentum=False
                )
                scheduler_name = "CyclicLR"
                target_desc = f"oscillates {base_lr:.6f} ↔ {max_lr:.6f}, period={args.cyclic_step_size*2}"

            elif args.scheduler_type == 'cosine_restarts':
                scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    optimizer,
                    T_0=args.cosine_restarts_t0,
                    T_mult=args.cosine_restarts_tmult,
                    eta_min=args.scheduler_min_lr
                )
                scheduler_name = "CosineAnnealingWarmRestarts"
                target_desc = f"T_0={args.cosine_restarts_t0}, T_mult={args.cosine_restarts_tmult}, min LR {args.scheduler_min_lr}"

            elif args.scheduler_type == 'onecycle':
                scheduler = torch.optim.lr_scheduler.OneCycleLR(
                    optimizer,
                    max_lr=phase2_lr * 2,
                    total_steps=total_iters,
                    pct_start=0.5,
                    anneal_strategy='cos',
                    final_div_factor=phase2_lr / args.scheduler_min_lr
                )
                scheduler_name = "OneCycleLR"
                target_desc = f"peak at {phase2_lr*2:.6f}, final {args.scheduler_min_lr:.6f}"

            else:
                raise ValueError(f"Unknown scheduler type: {args.scheduler_type}")

            print(f"   New {scheduler_name} scheduler: {total_iters} epochs, {target_desc}\n")

        if epoch == args.warmup_epochs and args.phase2_loss_type != args.phase1_loss_type:
            print(f"🔄 LOSS FUNCTION SWITCH: Transitioning to Phase 2 loss")
            criterion = create_loss_function(
                args.phase2_loss_type,
                num_classes=len(class_names),
                focal_gamma=args.focal_gamma,
                focal_alpha=args.focal_alpha,
                label_smoothing=args.label_smoothing,
                topk_k=args.topk_k,
                topk_alpha=args.topk_alpha,
                device=device
            )
            print()

        if args.enable_emb_augmenter:
            emb_aug_active = epoch >= args.emb_augmenter_warmup_epochs
            if emb_aug_active:
                print(f"🎨 EmbAugmenter: ACTIVE (p={args.emb_augmenter_p})")
            else:
                print(f"🎨 EmbAugmenter: WARMUP (will activate at epoch {args.emb_augmenter_warmup_epochs+1})")

        if not use_synthetic:
            if in_warmup:
                print(f"🔥 WARMUP PHASE (epoch {epoch+1}/{args.warmup_epochs}): Using real bags only")
            else:
                print(f"📦 Using real bags only (synthetic bags disabled)")
            current_train_loader = train_loader
            num_synthetic_bags = 0
        else:
            epochs_since_last_gen = epoch - last_generation_epoch
            should_regenerate = (cached_train_loader is None) or (epochs_since_last_gen >= args.synthetic_bag_refresh_interval)

            if should_regenerate:
                print(f"🎯 SYNTHETIC BAG PHASE: Generating new virtual bags...")
                if last_generation_epoch >= 0:
                    print(f"   (Last generated at epoch {last_generation_epoch+1}, {epochs_since_last_gen} epochs ago)")

                synthetic_start = time.time()

                virtual_bags = generator.generate_bags_fixed_count(
                    num_bags_per_class=args.synthetic_bags_per_case
                )
                num_synthetic_bags = len(virtual_bags)
                synthetic_time = time.time() - synthetic_start

                print(f"   Generated {num_synthetic_bags} virtual bags")
                print(f"   ⏱️  Synthetic bag generation time: {synthetic_time:.2f}s")

                dataloader_start = time.time()
                synthetic_dataset = SyntheticBagDataset(
                    real_dataset=train_loader.dataset,
                    virtual_bags=virtual_bags,
                    use_virtual=True
                )

                current_train_loader = DataLoader(
                    synthetic_dataset,
                    batch_size=args.batch_size,
                    shuffle=True,
                    num_workers=4,
                    collate_fn=collate_fn_with_mask if args.use_attention_mask else collate_fn,
                    drop_last=True
                )
                dataloader_time = time.time() - dataloader_start

                synthetic_dataset.print_statistics()
                print(f"   ⏱️  DataLoader creation time: {dataloader_time:.2f}s")

                cached_virtual_bags = virtual_bags
                cached_synthetic_dataset = synthetic_dataset
                cached_train_loader = current_train_loader
                last_generation_epoch = epoch

            else:
                print(f"♻️  REUSING cached synthetic bags from epoch {last_generation_epoch+1}")
                print(f"   ({epochs_since_last_gen} epochs ago, will regenerate in {args.synthetic_bag_refresh_interval - epochs_since_last_gen} epoch(s))")
                current_train_loader = cached_train_loader
                num_synthetic_bags = len(cached_virtual_bags)
                print(f"   Using {num_synthetic_bags} cached virtual bags")

        training_metrics['synthetic_bags_per_epoch'].append(num_synthetic_bags)

        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        epoch_start = time.time()
        for batch_idx, batch in enumerate(current_train_loader):
            features, labels = batch[0], batch[1]
            attention_mask = batch[2].to(device) if len(batch) > 2 else None
            features = features.to(device)
            labels = labels.to(device)

            emb_aug_active = epoch >= args.emb_augmenter_warmup_epochs
            if emb_augmenter is not None and emb_aug_active and np.random.random() < args.emb_augmenter_p:
                with torch.no_grad():
                    features = emb_augmenter.generate(features)

            outputs, attention_weights = model(features, return_attention=True, attention_mask=attention_mask)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

            if args.enable_synthetic_bags:
                pool_update_start = time.time()
                with torch.no_grad():
                    probs = torch.softmax(outputs, dim=1)
                    confidences, predictions = torch.max(probs, dim=1)

                    for i in range(features.size(0)):
                        pool_manager.update_pools(
                            features=features[i],
                            attention_weights=attention_weights[i],
                            label=labels[i].item(),
                            prediction=predictions[i].item(),
                            confidence=confidences[i].item(),
                            min_confidence=args.min_confidence
                        )

                if (batch_idx + 1) % 10 == 0:
                    pool_update_time = time.time() - pool_update_start
                    if pool_update_time > 0.1:
                        print(f"   ⏱️  Pool update time (batch {batch_idx+1}): {pool_update_time:.3f}s")

            if (batch_idx + 1) % 10 == 0:
                print(f"   Batch [{batch_idx+1}/{len(current_train_loader)}] "
                      f"Loss: {loss.item():.4f} "
                      f"Acc: {100 * train_correct / train_total:.2f}%")

        epoch_time = time.time() - epoch_start
        avg_train_loss = train_loss / len(current_train_loader)
        train_acc = train_correct / train_total

        current_lr = optimizer.param_groups[0]['lr']

        training_metrics['train_loss'].append(avg_train_loss)
        training_metrics['train_acc'].append(train_acc)
        training_metrics['learning_rate'].append(current_lr)

        print(f"\n⏱️  Training epoch time: {epoch_time:.2f}s")

        if args.enable_val_epoch_sampling:
            val_loader.dataset.set_epoch(epoch)

        val_metrics = evaluate_model(model, val_loader, class_names, device, criterion=criterion,
                                     use_attention_mask=args.use_attention_mask)

        avg_val_loss = val_metrics['loss']
        val_acc = val_metrics['accuracy']

        training_metrics['val_loss'].append(avg_val_loss)
        training_metrics['val_acc'].append(val_acc)
        training_metrics['val_f1_macro'].append(val_metrics['f1_macro'])

        print(f"\n📊 Epoch {epoch+1} Summary:")
        print(f"   Learning Rate: {current_lr:.6f}")
        print(f"   Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"   Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.4f}")
        print(f"   Val F1 (Macro): {val_metrics['f1_macro']:.4f}")
        print(f"   Val F1 (Micro): {val_metrics['f1_micro']:.4f}")
        print(f"   Val ROC AUC (Macro): {val_metrics['roc_auc_macro']:.4f}")
        print(f"   Val AUPRC (Macro): {val_metrics['avg_precision_macro']:.4f}")

        print("\n   Confusion Matrix (Validation):")
        cm = val_metrics['confusion_matrix']
        header = "   Predicted: " + " | ".join([f"{name:>12}" for name in class_names])
        print(header)
        print("   " + "-" * len(header))
        for i, row in enumerate(cm):
            row_str = " | ".join([f"{val:>12}" for val in row])
            print(f"   {class_names[i]:>12} | {row_str}")

        print("\n   Per-Class Performance:")
        per_class_df = val_metrics['per_class_metrics']
        print(f"   {'Class':<12}   {'P':>5}  {'R':>5}  {'F1':>5}  {'Acc':>5}  {'AUC':>5}")
        print(f"   {'-'*50}")
        for _, row in per_class_df.iterrows():
            acc_str = f"{row['accuracy']:.3f}" if 'accuracy' in row and not np.isnan(row['accuracy']) else "  N/A"
            auc_str = f"{row['roc_auc']:.3f}" if 'roc_auc' in row and not np.isnan(row['roc_auc']) else "  N/A"
            print(f"   {row['class']:<12}   {row['precision']:.3f}  {row['recall']:.3f}  {row['f1']:.3f}  {acc_str}  {auc_str}")

        if args.enable_synthetic_bags:
            pool_sizes = pool_manager.get_pool_sizes()
            total_key = sum(pool_sizes['key_instances'].values())
            total_reg = sum(pool_sizes['regular_instances'].values())
            print(f"\n   Instance pools: {total_key} key, {total_reg} regular")

        for _, row in per_class_df.iterrows():
            per_class_f1_history[row['class']].append(row['f1'])

        if args.enable_adaptive_class_weighting and epoch >= args.adaptive_start_epoch:
            adaptive_weights = compute_adaptive_class_weights(
                per_class_f1_history, class_names,
                target_f1=args.adaptive_target_f1,
                max_boost=args.adaptive_max_boost,
                window=args.adaptive_window,
                device=device
            )

            if adaptive_weights.max() > 1.05:
                criterion = torch.nn.CrossEntropyLoss(weight=adaptive_weights).to(device)
                boosted = [(cls, w.item()) for cls, w in zip(class_names, adaptive_weights) if w > 1.05]
                baseline = [cls for cls, w in zip(class_names, adaptive_weights) if w <= 1.05]
                print(f"\n   🎯 Adaptive class weights (target F1={args.adaptive_target_f1}):")
                for cls, w in boosted:
                    rolling = np.mean(per_class_f1_history[cls][-args.adaptive_window:])
                    print(f"      {cls:<6}: weight={w:.2f}  (rolling F1={rolling:.3f})")
                print(f"      Baseline (weight=1.0): {', '.join(baseline)}")
            else:
                criterion = torch.nn.CrossEntropyLoss().to(device)
                print(f"\n   🎯 All classes at/above target F1={args.adaptive_target_f1} — using unweighted CE")

        if args.enable_plateau_class_weighting and not plateau_triggered:
            if args.plateau_metric == 'val_loss':
                current_metric = avg_val_loss
            elif args.plateau_metric == 'val_acc':
                current_metric = val_acc
            elif args.plateau_metric == 'val_f1_macro':
                current_metric = val_metrics['f1_macro']

            if plateau_metric_is_loss:
                improved = current_metric < (best_plateau_metric - args.plateau_threshold)
            else:
                improved = current_metric > (best_plateau_metric + args.plateau_threshold)

            if improved:
                best_plateau_metric = current_metric
                plateau_counter = 0
            else:
                plateau_counter += 1

            if plateau_counter >= args.plateau_patience:
                plateau_triggered = True
                print(f"\n   ⚠️  PLATEAU DETECTED after {plateau_counter} epochs of no improvement")
                print(f"   📊 Switching to class-weighted loss to boost rare classes...")

                all_labels = []
                for batch in train_loader:
                    all_labels.extend(batch[1].cpu().numpy().tolist())

                from modules.balanced_training import calculate_class_weights
                class_weights = calculate_class_weights(
                    all_labels,
                    method=args.plateau_weight_method
                ).to(device)

                print(f"   Class weights ({args.plateau_weight_method}):")
                for i, weight in enumerate(class_weights):
                    print(f"     {class_names[i]}: {weight:.3f}")

                if args.phase2_loss_type == 'focal':
                    criterion = FocalLoss(
                        gamma=args.focal_gamma,
                        alpha=class_weights
                    ).to(device)
                    print(f"   Switched to Focal Loss with per-class alpha")
                else:
                    criterion = torch.nn.CrossEntropyLoss(weight=class_weights).to(device)
                    print(f"   Switched to Cross-Entropy with class weights")

                print(f"   This will help the model focus on rare classes for remaining epochs\n")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': avg_val_loss,
                'class_names': class_names,
                'num_classes': num_classes,
                'model_config': {
                    'd_model': feature_dim,
                    'latent_dim': getattr(args, 'latent_dim', 128),
                    'dropout': getattr(args, 'dropout', 0.0),
                    'attention_dropout': getattr(args, 'attention_dropout', 0.0),
                    'use_layer_norm': getattr(model, 'use_layer_norm', False),
                    'use_batch_norm': getattr(model, 'use_batch_norm', False),
                    'use_skip_connection': getattr(model, 'use_skip_connection', False)
                },
                'args': args
            }
            torch.save(checkpoint, os.path.join(args.output_dir, 'best_model.pt'))
            print(f"   ✓ Saved best model (acc: {val_acc:.4f})")

        if scheduler is not None:
            if use_two_phase:
                scheduler.step()
            else:
                if not in_warmup:
                    scheduler.step()

    print(f"\n{'='*80}")
    print(f"Training complete! Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch+1}")
    print(f"{'='*80}")

    if args.enable_synthetic_bags:
        print("\nFinal Instance Pool Statistics:")
        pool_manager.print_statistics(class_names=class_names)
        gen_stats = generator.get_statistics()
        print(f"\nTotal synthetic bags generated: {gen_stats['total_generated']}")
        per_class_gen = gen_stats['generated_per_class']
        per_class_gen_names = {class_names[cls]: count for cls, count in per_class_gen.items()}
        print(f"Per-class generation: {per_class_gen_names}")

    print(f"\n{'='*80}")
    print("CASE-LEVEL AGGREGATION EVALUATION")
    print(f"{'='*80}")
    print("Evaluating case-level performance using validation data...")

    case_results = evaluate_case_level_performance(
        model=model,
        val_loader=val_loader,
        master_df=master_df,
        class_names=class_names,
        device=device,
        output_dir=args.output_dir
    )

    training_metrics['case_aggregation'] = case_results

    return model, training_metrics


def main():
    """Main training function."""
    args = parse_arguments()

    set_seed(args.random_state)

    print("="*80)
    print("MIL TRAINING WITH SYNTHETIC BAG GENERATION")
    print("="*80)
    print("Based on: 'A novel multiple instance learning framework for")
    print("COVID-19 severity assessment via data augmentation and")
    print("self-supervised learning' (Medical Image Analysis, 2021)")
    print("="*80)

    os.makedirs(args.output_dir, exist_ok=True)

    print("\nLoading dataset...")
    master_df = pd.read_csv(args.master_df_path)
    print(f"Loaded {len(master_df)} samples")

    holdout_slide_names = None
    pathologist_data = None
    if args.pathologist_review_file and args.holdout_slides_file:
        raise ValueError(
            "--pathologist_review_file and --holdout_slides_file are mutually exclusive; "
            "pick one source for the holdout set."
        )
    if args.pathologist_review_file:
        holdout_slide_names, pathologist_data = load_pathologist_review(
            args.pathologist_review_file, master_df
        )
    elif args.holdout_slides_file:
        holdout_slide_names = load_holdout_slides_file(
            args.holdout_slides_file, master_df
        )

    print("Creating patient-level dataloaders with bag size stratification...")
    print(f"  Min patches per slide: {args.min_patches}")
    print(f"  Max patches per slide: {args.max_patches}")
    print(f"  Bag size stratification: {not args.disable_bag_stratification}")
    if not args.disable_bag_stratification:
        print(f"  Stratification bins: {args.stratification_bins}")

    train_loader, val_loader, test_loader, holdout_loader = create_patient_level_dataloaders(
        h5_directory=args.h5_directory,
        master_df=master_df,
        train_batch_size=args.batch_size,
        num_workers=4,
        val_split=args.val_split,
        test_split=args.test_split,
        random_state=args.random_state,
        stratify_by_slide_distribution=True,
        max_iterations=100,
        min_patches=args.min_patches,
        max_patches=args.max_patches,
        random_sampling=True,
        use_bag_size_stratification=not args.disable_bag_stratification,
        num_bins=args.stratification_bins,
        holdout_slide_names=holdout_slide_names,
        use_attention_mask=args.use_attention_mask,
        fixed_subsample=args.fixed_subsample
    )

    if args.oversample_sqrt:
        from torch.utils.data import DataLoader as _DataLoader
        from modules.feature_dataset_phase_2 import BagSizeStratifiedBatchSampler
        _ds = train_loader.dataset
        _labels = [_ds.label_dict[os.path.basename(f).replace('.h5', '.svs')] for f in _ds.h5_files]
        _counts = {c: _labels.count(c) for c in set(_labels)}
        _n_max = max(_counts.values())
        _factor = {c: max(1, int(round((_n_max / n) ** 0.5))) for c, n in _counts.items()}
        _new_files = []
        for f, lab in zip(_ds.h5_files, _labels):
            _new_files.extend([f] * _factor[lab])
        print(f"\n🔁 Square-root oversampling of the training set: {len(_ds.h5_files)} -> {len(_new_files)} slide entries")
        for c in sorted(_counts):
            print(f"     {_ds.label_to_diagnosis[c]}: {_counts[c]} x{_factor[c]} = {_counts[c] * _factor[c]}")
        _ds.h5_files = _new_files
        _collate = collate_fn_with_mask if args.use_attention_mask else collate_fn
        if not args.disable_bag_stratification:
            _sampler = BagSizeStratifiedBatchSampler(_ds, batch_size=args.batch_size,
                                                     num_bins=args.stratification_bins, shuffle=True, drop_last=True)
            train_loader = _DataLoader(_ds, batch_sampler=_sampler, num_workers=4, collate_fn=_collate)
        else:
            train_loader = _DataLoader(_ds, batch_size=args.batch_size, shuffle=True, num_workers=4,
                                       collate_fn=_collate, drop_last=True)

    if args.enable_full_slide_validation:
        print("Using full slides (no patch sampling) for validation during training epochs...")
        val_loader.dataset.set_full_slide_mode(True)
        if test_loader is not None:
            test_loader.dataset.set_full_slide_mode(True)

        if args.enable_val_epoch_sampling:
            print("  ⚠️  Warning: --enable_val_epoch_sampling has no effect when using full slide validation")

    sample_dataset = train_loader.dataset
    if hasattr(sample_dataset, 'label_to_diagnosis'):
        label_to_name = sample_dataset.label_to_diagnosis
        sorted_indices = sorted(label_to_name.keys())
        class_names = [label_to_name[i] for i in sorted_indices]
        num_classes = len(class_names)
    else:
        raise ValueError("Dataset missing label_to_diagnosis attribute")

    print(f"Found {num_classes} classes: {class_names}")

    if args.enable_synthetic_bags:
        rare_classes = identify_rare_classes(
            train_loader,
            class_names,
            threshold=args.rare_class_threshold,
            augment_all=args.augment_all_classes
        )
        rare_class_names = [class_names[cls] for cls in sorted(rare_classes)]
        if args.augment_all_classes:
            print(f"\n🎯 Augmenting all {len(rare_classes)} classes: {rare_class_names}")
        else:
            print(f"\n🎯 Identified {len(rare_classes)} rare classes: {rare_class_names}")
    else:
        rare_classes = set()
        print("\n⚠️  Synthetic bag generation disabled")

    device = get_device(args.gpu_device)
    print(f"\nUsing device: {device}")

    feature_dim = detect_feature_dim(args.h5_directory, verbose=True)

    model = GatedMILClassifier(
        d_model=feature_dim,
        num_classes=num_classes,
        latent_dim=args.latent_dim,
        dropout=args.dropout,
        attention_dropout=args.attention_dropout,
        use_batch_norm=args.use_batch_norm
    ).to(device)

    print(f"Created model with {sum(p.numel() for p in model.parameters())} parameters")

    emb_augmenter = None
    if args.enable_emb_augmenter:
        if args.emb_augmenter_path is None:
            raise ValueError("--emb_augmenter_path required when --enable_emb_augmenter is set")

        print("\n🎨 Loading EmbAugmenter...")
        print(f"   Path: {args.emb_augmenter_path}")

        from modules.embedding_augmenter import EmbAugmenterGAN

        checkpoint = torch.load(args.emb_augmenter_path, map_location=device, weights_only=False)
        architecture = checkpoint.get('architecture', 'independent')
        feature_dim = checkpoint.get('feature_dim', 1024)

        print(f"   Architecture: {architecture} (auto-detected)")
        print(f"   Feature dimension: {feature_dim}")
        print(f"   Augmentation probability: {args.emb_augmenter_p}")

        emb_augmenter = EmbAugmenterGAN(
            feature_dim=feature_dim,
            architecture=architecture,
            device=device
        )
        emb_augmenter.load(args.emb_augmenter_path)
        emb_augmenter.generator.eval()
        print("   ✓ EmbAugmenter loaded successfully")

    if args.enable_synthetic_bags:
        print("\n🔧 Initializing synthetic bag generation...")
        print(f"   Alpha (key proportion): {args.alpha}")
        print(f"   Gamma (regular proportion): {args.gamma}")
        print(f"   Warmup epochs: {args.warmup_epochs}")
        print(f"   Min confidence: {args.min_confidence}")

        pool_manager = InstancePoolManager(
            num_classes=num_classes,
            rare_class_indices=rare_classes,
            alpha=args.alpha,
            gamma=args.gamma,
            max_pool_size=10000
        )

        generator = SyntheticBagGenerator(
            pool_manager=pool_manager,
            average_bag_size=None,
            alpha=args.alpha
        )
    else:
        pool_manager = None
        generator = None

    model, training_metrics = train_with_synthetic_bags(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        pool_manager=pool_manager,
        generator=generator,
        class_names=class_names,
        master_df=master_df,
        args=args,
        device=device,
        emb_augmenter=emb_augmenter
    )

    print("\n" + "="*80)
    print("FINAL EVALUATION")
    print("="*80)

    checkpoint = torch.load(os.path.join(args.output_dir, 'best_model.pt'), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    if args.enable_full_slide_final_eval and not args.enable_full_slide_validation:
        print("Using full slides (no patch sampling) for final evaluation...")
        val_loader.dataset.set_full_slide_mode(True)
        if test_loader is not None:
            test_loader.dataset.set_full_slide_mode(True)
    elif args.enable_full_slide_validation:
        print("Full slide mode already enabled during training - using for final evaluation")

    final_metrics = evaluate_model(model, val_loader, class_names, device, use_attention_mask=args.use_attention_mask)

    print(f"\nFinal Performance:")
    print(f"  Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"  F1-Score (Macro): {final_metrics['f1_macro']:.4f}")
    print(f"  F1-Score (Micro): {final_metrics['f1_micro']:.4f}")
    print(f"  ROC AUC (Macro): {final_metrics['roc_auc_macro']:.4f}")
    print(f"  AUPRC (Macro): {final_metrics['avg_precision_macro']:.4f}")

    print("\nFinal Confusion Matrix (Validation):")
    cm = final_metrics['confusion_matrix']
    header = "Predicted: " + " | ".join([f"{name:>12}" for name in class_names])
    print(header)
    print("-" * len(header))
    for i, row in enumerate(cm):
        row_str = " | ".join([f"{val:>12}" for val in row])
        print(f"{class_names[i]:>12} | {row_str}")

    print("\nPer-Class Performance:")
    print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 55)
    per_class_df = final_metrics['per_class_metrics']
    for _, row in per_class_df.iterrows():
        print(f"{row['class']:<15} {row['precision']:<12.4f} {row['recall']:<12.4f} {row['f1']:<12.4f}")

    print("\nGenerating confusion matrix visualization...")
    plot_confusion_matrix(
        final_metrics['confusion_matrix'],
        class_names,
        title='Confusion Matrix (Validation)',
        output_path=os.path.join(args.output_dir, 'confusion_matrix.png')
    )
    print(f"  Saved to {os.path.join(args.output_dir, 'confusion_matrix.png')}")

    test_metrics = None
    test_case_results = None

    if test_loader is not None:
        print("\n" + "="*80)
        print("TEST SET EVALUATION")
        print("="*80)

        test_metrics = evaluate_model(model, test_loader, class_names, device, use_attention_mask=args.use_attention_mask)

        print(f"\nTest Set Performance:")
        print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"  F1-Score (Macro): {test_metrics['f1_macro']:.4f}")
        print(f"  F1-Score (Micro): {test_metrics['f1_micro']:.4f}")
        print(f"  ROC AUC (Macro): {test_metrics['roc_auc_macro']:.4f}")
        print(f"  AUPRC (Macro): {test_metrics['avg_precision_macro']:.4f}")

        print("\nTest Set Confusion Matrix:")
        cm_test = test_metrics['confusion_matrix']
        header = "Predicted: " + " | ".join([f"{name:>12}" for name in class_names])
        print(header)
        print("-" * len(header))
        for i, row in enumerate(cm_test):
            row_str = " | ".join([f"{val:>12}" for val in row])
            print(f"{class_names[i]:>12} | {row_str}")

        print("\nTest Set Per-Class Performance:")
        print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-" * 55)
        per_class_test = test_metrics['per_class_metrics']
        for _, row in per_class_test.iterrows():
            print(f"{row['class']:<15} {row['precision']:<12.4f} {row['recall']:<12.4f} {row['f1']:<12.4f}")

        print("\nGenerating test confusion matrix visualization...")
        plot_confusion_matrix(
            test_metrics['confusion_matrix'],
            class_names,
            title='Confusion Matrix (Test Set)',
            output_path=os.path.join(args.output_dir, 'confusion_matrix_test.png')
        )
        print(f"  Saved to {os.path.join(args.output_dir, 'confusion_matrix_test.png')}")

        print("\n" + "="*80)
        print("Evaluating case-level performance on test set...")

        test_case_results = evaluate_case_level_performance(
            model=model,
            val_loader=test_loader,
            master_df=master_df,
            class_names=class_names,
            device=device,
            output_dir=args.output_dir
        )

        print("\nTest Set Case-Level Aggregation Results:")
        for method in ['attention_weighted', 'max_confidence', 'simple_average', 'majority_vote']:
            acc = test_case_results[method]['accuracy']
            print(f"  {method}: {acc:.4f}")

        case_agg_test_path = os.path.join(args.output_dir, 'case_aggregation_results_test.json')
        with open(case_agg_test_path, 'w') as f:
            json.dump(test_case_results, f, indent=2)
        print(f"\nTest case aggregation results saved to: {case_agg_test_path}")
        print("="*80)

    holdout_metrics = None
    holdout_comparison = None
    holdout_case_results = None

    if holdout_loader is not None and pathologist_data is None:
        print("\n" + "="*80)
        print("HOLDOUT SET EVALUATION (Fixed Holdout)")
        print("="*80)

        holdout_loader.dataset.set_full_slide_mode(True)

        holdout_metrics = evaluate_model(model, holdout_loader, class_names, device, use_attention_mask=args.use_attention_mask)

        print(f"\nHoldout Set Performance (slide-level):")
        print(f"  Accuracy: {holdout_metrics['accuracy']:.4f}")
        print(f"  F1-Score (Macro): {holdout_metrics['f1_macro']:.4f}")
        print(f"  F1-Score (Micro): {holdout_metrics['f1_micro']:.4f}")
        if 'roc_auc_macro' in holdout_metrics:
            print(f"  ROC AUC (Macro): {holdout_metrics['roc_auc_macro']:.4f}")
        if 'avg_precision_macro' in holdout_metrics:
            print(f"  AUPRC (Macro): {holdout_metrics['avg_precision_macro']:.4f}")

        print("\nHoldout Confusion Matrix:")
        cm_holdout = holdout_metrics['confusion_matrix']
        header = "Predicted: " + " | ".join([f"{name:>12}" for name in class_names])
        print(header)
        print("-" * len(header))
        for i, row in enumerate(cm_holdout):
            row_str = " | ".join([f"{val:>12}" for val in row])
            print(f"{class_names[i]:>12} | {row_str}")

        plot_confusion_matrix(
            holdout_metrics['confusion_matrix'],
            class_names,
            title='Confusion Matrix (Holdout)',
            output_path=os.path.join(args.output_dir, 'confusion_matrix_holdout.png')
        )

        print("\n" + "="*80)
        print("Evaluating case-level performance on holdout set...")
        holdout_case_results = evaluate_case_level_performance(
            model=model,
            val_loader=holdout_loader,
            master_df=master_df,
            class_names=class_names,
            device=device,
            output_dir=args.output_dir,
        )
        case_agg_holdout_path = os.path.join(args.output_dir, 'case_aggregation_results_holdout.json')
        with open(case_agg_holdout_path, 'w') as f:
            json.dump(holdout_case_results, f, indent=2)

        print("\nHoldout Case-Level Aggregation Results:")
        for method in ['attention_weighted', 'max_confidence', 'simple_average', 'majority_vote']:
            acc = holdout_case_results[method]['accuracy']
            print(f"  {method}: {acc:.4f}")
        print("="*80)

    if holdout_loader is not None and pathologist_data is not None:
        print("\n" + "="*80)
        print("HOLDOUT SET EVALUATION (Pathologist-Reviewed Slides)")
        print("="*80)

        holdout_loader.dataset.set_full_slide_mode(True)

        holdout_metrics = evaluate_model(model, holdout_loader, class_names, device, use_attention_mask=args.use_attention_mask)

        print(f"\nHoldout Set Performance (Model vs Ground Truth):")
        print(f"  Accuracy: {holdout_metrics['accuracy']:.4f}")
        print(f"  F1-Score (Macro): {holdout_metrics['f1_macro']:.4f}")
        print(f"  F1-Score (Micro): {holdout_metrics['f1_micro']:.4f}")

        print("\nHoldout Confusion Matrix (Model Predictions):")
        cm_holdout = holdout_metrics['confusion_matrix']
        header = "Predicted: " + " | ".join([f"{name:>12}" for name in class_names])
        print(header)
        print("-" * len(header))
        for i, row in enumerate(cm_holdout):
            row_str = " | ".join([f"{val:>12}" for val in row])
            print(f"{class_names[i]:>12} | {row_str}")

        print("\n" + "-"*60)
        print("PER-SLIDE COMPARISON: Model vs Pathologist vs Ground Truth")
        print("-"*60)

        holdout_comparison = []
        model.eval()

        with torch.no_grad():
            for idx in range(len(holdout_loader.dataset)):
                features, label = holdout_loader.dataset[idx]
                h5_file = holdout_loader.dataset.h5_files[idx]
                slide_name = os.path.basename(h5_file).replace('.h5', '.svs')

                features = features.unsqueeze(0).to(device)
                outputs, _ = model(features, return_attention=True)
                probs = torch.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probs, dim=1)
                model_pred = class_names[predicted.item()]
                model_conf = confidence.item()

                true_label = class_names[label] if label >= 0 else "Unknown"

                path_data = pathologist_data.get(slide_name, {})
                path_diagnosis = path_data.get('diagnosis_label', 'N/A')

                model_correct = (model_pred == true_label)
                path_correct = (path_diagnosis == true_label)
                model_agrees_path = (model_pred == path_diagnosis)

                comparison_entry = {
                    'slide_name': slide_name,
                    'true_label': true_label,
                    'model_prediction': model_pred,
                    'model_confidence': model_conf,
                    'pathologist_diagnosis': path_diagnosis,
                    'model_correct': model_correct,
                    'pathologist_correct': path_correct,
                    'model_agrees_pathologist': model_agrees_path
                }
                holdout_comparison.append(comparison_entry)

                model_status = "✓" if model_correct else "✗"
                path_status = "✓" if path_correct else "✗"
                agree_status = "=" if model_agrees_path else "≠"

                print(f"  {slide_name}: GT={true_label:<8} | "
                      f"Model={model_pred:<8}({model_conf:.2f}){model_status} | "
                      f"Path={path_diagnosis:<8}{path_status} | {agree_status}")

        model_correct_count = sum(1 for c in holdout_comparison if c['model_correct'])
        path_correct_count = sum(1 for c in holdout_comparison if c['pathologist_correct'])
        agreement_count = sum(1 for c in holdout_comparison if c['model_agrees_pathologist'])
        total = len(holdout_comparison)

        print("\n" + "-"*60)
        print("SUMMARY:")
        print(f"  Total slides: {total}")
        print(f"  Model accuracy (vs ground truth): {model_correct_count}/{total} ({100*model_correct_count/total:.1f}%)")
        print(f"  Pathologist accuracy (vs ground truth): {path_correct_count}/{total} ({100*path_correct_count/total:.1f}%)")
        print(f"  Model-Pathologist agreement: {agreement_count}/{total} ({100*agreement_count/total:.1f}%)")
        print("="*80)

        holdout_results = {
            'summary': {
                'total_slides': total,
                'model_accuracy': model_correct_count / total,
                'pathologist_accuracy': path_correct_count / total,
                'model_pathologist_agreement': agreement_count / total
            },
            'per_slide_comparison': holdout_comparison
        }

        holdout_path = os.path.join(args.output_dir, 'holdout_pathologist_comparison.json')
        with open(holdout_path, 'w') as f:
            json.dump(holdout_results, f, indent=2)
        print(f"\nHoldout comparison saved to: {holdout_path}")

        plot_confusion_matrix(
            holdout_metrics['confusion_matrix'],
            class_names,
            title='Confusion Matrix (Holdout - Pathologist Reviewed)',
            output_path=os.path.join(args.output_dir, 'confusion_matrix_holdout.png')
        )
        print(f"Holdout confusion matrix saved to: {os.path.join(args.output_dir, 'confusion_matrix_holdout.png')}")

    results = {
        'args': vars(args),
        'final_metrics': {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                         for k, v in final_metrics.items()
                         if not isinstance(v, (pd.DataFrame, np.ndarray, list))},
        'training_metrics': training_metrics,
        'rare_classes': list(rare_classes) if args.enable_synthetic_bags else []
    }

    if test_metrics is not None:
        results['test_metrics'] = {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                                   for k, v in test_metrics.items()
                                   if not isinstance(v, (pd.DataFrame, np.ndarray, list))}

    if test_case_results is not None:
        results['test_case_aggregation'] = test_case_results

    if holdout_metrics is not None:
        results['holdout_metrics'] = {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                                      for k, v in holdout_metrics.items()
                                      if not isinstance(v, (pd.DataFrame, np.ndarray, list))}

    if holdout_case_results is not None:
        results['holdout_case_aggregation'] = holdout_case_results

    if holdout_comparison is not None:
        total = len(holdout_comparison)
        model_correct = sum(1 for c in holdout_comparison if c['model_correct'])
        path_correct = sum(1 for c in holdout_comparison if c['pathologist_correct'])
        agreement = sum(1 for c in holdout_comparison if c['model_agrees_pathologist'])
        results['holdout_summary'] = {
            'total_slides': total,
            'model_accuracy': model_correct / total if total > 0 else 0,
            'pathologist_accuracy': path_correct / total if total > 0 else 0,
            'model_pathologist_agreement': agreement / total if total > 0 else 0
        }

    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to {args.output_dir}")
    print("="*80)


if __name__ == "__main__":
    main()
