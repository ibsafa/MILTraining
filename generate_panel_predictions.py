#!/usr/bin/env python3
"""Maps predicted diagnostic categories to immunohistochemistry panels and computes panel concordance."""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
import json
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from modules import (
    GatedMILClassifier,
    FeatureDataset,
    create_patient_level_dataloaders,
    set_seed,
    detect_feature_dim
)
from modules.metrics import calculate_topk_accuracy
from modules.case_aggregation import CaseLevelPredictor


CLASS_NAMES = ['AITL', 'ALCL', 'BL', 'CHL', 'CLL', 'DLBCL', 'FL', 'MCL', 'MZL', 'PCN']
NUM_CLASSES = len(CLASS_NAMES)

IDX_TO_CLASS = {i: name for i, name in enumerate(CLASS_NAMES)}
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

DIAGNOSIS_TO_PANEL = {
    'FL':    'Panel 1',
    'DLBCL': 'Panel 1',
    'MZL':   'Panel 2',
    'MCL':   'Panel 2',
    'CLL':   'Panel 2',
    'AITL':  'AITL',
    'ALCL':  'ALCL',
    'BL':    'Panel 1',
    'CHL':   'CHL',
    'PCN':   'PCN',
}

ACCEPTABLE_PANELS = {
    'FL':    {'Panel 1', 'Panel 2'},
    'DLBCL': {'Panel 1'},
    'MZL':   {'Panel 2'},
    'MCL':   {'Panel 2'},
    'CLL':   {'Panel 2'},
    'AITL':  {'AITL'},
    'ALCL':  {'ALCL'},
    'BL':    {'Panel 1'},
    'CHL':   {'CHL'},
    'PCN':   {'PCN'},
}

PANEL1_NEIGHBORS = {CLASS_TO_IDX['DLBCL'], CLASS_TO_IDX['BL']}
PANEL2_NEIGHBORS = {CLASS_TO_IDX['MZL'], CLASS_TO_IDX['CLL'], CLASS_TO_IDX['MCL']}
FL_IDX = CLASS_TO_IDX['FL']


def load_model(model_path, input_dim, num_classes, device, args_dict=None):
    """Load a trained model from checkpoint."""
    latent_dim = args_dict.get('latent_dim', 128) if args_dict else 128
    dropout = args_dict.get('dropout', 0.4) if args_dict else 0.4
    attention_dropout = args_dict.get('attention_dropout', 0.15) if args_dict else 0.15
    use_batch_norm = args_dict.get('use_batch_norm', False) if args_dict else False
    use_layer_norm = args_dict.get('use_layer_norm', False) if args_dict else False
    use_skip_connection = args_dict.get('use_skip_connection', False) if args_dict else False

    model = GatedMILClassifier(
        d_model=input_dim,
        num_classes=num_classes,
        latent_dim=latent_dim,
        dropout=dropout,
        attention_dropout=attention_dropout,
        use_layer_norm=use_layer_norm,
        use_batch_norm=use_batch_norm,
        use_skip_connection=use_skip_connection
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model


def run_inference(model, dataloader, device):
    """Run inference and collect predictions (same as generate_topk_accuracy.py)."""
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for features, labels in dataloader:
            features = features.to(device)
            outputs = model(features)
            probs = F.softmax(outputs, dim=1)

            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())

    all_probs = np.vstack(all_probs)
    all_labels = np.concatenate(all_labels)

    return all_probs, all_labels


def assign_panel(probs, check_top3=False):
    """
    Assign a clinical panel based on model prediction probabilities.

    Args:
        probs: [num_classes] probability array for a single sample
        check_top3: If True, check 2nd AND 3rd predictions for FL conditional logic.
                    If False, only check 2nd prediction.

    Returns:
        str: Panel name ('Panel 1', 'Panel 2', 'AITL', 'ALCL', 'BL', 'CHL', 'PCN')
    """
    ranked = np.argsort(probs)[::-1]
    top1_idx = ranked[0]
    top1_class = IDX_TO_CLASS[top1_idx]

    if top1_idx == FL_IDX:
        if check_top3:
            neighbors = {ranked[1], ranked[2]}
        else:
            neighbors = {ranked[1]}

        if neighbors & PANEL1_NEIGHBORS:
            return 'Panel 1'
        if neighbors & PANEL2_NEIGHBORS:
            return 'Panel 2'
        return 'Panel 1'

    return DIAGNOSIS_TO_PANEL[top1_class]


def compute_panel_accuracy(true_labels, probs, check_top3=False):
    """
    Compute panel-level accuracy.

    For FL cases, either Panel 1 or Panel 2 is correct.
    For all other diagnoses, exact panel match is required.

    Args:
        true_labels: [n_samples] true class indices
        probs: [n_samples, num_classes] probability predictions
        check_top3: Whether to check top-3 for FL conditional logic

    Returns:
        dict with accuracy, per-panel breakdown, and detailed results
    """
    n = len(true_labels)
    correct = 0
    per_panel_results = {}
    detailed_results = []

    for i in range(n):
        true_class = IDX_TO_CLASS[true_labels[i]]
        predicted_panel = assign_panel(probs[i], check_top3=check_top3)
        acceptable = ACCEPTABLE_PANELS[true_class]
        is_correct = predicted_panel in acceptable
        true_panel = DIAGNOSIS_TO_PANEL[true_class]

        if is_correct:
            correct += 1

        if true_class not in per_panel_results:
            per_panel_results[true_class] = {'correct': 0, 'total': 0, 'true_panel': true_panel}
        per_panel_results[true_class]['total'] += 1
        if is_correct:
            per_panel_results[true_class]['correct'] += 1

        ranked = np.argsort(probs[i])[::-1]
        detailed_results.append({
            'true_class': true_class,
            'true_panel': true_panel,
            'predicted_panel': predicted_panel,
            'correct': is_correct,
            'top1': IDX_TO_CLASS[ranked[0]],
            'top2': IDX_TO_CLASS[ranked[1]],
            'top3': IDX_TO_CLASS[ranked[2]],
            'top1_prob': float(probs[i, ranked[0]]),
            'top2_prob': float(probs[i, ranked[1]]),
            'top3_prob': float(probs[i, ranked[2]]),
        })

    for cls in per_panel_results:
        r = per_panel_results[cls]
        r['accuracy'] = r['correct'] / r['total'] if r['total'] > 0 else 0.0

    accuracy = correct / n if n > 0 else 0.0

    return {
        'accuracy': accuracy,
        'correct': correct,
        'total': n,
        'per_class': per_panel_results,
        'detailed_results': detailed_results,
    }


def evaluate_case_level_panels(model, test_loader, master_df, device, check_top3=False):
    """
    Evaluate case-level panel accuracy.
    Same pattern as evaluate_case_level_topk in generate_topk_accuracy.py.
    """
    print("  Collecting slide-level features for case aggregation...")

    slide_features_dict = {}
    slide_labels_dict = {}

    model.eval()
    test_dataset = test_loader.dataset

    with torch.no_grad():
        for idx in range(len(test_dataset)):
            features, label = test_dataset[idx]
            h5_file = test_dataset.h5_files[idx]
            slide_name = os.path.basename(h5_file).replace('.h5', '.svs')
            slide_features_dict[slide_name] = features
            slide_labels_dict[slide_name] = label

    print(f"  Collected features for {len(slide_features_dict)} test slides")

    if 'case_id' not in master_df.columns:
        print("  Warning: No case_id column. Each slide treated as separate case.")
        case_data = {
            slide_name: {
                'features': [slide_features_dict[slide_name]],
                'label': slide_labels_dict[slide_name]
            }
            for slide_name in slide_features_dict.keys()
        }
    else:
        print("  Grouping slides by case_id...")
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

    print(f"  Found {len(case_data)} unique cases in test set")

    predictor = CaseLevelPredictor(model, device)

    case_probs = []
    case_labels = []

    for case_id, data in case_data.items():
        result = predictor.predict_case(
            data['features'],
            aggregation_method='simple_average'
        )
        case_probs.append(result['case_prediction'])
        case_labels.append(data['label'])

    case_probs = np.array(case_probs)
    case_labels = np.array(case_labels)

    panel_results = compute_panel_accuracy(case_labels, case_probs, check_top3=check_top3)

    return panel_results


def main():
    parser = argparse.ArgumentParser(description='Generate panel-level predictions')
    parser.add_argument('--model_dir', type=str, required=True,
                       help='Directory containing seed subdirectories with models')
    parser.add_argument('--h5_directory', type=str, required=True,
                       help='Path to H5 feature files')
    parser.add_argument('--master_df_path', type=str, required=True,
                       help='Path to master DataFrame CSV')
    parser.add_argument('--output_dir', type=str, default='./panel_predictions',
                       help='Output directory for panel prediction data')
    parser.add_argument('--gpu_device', type=int, default=0,
                       help='GPU device ID')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--min_patches', type=int, default=50)
    parser.add_argument('--max_patches', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=None,
                       help='Process only this specific seed')
    parser.add_argument('--aggregate_only', action='store_true',
                       help='Only aggregate existing seed results (skip inference)')

    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu_device}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    model_dir = Path(args.model_dir)
    all_seed_dirs = sorted([d for d in model_dir.iterdir() if d.is_dir() and d.name.startswith('seed_')])
    seed_dirs = []
    for d in all_seed_dirs:
        if (d / 'results.json').exists() and (d / 'best_model.pt').exists():
            seed_dirs.append(d)
        else:
            print(f"  Skipping {d.name}: incomplete")

    print(f"Found {len(seed_dirs)} completed seed directories (out of {len(all_seed_dirs)} total)")

    if len(seed_dirs) == 0 and not args.aggregate_only:
        print("Error: No completed seed directories found!")
        return 1

    print(f"\nLoading master DataFrame from: {args.master_df_path}")
    master_df = pd.read_csv(args.master_df_path)
    print(f"  Loaded {len(master_df)} samples")

    print(f"\nDetecting feature dimension from: {args.h5_directory}")
    input_dim = detect_feature_dim(args.h5_directory)
    print(f"  Detected input dimension: {input_dim}")

    if args.seed is not None:
        seed_dirs = [d for d in seed_dirs if d.name == f'seed_{args.seed}']
        if len(seed_dirs) == 0:
            print(f"Error: seed_{args.seed} not found!")
            return 1
        print(f"\nProcessing only seed_{args.seed}")

    if args.aggregate_only:
        print("\n--aggregate_only specified, skipping inference...")
        seed_dirs = []

    all_results = []

    for seed_dir in seed_dirs:
        model_path = seed_dir / 'best_model.pt'
        results_path = seed_dir / 'results.json'

        print(f"\n{'='*60}")
        print(f"Processing {seed_dir.name}...")
        print(f"{'='*60}")

        seed_num = int(seed_dir.name.split('_')[1])

        with open(results_path, 'r') as f:
            seed_results = json.load(f)
        seed_args = seed_results.get('args', {})

        random_state = seed_args.get('random_state', seed_num)
        set_seed(random_state)

        print(f"  Creating dataloaders with random_state={random_state}...")
        train_loader, val_loader, test_loader, _ = create_patient_level_dataloaders(
            h5_directory=args.h5_directory,
            master_df=master_df,
            train_batch_size=args.batch_size,
            val_batch_size=1,
            test_batch_size=1,
            num_workers=4,
            val_split=seed_args.get('val_split', 0.15),
            test_split=seed_args.get('test_split', 0.15),
            random_state=random_state,
            stratify_by_slide_distribution=True,
            max_iterations=100,
            min_patches=args.min_patches,
            max_patches=args.max_patches,
            random_sampling=True,
            use_bag_size_stratification=not seed_args.get('disable_bag_stratification', False),
            num_bins=seed_args.get('stratification_bins', 5)
        )

        if test_loader is None or len(test_loader.dataset) == 0:
            print(f"  Skipping {seed_dir.name}: no test set (test_split may be 0)")
            continue

        print(f"  Test set size: {len(test_loader.dataset)}")

        model = load_model(model_path, input_dim, NUM_CLASSES, device, seed_args)

        print("\n  --- Slide-level panel predictions ---")
        y_proba, y_true = run_inference(model, test_loader, device)

        slide_panel_top2 = compute_panel_accuracy(y_true, y_proba, check_top3=False)
        slide_panel_top3 = compute_panel_accuracy(y_true, y_proba, check_top3=True)

        print(f"  Slide panel accuracy (FL check top-2): {slide_panel_top2['accuracy']*100:.1f}%")
        print(f"  Slide panel accuracy (FL check top-3): {slide_panel_top3['accuracy']*100:.1f}%")

        print(f"\n  Per-class breakdown (top-2 variant):")
        for cls in CLASS_NAMES:
            if cls in slide_panel_top2['per_class']:
                r = slide_panel_top2['per_class'][cls]
                note = " (Panel 1 or 2 accepted)" if cls == 'FL' else ""
                print(f"    {cls:>6}: {r['correct']}/{r['total']} = {r['accuracy']*100:.1f}%{note}")

        print("\n  --- Case-level panel predictions ---")
        case_panel_top2 = evaluate_case_level_panels(model, test_loader, master_df, device, check_top3=False)
        case_panel_top3 = evaluate_case_level_panels(model, test_loader, master_df, device, check_top3=True)

        print(f"  Case panel accuracy (FL check top-2): {case_panel_top2['accuracy']*100:.1f}%")
        print(f"  Case panel accuracy (FL check top-3): {case_panel_top3['accuracy']*100:.1f}%")

        print(f"\n  Per-class breakdown (top-2 variant):")
        for cls in CLASS_NAMES:
            if cls in case_panel_top2['per_class']:
                r = case_panel_top2['per_class'][cls]
                note = " (Panel 1 or 2 accepted)" if cls == 'FL' else ""
                print(f"    {cls:>6}: {r['correct']}/{r['total']} = {r['accuracy']*100:.1f}%{note}")

        slide_top1 = calculate_topk_accuracy(y_true, y_proba, k=1)
        slide_top2_acc = calculate_topk_accuracy(y_true, y_proba, k=2)
        slide_top3_acc = calculate_topk_accuracy(y_true, y_proba, k=3)

        print(f"\n  Reference - Slide top-k accuracy:")
        print(f"    Top-1: {slide_top1*100:.1f}%, Top-2: {slide_top2_acc*100:.1f}%, Top-3: {slide_top3_acc*100:.1f}%")

        seed_result = {
            'seed': seed_dir.name,
            'slide_level': {
                'panel_accuracy_top2': slide_panel_top2['accuracy'],
                'panel_accuracy_top3': slide_panel_top3['accuracy'],
                'num_slides': slide_panel_top2['total'],
                'per_class_top2': {cls: slide_panel_top2['per_class'].get(cls, {}) for cls in CLASS_NAMES},
                'per_class_top3': {cls: slide_panel_top3['per_class'].get(cls, {}) for cls in CLASS_NAMES},
                'topk_reference': {
                    'top_1': slide_top1,
                    'top_2': slide_top2_acc,
                    'top_3': slide_top3_acc,
                },
            },
            'case_level': {
                'panel_accuracy_top2': case_panel_top2['accuracy'],
                'panel_accuracy_top3': case_panel_top3['accuracy'],
                'num_cases': case_panel_top2['total'],
                'per_class_top2': {cls: case_panel_top2['per_class'].get(cls, {}) for cls in CLASS_NAMES},
                'per_class_top3': {cls: case_panel_top3['per_class'].get(cls, {}) for cls in CLASS_NAMES},
            },
        }

        all_results.append(seed_result)

        seed_output = os.path.join(args.output_dir, f"panel_data_{seed_dir.name}.json")
        detailed_seed_result = dict(seed_result)
        detailed_seed_result['slide_level']['detailed_results'] = slide_panel_top2['detailed_results']
        detailed_seed_result['case_level']['detailed_results'] = case_panel_top2['detailed_results']
        with open(seed_output, 'w') as f:
            json.dump(detailed_seed_result, f, indent=2)
        print(f"\n  Saved to: {seed_output}")

    if args.seed is not None:
        print(f"\nSingle seed mode complete. Run with --aggregate_only to combine all seeds.")
        return 0

    print(f"\n{'='*60}")
    print("Aggregating panel accuracy across seeds...")
    print(f"{'='*60}")

    if len(all_results) == 0:
        print("Loading panel data from saved files...")
        json_files = sorted(Path(args.output_dir).glob("panel_data_seed_*.json"))
        if len(json_files) == 0:
            print("Error: No saved panel data files found!")
            return 1
        for json_file in json_files:
            with open(json_file, 'r') as f:
                all_results.append(json.load(f))
            print(f"  Loaded {json_file.name}")

    n_seeds = len(all_results)

    def aggregate_metric(results, path_fn):
        values = [path_fn(r) for r in results]
        return {
            'mean': float(np.mean(values)),
            'std': float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            'values': values,
        }

    aggregated = {
        'n_seeds': n_seeds,
        'panel_definitions': {
            'Panel 1': ['FL', 'DLBCL', 'BL'],
            'Panel 2': ['MZL', 'MCL', 'CLL'],
            'individual': ['AITL', 'ALCL', 'CHL', 'PCN'],
        },
        'fl_note': 'FL accuracy accepts Panel 1 or Panel 2 as correct',
        'slide_level': {
            'panel_accuracy_top2': aggregate_metric(all_results, lambda r: r['slide_level']['panel_accuracy_top2']),
            'panel_accuracy_top3': aggregate_metric(all_results, lambda r: r['slide_level']['panel_accuracy_top3']),
        },
        'case_level': {
            'panel_accuracy_top2': aggregate_metric(all_results, lambda r: r['case_level']['panel_accuracy_top2']),
            'panel_accuracy_top3': aggregate_metric(all_results, lambda r: r['case_level']['panel_accuracy_top3']),
        },
    }

    for level in ['slide_level', 'case_level']:
        aggregated[level]['per_class_top2'] = {}
        aggregated[level]['per_class_top3'] = {}
        for cls in CLASS_NAMES:
            for variant in ['top2', 'top3']:
                key = f'per_class_{variant}'
                accs = []
                for r in all_results:
                    cls_data = r[level][key].get(cls, {})
                    if cls_data and cls_data.get('total', 0) > 0:
                        accs.append(cls_data['accuracy'])
                if accs:
                    aggregated[level][key][cls] = {
                        'mean': float(np.mean(accs)),
                        'std': float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                        'n_seeds_with_data': len(accs),
                    }

    print(f"\n{'='*60}")
    print(f"AGGREGATED PANEL RESULTS (n={n_seeds} seeds)")
    print(f"{'='*60}")

    for level_name, level_key in [('Slide-level', 'slide_level'), ('Case-level', 'case_level')]:
        level = aggregated[level_key]
        print(f"\n{level_name}:")
        t2 = level['panel_accuracy_top2']
        t3 = level['panel_accuracy_top3']
        print(f"  Panel accuracy (FL check top-2): {t2['mean']*100:.1f}% +/- {t2['std']*100:.1f}%")
        print(f"  Panel accuracy (FL check top-3): {t3['mean']*100:.1f}% +/- {t3['std']*100:.1f}%")

        print(f"\n  Per-class (top-2 variant):")
        for cls in CLASS_NAMES:
            if cls in level['per_class_top2']:
                r = level['per_class_top2'][cls]
                note = " *" if cls == 'FL' else ""
                print(f"    {cls:>6}: {r['mean']*100:.1f}% +/- {r['std']*100:.1f}%{note}")

    print(f"\n  * FL: Panel 1 or Panel 2 both accepted as correct")

    agg_output = os.path.join(args.output_dir, "panel_predictions_aggregated.json")
    with open(agg_output, 'w') as f:
        json.dump(aggregated, f, indent=2)
    print(f"\nSaved aggregated panel data to: {agg_output}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
