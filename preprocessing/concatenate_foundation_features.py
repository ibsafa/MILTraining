"""Concatenates the patch features of two foundation models into one feature file per slide."""
import os
import sys
import argparse
import h5py
import numpy as np
import json
import yaml
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
from datetime import datetime

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def detect_feature_dim_single(h5_file_path):
    """
    Detect feature dimension from a single H5 file.

    Args:
        h5_file_path: Path to H5 file

    Returns:
        Feature dimension (int)
    """
    with h5py.File(h5_file_path, 'r') as f:
        features = f['features'][:]
        return features.shape[1]


def scan_h5_directory(h5_dir):
    """
    Scan H5 directory and build slide name to file path mapping.

    Args:
        h5_dir: Directory containing H5 files

    Returns:
        dict: {slide_name: h5_file_path}
    """
    h5_files = {}
    h5_dir = Path(h5_dir)

    for h5_file in h5_dir.glob('*.h5'):
        slide_name = h5_file.stem
        if slide_name.endswith('.svs'):
            slide_name = slide_name[:-4]

        h5_files[slide_name] = str(h5_file)

    return h5_files


def validate_slide_correspondence(model_configs):
    """
    Validate that slides exist across all foundation model directories.

    Args:
        model_configs: List of dicts with 'name' and 'h5_files' keys

    Returns:
        dict: {
            'common_slides': set of slides present in ALL models,
            'missing_per_model': dict of slides missing per model,
            'total_per_model': dict of total slides per model
        }
    """
    slide_sets = {cfg['name']: set(cfg['h5_files'].keys()) for cfg in model_configs}

    common_slides = set.intersection(*slide_sets.values())

    all_slides = set.union(*slide_sets.values())
    missing_per_model = {}

    for model_name, slides in slide_sets.items():
        missing_per_model[model_name] = all_slides - slides

    total_per_model = {name: len(slides) for name, slides in slide_sets.items()}

    return {
        'common_slides': common_slides,
        'missing_per_model': missing_per_model,
        'total_per_model': total_per_model,
        'all_slides': all_slides
    }


def validate_patch_counts(slide_name, h5_paths, model_names):
    """
    Validate that patch counts match across all H5 files for a slide.

    Args:
        slide_name: Name of the slide
        h5_paths: List of H5 file paths
        model_names: List of model names (for error reporting)

    Returns:
        tuple: (is_valid, patch_count, error_message)
    """
    patch_counts = []

    for h5_path, model_name in zip(h5_paths, model_names):
        with h5py.File(h5_path, 'r') as f:
            patch_count = f['features'].shape[0]
            patch_counts.append((model_name, patch_count))

    unique_counts = set(count for _, count in patch_counts)

    if len(unique_counts) == 1:
        return True, patch_counts[0][1], None
    else:
        error_msg = f"Patch count mismatch for {slide_name}: "
        error_msg += ", ".join([f"{name}={count}" for name, count in patch_counts])
        return False, None, error_msg


def concatenate_features(slide_name, h5_paths, model_names):
    """
    Load and concatenate features from multiple H5 files.

    Args:
        slide_name: Name of the slide
        h5_paths: List of H5 file paths
        model_names: List of model names

    Returns:
        tuple: (concatenated_features, feature_dims, success, error_message)
    """
    is_valid, patch_count, error_msg = validate_patch_counts(slide_name, h5_paths, model_names)

    if not is_valid:
        return None, None, False, error_msg

    feature_tensors = []
    feature_dims = []

    for h5_path, model_name in zip(h5_paths, model_names):
        with h5py.File(h5_path, 'r') as f:
            features = f['features'][:]
            feature_tensors.append(features)
            feature_dims.append(features.shape[1])

    concatenated = np.concatenate(feature_tensors, axis=1)

    return concatenated, feature_dims, True, None


def save_concatenated_features(output_path, features):
    """
    Save concatenated features to H5 file.

    Args:
        output_path: Path to output H5 file
        features: Numpy array of concatenated features
    """
    with h5py.File(output_path, 'w') as f:
        f.create_dataset('features', data=features, compression='gzip', compression_opts=4)


def generate_validation_report(validation_results, output_dir):
    """
    Generate comprehensive validation report.

    Args:
        validation_results: Dict with validation statistics
        output_dir: Directory to save report
    """
    report_path = os.path.join(output_dir, 'validation_report.txt')

    with open(report_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("MULTI-FOUNDATION MODEL FEATURE CONCATENATION REPORT\n")
        f.write("="*80 + "\n\n")

        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("Foundation Models Combined:\n")
        f.write("-" * 40 + "\n")
        for i, model_info in enumerate(validation_results['model_configs'], 1):
            f.write(f"{i}. {model_info['name']}\n")
            f.write(f"   Directory: {model_info['h5_directory']}\n")
            f.write(f"   Feature Dim: {model_info['feature_dim']}D\n")
            f.write(f"   Total Slides: {model_info['total_slides']}\n\n")

        f.write(f"Total Concatenated Dimension: {validation_results['total_feature_dim']}D\n\n")

        f.write("Slide Coverage Analysis:\n")
        f.write("-" * 40 + "\n")
        f.write(f"Common slides (present in ALL models): {validation_results['num_common_slides']}\n")
        f.write(f"Total unique slides (across all models): {validation_results['num_all_slides']}\n")
        f.write(f"Coverage: {validation_results['coverage_percent']:.2f}%\n\n")

        if validation_results['missing_slides']:
            f.write("Missing Slides Per Model:\n")
            f.write("-" * 40 + "\n")
            for model_name, missing_slides in validation_results['missing_slides'].items():
                if missing_slides:
                    f.write(f"{model_name}: {len(missing_slides)} missing\n")
                    if len(missing_slides) <= 10:
                        for slide in sorted(missing_slides):
                            f.write(f"  - {slide}\n")
                    else:
                        for slide in sorted(list(missing_slides)[:10]):
                            f.write(f"  - {slide}\n")
                        f.write(f"  ... and {len(missing_slides) - 10} more\n")
                    f.write("\n")

        f.write("Processing Results:\n")
        f.write("-" * 40 + "\n")
        f.write(f"Successfully processed: {validation_results['num_processed']}\n")
        f.write(f"Failed (patch mismatch): {validation_results['num_failed']}\n")
        f.write(f"Skipped (missing in some models): {validation_results['num_skipped']}\n\n")

        if validation_results['errors']:
            f.write("Errors Encountered:\n")
            f.write("-" * 40 + "\n")
            for error in validation_results['errors'][:20]:
                f.write(f"  - {error}\n")
            if len(validation_results['errors']) > 20:
                f.write(f"  ... and {len(validation_results['errors']) - 20} more errors\n")
            f.write("\n")

        f.write("="*80 + "\n")
        f.write("Report saved to: " + report_path + "\n")
        f.write("="*80 + "\n")

    return report_path


def save_metadata(model_configs, total_dim, output_dir, validation_results):
    """
    Save metadata about concatenation.

    Args:
        model_configs: List of model configuration dicts
        total_dim: Total concatenated dimension
        output_dir: Output directory
        validation_results: Validation statistics
    """
    metadata = {
        'concatenation_timestamp': datetime.now().isoformat(),
        'foundation_models': [
            {
                'name': cfg['name'],
                'h5_directory': cfg['h5_directory'],
                'feature_dim': cfg['feature_dim'],
                'total_slides': cfg['total_slides']
            }
            for cfg in model_configs
        ],
        'concatenation_order': [cfg['name'] for cfg in model_configs],
        'total_feature_dim': total_dim,
        'individual_dims': [cfg['feature_dim'] for cfg in model_configs],
        'num_slides_processed': validation_results['num_processed'],
        'num_slides_failed': validation_results['num_failed'],
        'num_slides_skipped': validation_results['num_skipped'],
        'coverage_percent': validation_results['coverage_percent']
    }

    metadata_path = os.path.join(output_dir, 'metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    return metadata_path


def load_config_file(config_path):
    """
    Load model configuration from YAML file.

    Args:
        config_path: Path to YAML config file

    Returns:
        List of model config dicts
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return config['foundation_models']


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Concatenate features from multiple foundation models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument('--config', type=str, default=None,
                       help='Path to YAML config file specifying foundation models')

    parser.add_argument('--h5_dirs', nargs='+', type=str, default=None,
                       help='List of H5 directories (one per foundation model)')
    parser.add_argument('--model_names', nargs='+', type=str, default=None,
                       help='List of model names (same order as --h5_dirs)')
    parser.add_argument('--expected_dims', nargs='+', type=int, default=None,
                       help='Expected feature dimensions (optional, for validation)')

    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for concatenated H5 files')

    parser.add_argument('--skip_mismatched', action='store_true',
                       help='Skip slides with patch count mismatches instead of failing')
    parser.add_argument('--require_all_slides', action='store_true',
                       help='Fail if not all slides are present in all models')

    return parser.parse_args()


def main():
    """Main preprocessing function."""
    args = parse_arguments()

    print("="*80)
    print("MULTI-FOUNDATION MODEL FEATURE CONCATENATION")
    print("="*80)

    if args.config:
        print(f"\nLoading configuration from: {args.config}")
        model_configs = load_config_file(args.config)
    elif args.h5_dirs and args.model_names:
        if len(args.h5_dirs) != len(args.model_names):
            raise ValueError("Number of --h5_dirs must match --model_names")

        model_configs = []
        for i, (h5_dir, model_name) in enumerate(zip(args.h5_dirs, args.model_names)):
            config = {
                'name': model_name,
                'h5_directory': h5_dir
            }
            if args.expected_dims and i < len(args.expected_dims):
                config['expected_dim'] = args.expected_dims[i]
            model_configs.append(config)
    else:
        raise ValueError("Must provide either --config or both --h5_dirs and --model_names")

    if len(model_configs) < 2:
        raise ValueError("Must specify at least 2 foundation models for concatenation")

    print(f"\nFoundation models to concatenate: {len(model_configs)}")
    for i, cfg in enumerate(model_configs, 1):
        print(f"  {i}. {cfg['name']}: {cfg['h5_directory']}")

    print("\nScanning H5 directories...")
    for cfg in model_configs:
        h5_files = scan_h5_directory(cfg['h5_directory'])
        cfg['h5_files'] = h5_files
        cfg['total_slides'] = len(h5_files)

        if h5_files:
            first_file = next(iter(h5_files.values()))
            cfg['feature_dim'] = detect_feature_dim_single(first_file)

            if 'expected_dim' in cfg and cfg['feature_dim'] != cfg['expected_dim']:
                print(f"  WARNING: {cfg['name']} dimension mismatch!")
                print(f"    Expected: {cfg['expected_dim']}, Found: {cfg['feature_dim']}")
        else:
            raise ValueError(f"No H5 files found in {cfg['h5_directory']}")

        print(f"  {cfg['name']}: {cfg['total_slides']} slides, {cfg['feature_dim']}D")

    total_feature_dim = sum(cfg['feature_dim'] for cfg in model_configs)
    print(f"\nTotal concatenated dimension: {total_feature_dim}D")
    breakdown = ' + '.join(str(cfg['feature_dim']) + 'D (' + cfg['name'] + ')' for cfg in model_configs)
    print(f"  Breakdown: {breakdown}")

    print("\nValidating slide correspondence...")
    correspondence = validate_slide_correspondence(model_configs)

    num_common = len(correspondence['common_slides'])
    num_all = len(correspondence['all_slides'])
    coverage_percent = (num_common / num_all * 100) if num_all > 0 else 0

    print(f"  Common slides (in ALL models): {num_common}")
    print(f"  Total unique slides: {num_all}")
    print(f"  Coverage: {coverage_percent:.2f}%")

    if correspondence['missing_per_model']:
        print("\n  Missing slides per model:")
        for model_name, missing in correspondence['missing_per_model'].items():
            if missing:
                print(f"    {model_name}: {len(missing)} missing")

    if args.require_all_slides and num_common < num_all:
        raise ValueError(f"Not all slides present in all models. Use --skip_mismatched to proceed.")

    output_h5_dir = os.path.join(args.output_dir, 'concatenated_h5')
    os.makedirs(output_h5_dir, exist_ok=True)
    print(f"\nOutput directory: {output_h5_dir}")

    print(f"\nProcessing {num_common} common slides...")

    processed = 0
    failed = 0
    skipped = 0
    errors = []

    for slide_name in tqdm(sorted(correspondence['common_slides']), desc="Concatenating features"):
        h5_paths = [cfg['h5_files'][slide_name] for cfg in model_configs]
        model_names = [cfg['name'] for cfg in model_configs]

        concatenated, feature_dims, success, error_msg = concatenate_features(
            slide_name, h5_paths, model_names
        )

        if success:
            output_path = os.path.join(output_h5_dir, f"{slide_name}.h5")
            save_concatenated_features(output_path, concatenated)
            processed += 1
        else:
            if args.skip_mismatched:
                skipped += 1
                errors.append(error_msg)
            else:
                failed += 1
                errors.append(error_msg)
                print(f"\n  ERROR: {error_msg}")

    validation_results = {
        'model_configs': model_configs,
        'total_feature_dim': total_feature_dim,
        'num_common_slides': num_common,
        'num_all_slides': num_all,
        'coverage_percent': coverage_percent,
        'missing_slides': {k: v for k, v in correspondence['missing_per_model'].items()},
        'num_processed': processed,
        'num_failed': failed,
        'num_skipped': skipped,
        'errors': errors
    }

    print("\nSaving metadata...")
    metadata_path = save_metadata(model_configs, total_feature_dim, args.output_dir, validation_results)
    print(f"  Metadata saved to: {metadata_path}")

    print("\nGenerating validation report...")
    report_path = generate_validation_report(validation_results, args.output_dir)
    print(f"  Report saved to: {report_path}")

    print("\n" + "="*80)
    print("CONCATENATION SUMMARY")
    print("="*80)
    print(f"Successfully processed: {processed} slides")
    print(f"Failed (patch mismatch): {failed} slides")
    print(f"Skipped (missing in some models): {skipped} slides")
    print(f"Total output dimension: {total_feature_dim}D")
    print(f"\nConcatenated H5 files saved to: {output_h5_dir}")
    print("="*80)

    if failed > 0 and not args.skip_mismatched:
        print("\nWARNING: Some slides failed due to patch count mismatches.")
        print("Use --skip_mismatched to skip these slides and continue.")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
