
import random
import numpy as np
import torch
import os
import h5py


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def detect_feature_dim(h5_directory, verbose=True):
    """
    Auto-detect feature dimension from H5 files.

    This allows the model to work with any foundation model (UNI, CONCH, CTransPath, etc.)
    without manually specifying the feature dimension.

    Args:
        h5_directory (str): Directory containing H5 feature files
        verbose (bool): Whether to print detection info

    Returns:
        int: Detected feature dimension

    Raises:
        ValueError: If no H5 files found or feature dimension cannot be detected
    """
    h5_files = [f for f in os.listdir(h5_directory) if f.endswith('.h5')]

    if not h5_files:
        raise ValueError(f"No .h5 files found in {h5_directory}")

    sample_file = os.path.join(h5_directory, h5_files[0])

    try:
        with h5py.File(sample_file, 'r') as f:
            if 'features' in f:
                feature_dim = f['features'].shape[1]
            elif 'coords' in f and 'features' in f.keys():
                feature_dim = f['features'].shape[1]
            else:
                for key in f.keys():
                    if len(f[key].shape) == 2:
                        feature_dim = f[key].shape[1]
                        break
                else:
                    raise ValueError(f"Could not find feature dataset in {sample_file}")

        if verbose:
            print(f"✓ Auto-detected feature dimension: {feature_dim} (from {h5_files[0]})")

            model_info = {
                512: "CONCH",
                768: "CTransPath, Phikon",
                1024: "UNI",
                2048: "ResNet-50",
                2560: "Virchow"
            }
            if feature_dim in model_info:
                print(f"  → This matches: {model_info[feature_dim]}")

        return feature_dim

    except Exception as e:
        raise ValueError(f"Error reading {sample_file}: {str(e)}")

