
import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Optional, Dict, List, Any
from .mil_augmentation import (
    MILAugmentation, Compose, PatchSubsampling,
    FeatureNoise, BagMixing, get_default_augmentations
)


class AugmentedMILDataset(Dataset):
    """
    Dataset wrapper that applies augmentations to MIL bags.

    This wrapper can be used with any existing dataset that returns
    (features, label) tuples.
    """

    def __init__(self,
                 base_dataset: Dataset,
                 augmentations: Optional[MILAugmentation] = None,
                 training: bool = True,
                 enable_bag_mixing: bool = False,
                 mix_within_batch: bool = True):
        """
        Initialize augmented dataset.

        Args:
            base_dataset: The underlying dataset to wrap
            augmentations: Augmentation pipeline to apply (None for defaults)
            training: Whether in training mode (no augmentation if False)
            enable_bag_mixing: Whether to enable bag mixing augmentation
            mix_within_batch: If True, mix bags within same batch; else use cache
        """
        self.base_dataset = base_dataset
        self.training = training
        self.enable_bag_mixing = enable_bag_mixing
        self.mix_within_batch = mix_within_batch

        if augmentations is None and training:
            self.augmentations = get_default_augmentations(training=True)
        else:
            self.augmentations = augmentations

        self.mixing_cache = {} if enable_bag_mixing and not mix_within_batch else None

        self.label_dict = getattr(base_dataset, 'label_dict', None)
        self.class_names = getattr(base_dataset, 'class_names', None)

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        """
        Get an augmented item.

        Returns:
            Tuple of (augmented_features, label)
        """
        features, label = self.base_dataset[idx]

        if not self.training or self.augmentations is None:
            return features, label

        features, label = self.augmentations(features, label)

        return features, label

    def set_training(self, training: bool):
        """Toggle training mode."""
        self.training = training

    def update_augmentation_params(self, **kwargs):
        """
        Update augmentation parameters dynamically.

        Example:
            dataset.update_augmentation_params(subsample_ratio=0.7, noise_std=0.15)
        """
        if not isinstance(self.augmentations, Compose):
            return

        for aug in self.augmentations.augmentations:
            for key, value in kwargs.items():
                if hasattr(aug, key):
                    setattr(aug, key, value)


class BagMixingCollator:
    """
    Custom collate function that handles bag mixing within batches.

    This collator enables bag mixing augmentation by pairing bags
    within the same batch that have the same label.
    """

    def __init__(self,
                 mix_prob: float = 0.2,
                 mix_alpha: float = 0.4,
                 mix_strategy: str = 'beta'):
        """
        Initialize collator.

        Args:
            mix_prob: Probability of mixing each bag
            mix_alpha: Alpha parameter for mixing
            mix_strategy: 'beta' or 'fixed' mixing strategy
        """
        self.bag_mixer = BagMixing(
            mix_alpha=mix_alpha,
            mix_strategy=mix_strategy,
            p=mix_prob,
            enabled=True
        )

    def __call__(self, batch: List[tuple]) -> tuple:
        """
        Collate batch with potential bag mixing.

        Args:
            batch: List of (features, label) tuples

        Returns:
            Tuple of (stacked_features, stacked_labels)
        """
        features_list = []
        labels_list = []

        label_groups = {}
        for i, (features, label) in enumerate(batch):
            label = label.item() if torch.is_tensor(label) else label
            if label not in label_groups:
                label_groups[label] = []
            label_groups[label].append(i)

        for i, (features, label) in enumerate(batch):
            label_val = label.item() if torch.is_tensor(label) else label

            if len(label_groups[label_val]) > 1 and np.random.random() < self.bag_mixer.p:
                partners = [j for j in label_groups[label_val] if j != i]
                if partners:
                    partner_idx = np.random.choice(partners)
                    partner_features, _ = batch[partner_idx]

                    self.bag_mixer.set_partner(partner_features, label_val)

                    features, _ = self.bag_mixer(features, label_val)

            features_list.append(features)
            labels_list.append(label)

        if features_list:
            max_features_in_batch = max(features.shape[0] for features in features_list)

            padded_features = []
            for features in features_list:
                import torch.nn.functional as F
                padded = F.pad(features, (0, 0, 0, max_features_in_batch - features.shape[0]))
                padded_features.append(padded)

            features_batch = torch.stack(padded_features)
        else:
            features_batch = torch.empty(0)

        return features_batch, torch.tensor(labels_list)


def create_augmented_dataloader(base_dataset: Dataset,
                               batch_size: int = 32,
                               shuffle: bool = True,
                               num_workers: int = 4,
                               training: bool = True,
                               augmentation_config: Optional[Dict[str, Any]] = None,
                               enable_bag_mixing: bool = False) -> torch.utils.data.DataLoader:
    """
    Create a DataLoader with augmentation support.

    Args:
        base_dataset: The underlying dataset
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of worker processes
        training: Whether in training mode
        augmentation_config: Configuration for augmentations
        enable_bag_mixing: Whether to enable bag mixing

    Returns:
        DataLoader with augmentation support
    """
    if augmentation_config is None:
        augmentation_config = {
            'subsample_ratio': 0.8,
            'noise_std': 0.1,
            'mix_alpha': 0.4
        }

    augmentations = Compose([
        PatchSubsampling(
            subsample_ratio=augmentation_config.get('subsample_ratio', 0.8),
            min_patches=augmentation_config.get('min_patches', 10),
            p=augmentation_config.get('subsample_p', 0.5),
            enabled=training
        ),
        FeatureNoise(
            noise_std=augmentation_config.get('noise_std', 0.1),
            noise_type=augmentation_config.get('noise_type', 'gaussian'),
            relative_to_std=augmentation_config.get('relative_noise', True),
            p=augmentation_config.get('noise_p', 0.3),
            enabled=training
        ),
    ])

    augmented_dataset = AugmentedMILDataset(
        base_dataset=base_dataset,
        augmentations=augmentations,
        training=training,
        enable_bag_mixing=enable_bag_mixing
    )

    if enable_bag_mixing and training:
        collate_fn = BagMixingCollator(
            mix_prob=augmentation_config.get('mix_prob', 0.2),
            mix_alpha=augmentation_config.get('mix_alpha', 0.4),
            mix_strategy=augmentation_config.get('mix_strategy', 'beta')
        )
    else:
        from .feature_dataset_phase_2 import collate_fn

    dataloader = torch.utils.data.DataLoader(
        augmented_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn
    )

    return dataloader


def add_augmentation_to_existing_dataset(dataset, training=True, config=None):
    """
    Add augmentation to an existing dataset.

    This is a convenience function for easy integration.

    Args:
        dataset: Existing FeatureDataset
        training: Whether in training mode
        config: Augmentation configuration dict

    Returns:
        Augmented dataset
    """
    if config is None:
        config = {
            'enable_augmentation': True,
            'subsample_ratio': 0.8,
            'subsample_p': 0.5,
            'noise_std': 0.1,
            'noise_p': 0.3,
            'min_patches': 10
        }

    if not config.get('enable_augmentation', False) or not training:
        return dataset

    augmentations = Compose([
        PatchSubsampling(
            subsample_ratio=config.get('subsample_ratio', 0.8),
            min_patches=config.get('min_patches', 10),
            p=config.get('subsample_p', 0.5)
        ),
        FeatureNoise(
            noise_std=config.get('noise_std', 0.1),
            noise_type=config.get('noise_type', 'gaussian'),
            relative_to_std=config.get('relative_noise', True),
            p=config.get('noise_p', 0.3)
        )
    ])

    return AugmentedMILDataset(
        base_dataset=dataset,
        augmentations=augmentations,
        training=training
    )


if __name__ == '__main__':
    print("Testing augmented dataset wrapper...")

    class MockDataset(Dataset):
        def __init__(self, n_samples=100, n_patches=50, feature_dim=512):
            self.n_samples = n_samples
            self.n_patches = n_patches
            self.feature_dim = feature_dim

        def __len__(self):
            return self.n_samples

        def __getitem__(self, idx):
            features = torch.randn(self.n_patches, self.feature_dim)
            label = idx % 3
            return features, label

    base_dataset = MockDataset(n_samples=10)

    augmented_dataset = AugmentedMILDataset(
        base_dataset=base_dataset,
        training=True
    )

    print("\nTesting augmented dataset:")
    for i in range(3):
        features, label = augmented_dataset[i]
        print(f"Sample {i}: features shape = {features.shape}, label = {label}")

    print("\nTesting with DataLoader:")
    dataloader = create_augmented_dataloader(
        base_dataset,
        batch_size=4,
        training=True,
        enable_bag_mixing=True
    )

    for batch_idx, (features_batch, labels_batch) in enumerate(dataloader):
        if batch_idx == 0:
            print(f"Batch {batch_idx}:")
            print(f"  Features: {len(features_batch)} bags")
            print(f"  Labels shape: {labels_batch.shape}")
            print(f"  Bag sizes: {[f.shape[0] for f in features_batch]}")
        if batch_idx >= 2:
            break

    print("\n✅ Augmented dataset wrapper working correctly!")
