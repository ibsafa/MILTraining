
import torch
import torch.nn as nn
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Tuple, List, Dict, Union
import warnings


class MILAugmentation(ABC):
    """Base class for MIL augmentations."""

    def __init__(self, p: float = 1.0, enabled: bool = True):
        """
        Initialize augmentation.

        Args:
            p: Probability of applying this augmentation (0-1)
            enabled: Whether this augmentation is enabled
        """
        self.p = p
        self.enabled = enabled

    @abstractmethod
    def __call__(self, features: torch.Tensor, label: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        """
        Apply augmentation to features.

        Args:
            features: Tensor of shape (n_patches, feature_dim)
            label: Optional class label (for class-aware augmentations)

        Returns:
            Augmented features and label
        """
        pass

    def should_apply(self) -> bool:
        """Determine if augmentation should be applied."""
        return self.enabled and np.random.random() < self.p


class PatchSubsampling(MILAugmentation):
    """
    Randomly subsample patches from a bag.

    This augmentation forces the model to make predictions with incomplete
    information, improving robustness.
    """

    def __init__(self,
                 subsample_ratio: float = 0.8,
                 min_patches: int = 10,
                 max_patches: Optional[int] = None,
                 p: float = 0.5,
                 enabled: bool = True):
        """
        Initialize patch subsampling.

        Args:
            subsample_ratio: Fraction of patches to keep (0-1)
            min_patches: Minimum number of patches to keep
            max_patches: Maximum number of patches to keep (optional)
            p: Probability of applying this augmentation
            enabled: Whether this augmentation is enabled
        """
        super().__init__(p, enabled)

        if not 0 < subsample_ratio <= 1:
            raise ValueError(f"subsample_ratio must be in (0, 1], got {subsample_ratio}")

        self.subsample_ratio = subsample_ratio
        self.min_patches = min_patches
        self.max_patches = max_patches

    def __call__(self, features: torch.Tensor, label: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        """
        Apply patch subsampling.

        Args:
            features: Tensor of shape (n_patches, feature_dim)
            label: Class label (unchanged)

        Returns:
            Subsampled features and original label
        """
        if not self.should_apply():
            return features, label

        n_patches = features.shape[0]

        n_keep = int(n_patches * self.subsample_ratio)
        n_keep = max(n_keep, self.min_patches)

        if self.max_patches is not None:
            n_keep = min(n_keep, self.max_patches)

        if n_keep >= n_patches:
            return features, label

        indices = torch.randperm(n_patches)[:n_keep]
        indices = indices.sort()[0]

        return features[indices], label


class FeatureNoise(MILAugmentation):
    """
    Add noise to feature vectors.

    This augmentation improves model robustness to feature extraction variations.
    """

    def __init__(self,
                 noise_std: float = 0.1,
                 noise_type: str = 'gaussian',
                 relative_to_std: bool = True,
                 per_patch: bool = True,
                 p: float = 0.5,
                 enabled: bool = True):
        """
        Initialize feature noise augmentation.

        Args:
            noise_std: Standard deviation of noise (or scale factor if relative_to_std)
            noise_type: Type of noise ('gaussian', 'uniform', or 'dropout')
            relative_to_std: If True, noise_std is multiplied by feature std
            per_patch: If True, different noise per patch; else same noise for all
            p: Probability of applying this augmentation
            enabled: Whether this augmentation is enabled
        """
        super().__init__(p, enabled)

        if noise_type not in ['gaussian', 'uniform', 'dropout']:
            raise ValueError(f"noise_type must be 'gaussian', 'uniform', or 'dropout', got {noise_type}")

        self.noise_std = noise_std
        self.noise_type = noise_type
        self.relative_to_std = relative_to_std
        self.per_patch = per_patch

    def __call__(self, features: torch.Tensor, label: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        """
        Apply feature noise.

        Args:
            features: Tensor of shape (n_patches, feature_dim)
            label: Class label (unchanged)

        Returns:
            Noisy features and original label
        """
        if not self.should_apply():
            return features, label

        if self.noise_type == 'dropout':
            mask = torch.bernoulli(torch.ones_like(features) * (1 - self.noise_std))
            return features * mask, label

        if self.relative_to_std:
            feature_std = features.std(dim=0, keepdim=True)
            feature_std = torch.where(feature_std > 0, feature_std, torch.ones_like(feature_std))
            noise_scale = self.noise_std * feature_std
        else:
            noise_scale = self.noise_std

        if self.per_patch:
            noise_shape = features.shape
        else:
            noise_shape = (1, features.shape[1])

        if self.noise_type == 'gaussian':
            noise = torch.randn(noise_shape) * noise_scale
        elif self.noise_type == 'uniform':
            noise = (torch.rand(noise_shape) - 0.5) * 2 * noise_scale * np.sqrt(3)
        else:
            raise ValueError(f"Unknown noise type: {self.noise_type}")

        noise = noise.to(features.device).type(features.dtype)

        return features + noise, label


class BagMixing(MILAugmentation):
    """
    Mix patches from two bags of the same class.

    This creates synthetic training examples by combining patches from
    different bags with the same label.
    """

    def __init__(self,
                 mix_alpha: float = 0.4,
                 mix_strategy: str = 'beta',
                 p: float = 0.2,
                 enabled: bool = True):
        """
        Initialize bag mixing augmentation.

        Args:
            mix_alpha: Alpha parameter for Beta distribution (if strategy='beta')
                      or fixed mixing ratio (if strategy='fixed')
            mix_strategy: 'beta' for Beta distribution, 'fixed' for fixed ratio
            p: Probability of applying this augmentation
            enabled: Whether this augmentation is enabled
        """
        super().__init__(p, enabled)

        if mix_strategy not in ['beta', 'fixed']:
            raise ValueError(f"mix_strategy must be 'beta' or 'fixed', got {mix_strategy}")

        self.mix_alpha = mix_alpha
        self.mix_strategy = mix_strategy
        self._partner_features = None
        self._partner_label = None

    def set_partner(self, features: torch.Tensor, label: int):
        """
        Set the partner bag for mixing.

        This should be called with another bag from the same class
        before calling the augmentation.
        """
        self._partner_features = features
        self._partner_label = label

    def __call__(self, features: torch.Tensor, label: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        """
        Apply bag mixing.

        Args:
            features: Tensor of shape (n_patches, feature_dim)
            label: Class label

        Returns:
            Mixed features and original label
        """
        if not self.should_apply():
            return features, label

        if self._partner_features is None:
            warnings.warn("BagMixing: No partner bag set, skipping augmentation")
            return features, label

        if label is not None and self._partner_label != label:
            warnings.warn(f"BagMixing: Partner label {self._partner_label} != current label {label}, skipping")
            return features, label

        if self.mix_strategy == 'beta':
            lam = np.random.beta(self.mix_alpha, self.mix_alpha)
        else:
            lam = self.mix_alpha

        n_patches_1 = features.shape[0]
        n_patches_2 = self._partner_features.shape[0]

        n_keep_1 = int(n_patches_1 * lam)
        n_keep_2 = int(n_patches_2 * (1 - lam))

        n_keep_1 = max(1, n_keep_1)
        n_keep_2 = max(1, n_keep_2)

        indices_1 = torch.randperm(n_patches_1)[:n_keep_1]
        indices_2 = torch.randperm(n_patches_2)[:n_keep_2]

        mixed_features = torch.cat([
            features[indices_1],
            self._partner_features[indices_2]
        ], dim=0)

        shuffle_indices = torch.randperm(mixed_features.shape[0])
        mixed_features = mixed_features[shuffle_indices]

        return mixed_features, label


class AttentionGuidedAugmentation(MILAugmentation):
    """
    Augmentation guided by attention scores from the model.

    This augmentation uses attention scores to make informed decisions about
    which patches to keep/drop.
    """

    def __init__(self,
                 strategy: str = 'drop_low',
                 threshold: float = 0.5,
                 subsample_ratio: float = 0.8,
                 min_patches: int = 10,
                 p: float = 0.3,
                 enabled: bool = True):
        """
        Initialize attention-guided augmentation.

        Args:
            strategy: 'drop_low' to drop low-attention patches,
                     'keep_high' to keep only high-attention patches,
                     'probabilistic' to use attention as sampling probability
            threshold: Attention threshold for 'drop_low' and 'keep_high'
            subsample_ratio: Fraction of patches to keep
            min_patches: Minimum number of patches to keep
            p: Probability of applying this augmentation
            enabled: Whether this augmentation is enabled
        """
        super().__init__(p, enabled)

        if strategy not in ['drop_low', 'keep_high', 'probabilistic']:
            raise ValueError(f"strategy must be 'drop_low', 'keep_high', or 'probabilistic'")

        self.strategy = strategy
        self.threshold = threshold
        self.subsample_ratio = subsample_ratio
        self.min_patches = min_patches
        self._attention_scores = None

    def set_attention_scores(self, scores: torch.Tensor):
        """Set attention scores for the current bag."""
        self._attention_scores = scores

    def __call__(self, features: torch.Tensor, label: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        """
        Apply attention-guided augmentation.

        Args:
            features: Tensor of shape (n_patches, feature_dim)
            label: Class label (unchanged)

        Returns:
            Augmented features and original label
        """
        if not self.should_apply():
            return features, label

        if self._attention_scores is None:
            return PatchSubsampling(self.subsample_ratio, self.min_patches)(features, label)

        n_patches = features.shape[0]
        n_keep = max(int(n_patches * self.subsample_ratio), self.min_patches)

        if n_keep >= n_patches:
            return features, label

        if self.strategy == 'drop_low':
            mask = self._attention_scores > self.threshold
            indices = torch.where(mask)[0]

            if len(indices) < n_keep:
                _, indices = torch.topk(self._attention_scores, n_keep)

        elif self.strategy == 'keep_high':
            _, indices = torch.topk(self._attention_scores, n_keep)

        else:
            probs = self._attention_scores / self._attention_scores.sum()
            indices = torch.multinomial(probs, n_keep, replacement=False)

        indices = indices.sort()[0]
        return features[indices], label


class Compose:
    """Compose multiple augmentations together."""

    def __init__(self, augmentations: List[MILAugmentation]):
        """
        Initialize composition.

        Args:
            augmentations: List of augmentations to apply in sequence
        """
        self.augmentations = augmentations

    def __call__(self, features: torch.Tensor, label: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        """
        Apply all augmentations in sequence.

        Args:
            features: Input features
            label: Class label

        Returns:
            Augmented features and label
        """
        for aug in self.augmentations:
            features, label = aug(features, label)
        return features, label


class RandomChoice:
    """Randomly choose one augmentation from a list."""

    def __init__(self, augmentations: List[MILAugmentation], p: Optional[List[float]] = None):
        """
        Initialize random choice.

        Args:
            augmentations: List of augmentations to choose from
            p: Probabilities for each augmentation (uniform if None)
        """
        self.augmentations = augmentations
        self.p = p

    def __call__(self, features: torch.Tensor, label: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        """
        Apply one randomly chosen augmentation.

        Args:
            features: Input features
            label: Class label

        Returns:
            Augmented features and label
        """
        aug = np.random.choice(self.augmentations, p=self.p)
        return aug(features, label)


class EmbAugmenterAugmentation(MILAugmentation):
    """
    GAN-based embedding space augmentation (EmbAugmenter).

    Uses a pre-trained generator to create augmented embeddings directly
    in the feature space, avoiding expensive pixel-space augmentation.

    Based on: Zaffar et al., "Embedding Space Augmentation for Weakly
    Supervised Learning in Whole-Slide Images" (2022)
    """

    def __init__(self,
                 generator_path: str,
                 feature_dim: int = 1024,
                 architecture: str = 'independent',
                 p: float = 0.5,
                 enabled: bool = True,
                 device: Optional[torch.device] = None):
        """
        Initialize EmbAugmenter augmentation.

        Args:
            generator_path: Path to trained generator checkpoint
            feature_dim: Dimension of patch embeddings
            architecture: 'independent' or 'expressive'
            p: Probability of applying this augmentation
            enabled: Whether this augmentation is enabled
            device: Device for generation (auto-detect if None)
        """
        super().__init__(p, enabled)

        self.feature_dim = feature_dim
        self.architecture = architecture

        from .embedding_augmenter import EmbAugmenterGAN

        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device

        self.gan = EmbAugmenterGAN(
            feature_dim=feature_dim,
            architecture=architecture,
            device=device
        )

        try:
            self.gan.load(generator_path)
            print(f"✅ Loaded EmbAugmenter from {generator_path}")
        except Exception as e:
            warnings.warn(f"Failed to load EmbAugmenter from {generator_path}: {e}")
            self.enabled = False

    def __call__(self, features: torch.Tensor, label: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        """
        Apply EmbAugmenter augmentation.

        Args:
            features: Tensor of shape (n_patches, feature_dim)
            label: Class label (unchanged)

        Returns:
            Augmented features and original label
        """
        if not self.should_apply():
            return features, label

        original_device = features.device
        features = features.to(self.device)

        features_aug = self.gan.generate(features)

        features_aug = features_aug.to(original_device)

        return features_aug, label


class AugmentationScheduler:
    """
    Schedule augmentation strength over training epochs.

    This allows for progressive augmentation strategies.
    """

    def __init__(self,
                 augmentation: MILAugmentation,
                 schedule: str = 'constant',
                 initial_p: float = 0.0,
                 final_p: float = 1.0,
                 warmup_epochs: int = 5,
                 total_epochs: int = 100):
        """
        Initialize scheduler.

        Args:
            augmentation: The augmentation to schedule
            schedule: 'constant', 'linear', 'cosine', or 'step'
            initial_p: Initial probability
            final_p: Final probability
            warmup_epochs: Number of warmup epochs
            total_epochs: Total number of training epochs
        """
        self.augmentation = augmentation
        self.schedule = schedule
        self.initial_p = initial_p
        self.final_p = final_p
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.current_epoch = 0

    def step(self, epoch: Optional[int] = None):
        """Update augmentation probability based on epoch."""
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1

        if self.schedule == 'constant':
            p = self.final_p

        elif self.schedule == 'linear':
            if self.current_epoch < self.warmup_epochs:
                p = self.initial_p
            else:
                progress = (self.current_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
                p = self.initial_p + (self.final_p - self.initial_p) * progress

        elif self.schedule == 'cosine':
            if self.current_epoch < self.warmup_epochs:
                p = self.initial_p
            else:
                progress = (self.current_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
                p = self.final_p + (self.initial_p - self.final_p) * (1 + np.cos(np.pi * progress)) / 2

        elif self.schedule == 'step':
            if self.current_epoch < self.warmup_epochs:
                p = self.initial_p
            elif self.current_epoch < self.total_epochs // 2:
                p = (self.initial_p + self.final_p) / 2
            else:
                p = self.final_p
        else:
            raise ValueError(f"Unknown schedule: {self.schedule}")

        self.augmentation.p = np.clip(p, 0, 1)

    def __call__(self, features: torch.Tensor, label: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        """Apply the scheduled augmentation."""
        return self.augmentation(features, label)


def get_default_augmentations(training: bool = True,
                             subsample_ratio: float = 0.8,
                             noise_std: float = 0.1,
                             mix_alpha: float = 0.4) -> Compose:
    """
    Get default augmentation pipeline for MIL.

    Args:
        training: Whether in training mode
        subsample_ratio: Patch subsampling ratio
        noise_std: Feature noise standard deviation
        mix_alpha: Bag mixing alpha parameter

    Returns:
        Composed augmentation pipeline
    """
    if not training:
        return Compose([])

    augmentations = [
        PatchSubsampling(
            subsample_ratio=subsample_ratio,
            min_patches=10,
            p=0.5,
            enabled=True
        ),
        FeatureNoise(
            noise_std=noise_std,
            noise_type='gaussian',
            relative_to_std=True,
            per_patch=True,
            p=0.3,
            enabled=True
        ),
    ]

    return Compose(augmentations)


if __name__ == '__main__':
    n_patches = 100
    feature_dim = 512
    features = torch.randn(n_patches, feature_dim)
    label = 1

    print("Testing augmentations...")

    aug = PatchSubsampling(subsample_ratio=0.7, min_patches=10, p=1.0)
    aug_features, aug_label = aug(features, label)
    print(f"PatchSubsampling: {features.shape} -> {aug_features.shape}")

    aug = FeatureNoise(noise_std=0.1, noise_type='gaussian', p=1.0)
    aug_features, aug_label = aug(features, label)
    noise_level = (aug_features - features).std().item()
    print(f"FeatureNoise: Added noise with std={noise_level:.4f}")

    aug = BagMixing(mix_alpha=0.5, mix_strategy='fixed', p=1.0)
    partner_features = torch.randn(80, feature_dim)
    aug.set_partner(partner_features, label)
    aug_features, aug_label = aug(features, label)
    print(f"BagMixing: {features.shape} + {partner_features.shape} -> {aug_features.shape}")

    print("\nTesting composed augmentations...")
    aug_pipeline = get_default_augmentations(training=True)
    aug_features, aug_label = aug_pipeline(features, label)
    print(f"Composed: {features.shape} -> {aug_features.shape}")

    print("\nTesting augmentation scheduler...")
    base_aug = PatchSubsampling(subsample_ratio=0.5, p=0.0)
    scheduler = AugmentationScheduler(
        base_aug,
        schedule='linear',
        initial_p=0.0,
        final_p=1.0,
        warmup_epochs=5,
        total_epochs=20
    )

    for epoch in [0, 5, 10, 15, 19]:
        scheduler.step(epoch)
        print(f"Epoch {epoch}: p={base_aug.p:.2f}")

    print("\n✅ All augmentations working correctly!")
