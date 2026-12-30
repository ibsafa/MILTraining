
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict
import warnings
import time
import functools


def timer(func):
    """Decorator to time function execution."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"    ⏱️  {func.__name__}: {end - start:.3f}s")
        return result
    return wrapper


class InstancePoolManager:
    """
    Manages pools of key and regular instances for synthetic bag generation.

    Key instances: Patches with high attention weights (indicative of class)
    Regular instances: Patches with low attention weights (background/normal)
    """

    def __init__(self,
                 num_classes: int,
                 rare_class_indices: Optional[Set[int]] = None,
                 alpha: float = 0.025,
                 gamma: float = 0.2,
                 max_pool_size: int = 10000):
        """
        Initialize instance pool manager.

        Args:
            num_classes: Total number of classes
            rare_class_indices: Set of class indices to generate synthetic bags for
                               If None, generates for all classes
            alpha: Proportion of instances considered "key" (default: 0.025 = 2.5%)
            gamma: Proportion of instances to keep as "regular" (default: 0.2 = 20%)
            max_pool_size: Maximum instances per pool (memory management)
        """
        self.num_classes = num_classes
        self.rare_class_indices = rare_class_indices or set(range(num_classes))
        self.alpha = alpha
        self.gamma = gamma
        self.max_pool_size = max_pool_size

        self.key_instances = {i: [] for i in range(num_classes)}
        self.regular_instances = {i: [] for i in range(num_classes)}

        self.stats = {
            'total_bags_processed': 0,
            'bags_added_per_class': defaultdict(int),
            'key_instances_per_class': defaultdict(int),
            'regular_instances_per_class': defaultdict(int)
        }

    def update_pools(self,
                    features: torch.Tensor,
                    attention_weights: torch.Tensor,
                    label: int,
                    prediction: int,
                    confidence: Optional[float] = None,
                    min_confidence: float = 0.7):
        """
        Update instance pools based on a correctly-predicted bag.

        Args:
            features: Instance features [num_instances, feature_dim]
            attention_weights: Attention weights [num_instances]
            label: Ground truth label
            prediction: Model prediction
            confidence: Prediction confidence (optional)
            min_confidence: Minimum confidence to add instances (default: 0.7)
        """
        if prediction != label:
            return

        if label not in self.rare_class_indices:
            return

        if confidence is not None and confidence < min_confidence:
            return

        num_instances = features.shape[0]

        num_key = max(1, int(self.alpha * num_instances))
        num_regular = max(1, int(self.gamma * num_instances))

        sorted_indices = torch.argsort(attention_weights, descending=True)

        key_indices = sorted_indices[:num_key]
        for idx in key_indices:
            instance_data = {
                'features': features[idx].cpu().clone(),
                'attention': attention_weights[idx].item(),
                'source_label': label
            }
            self.key_instances[label].append(instance_data)

        regular_indices = sorted_indices[-num_regular:]
        for idx in regular_indices:
            instance_data = {
                'features': features[idx].cpu().clone(),
                'attention': attention_weights[idx].item(),
                'source_label': label
            }
            self.regular_instances[label].append(instance_data)

        self.stats['total_bags_processed'] += 1
        self.stats['bags_added_per_class'][label] += 1
        self.stats['key_instances_per_class'][label] += len(key_indices)
        self.stats['regular_instances_per_class'][label] += len(regular_indices)

        self._prune_pools_if_needed(label)

    def _prune_pools_if_needed(self, class_id: int):
        """Prune pools if they exceed maximum size."""
        if len(self.key_instances[class_id]) > self.max_pool_size:
            self.key_instances[class_id] = self.key_instances[class_id][-self.max_pool_size:]

        if len(self.regular_instances[class_id]) > self.max_pool_size:
            self.regular_instances[class_id] = self.regular_instances[class_id][-self.max_pool_size:]

    def get_pool_sizes(self) -> Dict[str, Dict[int, int]]:
        """Get current pool sizes for all classes."""
        return {
            'key_instances': {i: len(self.key_instances[i]) for i in range(self.num_classes)},
            'regular_instances': {i: len(self.regular_instances[i]) for i in range(self.num_classes)}
        }

    def has_sufficient_instances(self, class_id: int, min_instances: int = 20) -> bool:
        """
        Check if a class has sufficient instances for bag generation.

        Args:
            class_id: Class to check
            min_instances: Minimum required instances in each pool

        Returns:
            True if class has enough instances in both pools
        """
        return (len(self.key_instances[class_id]) >= min_instances and
                len(self.regular_instances[class_id]) >= min_instances)

    def clear_pools(self, class_id: Optional[int] = None):
        """
        Clear instance pools.

        Args:
            class_id: If specified, only clear pools for this class.
                     If None, clear all pools.
        """
        if class_id is not None:
            self.key_instances[class_id] = []
            self.regular_instances[class_id] = []
        else:
            for i in range(self.num_classes):
                self.key_instances[i] = []
                self.regular_instances[i] = []

    def get_statistics(self) -> Dict:
        """Get statistics about pool usage."""
        pool_sizes = self.get_pool_sizes()
        return {
            'total_bags_processed': self.stats['total_bags_processed'],
            'bags_added_per_class': dict(self.stats['bags_added_per_class']),
            'key_instances_per_class': dict(self.stats['key_instances_per_class']),
            'regular_instances_per_class': dict(self.stats['regular_instances_per_class']),
            'current_pool_sizes': pool_sizes
        }

    def print_statistics(self, class_names=None):
        """Print detailed pool statistics.

        Args:
            class_names: Optional list of class names. If provided, displays class names instead of indices.
        """
        stats = self.get_statistics()
        print("\n" + "="*60)
        print("INSTANCE POOL STATISTICS")
        print("="*60)
        print(f"Total bags processed: {stats['total_bags_processed']}")
        print(f"\nPer-class breakdown:")
        for class_id in sorted(self.rare_class_indices):
            key_count = stats['current_pool_sizes']['key_instances'].get(class_id, 0)
            reg_count = stats['current_pool_sizes']['regular_instances'].get(class_id, 0)
            bags_added = stats['bags_added_per_class'].get(class_id, 0)
            class_label = class_names[class_id] if class_names else f"Class {class_id}"
            print(f"  {class_label}:")
            print(f"    Bags added: {bags_added}")
            print(f"    Key instances: {key_count}")
            print(f"    Regular instances: {reg_count}")
        print("="*60)


class SyntheticBagGenerator:
    """
    Generates synthetic bags for rare classes using the paper's method.

    Sampling equation from paper:
    - Sample α*K̄ key instances from key pool
    - Sample (1-α)*K̄ regular instances from regular pool
    - Combine and shuffle to create virtual bag

    Where K̄ is the average bag size and α is the key instance proportion.
    """

    def __init__(self,
                 pool_manager: InstancePoolManager,
                 average_bag_size: Optional[int] = None,
                 alpha: Optional[float] = None):
        """
        Initialize synthetic bag generator.

        Args:
            pool_manager: Instance pool manager
            average_bag_size: Average bag size K̄ (if None, calculated dynamically)
            alpha: Key instance proportion (if None, uses pool_manager's alpha)
        """
        self.pool_manager = pool_manager
        self.average_bag_size = average_bag_size
        self.alpha = alpha or pool_manager.alpha

        self.stats = {
            'total_generated': 0,
            'generated_per_class': defaultdict(int)
        }

    def generate_virtual_bag(self,
                            class_id: int,
                            bag_size: Optional[int] = None,
                            return_metadata: bool = False) -> Tuple[torch.Tensor, int]:
        """
        Generate a single virtual bag for a class.

        Args:
            class_id: Class to generate bag for
            bag_size: Desired bag size (if None, uses average_bag_size)
            return_metadata: Whether to return additional metadata

        Returns:
            Tuple of (features_tensor, label) or (features_tensor, label, metadata)
        """
        if bag_size is None:
            if self.average_bag_size is None:
                raise ValueError("Must specify bag_size or set average_bag_size")
            bag_size = self.average_bag_size

        min_required = max(10, int(bag_size * 0.5))
        if not self.pool_manager.has_sufficient_instances(class_id, min_instances=min_required):
            warnings.warn(f"Insufficient instances for class {class_id}. Pools may be empty or too small.")
            return None, class_id

        num_key = int(self.alpha * bag_size)
        num_regular = bag_size - num_key

        num_key = max(1, num_key)
        num_regular = max(1, num_regular)

        key_pool = self.pool_manager.key_instances[class_id]
        if len(key_pool) < num_key:
            warnings.warn(f"Not enough key instances for class {class_id} "
                         f"(need {num_key}, have {len(key_pool)}). Using all available.")
            num_key = len(key_pool)

        key_indices = np.random.choice(len(key_pool), size=num_key, replace=False)
        key_features = [key_pool[i]['features'] for i in key_indices]

        reg_pool = self.pool_manager.regular_instances[class_id]
        if len(reg_pool) < num_regular:
            warnings.warn(f"Not enough regular instances for class {class_id} "
                         f"(need {num_regular}, have {len(reg_pool)}). Using all available.")
            num_regular = len(reg_pool)

        reg_indices = np.random.choice(len(reg_pool), size=num_regular, replace=False)
        reg_features = [reg_pool[i]['features'] for i in reg_indices]

        all_features = key_features + reg_features

        if len(all_features) == 0:
            return None, class_id

        features_tensor = torch.stack(all_features)

        shuffle_indices = torch.randperm(features_tensor.shape[0])
        features_tensor = features_tensor[shuffle_indices]

        self.stats['total_generated'] += 1
        self.stats['generated_per_class'][class_id] += 1

        if return_metadata:
            metadata = {
                'class_id': class_id,
                'num_key': len(key_features),
                'num_regular': len(reg_features),
                'total_instances': features_tensor.shape[0],
                'target_size': bag_size,
                'alpha_used': self.alpha
            }
            return features_tensor, class_id, metadata

        return features_tensor, class_id

    def generate_virtual_bags_batch(self,
                                   class_id: int,
                                   num_bags: int,
                                   bag_size: Optional[int] = None) -> List[Tuple[torch.Tensor, int]]:
        """
        Generate multiple virtual bags for a class.

        Args:
            class_id: Class to generate bags for
            num_bags: Number of bags to generate
            bag_size: Desired bag size (if None, uses average_bag_size)

        Returns:
            List of (features_tensor, label) tuples
        """
        virtual_bags = []

        for _ in range(num_bags):
            result = self.generate_virtual_bag(class_id, bag_size=bag_size)
            if result[0] is not None:
                virtual_bags.append(result)

        return virtual_bags

    @timer
    def generate_bags_fixed_count(self,
                                  num_bags_per_class: int,
                                  bag_size: Optional[int] = None) -> List[Tuple[torch.Tensor, int]]:
        """
        Generate a fixed number of synthetic bags for each augmented class.

        Args:
            num_bags_per_class: Number of bags to generate per class
            bag_size: Desired bag size

        Returns:
            List of generated virtual bags
        """
        virtual_bags = []

        for class_id in self.pool_manager.rare_class_indices:
            print(f"Generating {num_bags_per_class} virtual bags for class {class_id}")
            bags = self.generate_virtual_bags_batch(class_id, num_bags_per_class, bag_size=bag_size)
            virtual_bags.extend(bags)
            print(f"  Successfully generated {len(bags)} bags")

        return virtual_bags

    @timer
    def generate_balanced_dataset(self,
                                 class_counts: Dict[int, int],
                                 target_count: Optional[int] = None,
                                 bag_size: Optional[int] = None) -> List[Tuple[torch.Tensor, int]]:
        """
        Generate synthetic bags to balance the dataset.

        Args:
            class_counts: Current counts per class {class_id: count}
            target_count: Target count for each class (if None, uses max count)
            bag_size: Desired bag size

        Returns:
            List of generated virtual bags
        """
        if target_count is None:
            target_count = max(class_counts.values())

        virtual_bags = []

        for class_id in self.pool_manager.rare_class_indices:
            current_count = class_counts.get(class_id, 0)
            needed = target_count - current_count

            if needed > 0:
                print(f"Generating {needed} virtual bags for class {class_id}")
                bags = self.generate_virtual_bags_batch(class_id, needed, bag_size=bag_size)
                virtual_bags.extend(bags)
                print(f"  Successfully generated {len(bags)} bags")

        return virtual_bags

    def get_statistics(self) -> Dict:
        """Get generation statistics."""
        return {
            'total_generated': self.stats['total_generated'],
            'generated_per_class': dict(self.stats['generated_per_class'])
        }


@timer
def calculate_average_bag_size(dataloader) -> int:
    """
    Calculate average bag size from a dataloader.

    Args:
        dataloader: DataLoader containing bags

    Returns:
        Average bag size as integer
    """
    total_instances = 0
    total_bags = 0

    for features, _ in dataloader:
        for i in range(features.shape[0]):
            bag_features = features[i]
            non_zero_mask = torch.any(bag_features != 0, dim=1)
            actual_instances = torch.sum(non_zero_mask).item()

            if actual_instances > 0:
                total_instances += actual_instances
                total_bags += 1

    if total_bags == 0:
        return 100

    return int(total_instances / total_bags)


@timer
def get_class_counts(dataloader) -> Dict[int, int]:
    """
    Count samples per class in a dataloader.

    Args:
        dataloader: DataLoader to analyze

    Returns:
        Dictionary mapping class_id to count
    """
    class_counts = defaultdict(int)

    for _, labels in dataloader:
        for label in labels:
            class_counts[label.item()] += 1

    return dict(class_counts)


if __name__ == '__main__':
    print("Testing Synthetic Bag Generator...")
    print("="*60)

    num_classes = 3
    rare_classes = {0, 2}

    pool_manager = InstancePoolManager(
        num_classes=num_classes,
        rare_class_indices=rare_classes,
        alpha=0.025,
        gamma=0.2
    )

    print("✓ Created InstancePoolManager")
    print(f"  Tracking rare classes: {rare_classes}")
    print(f"  Alpha (key proportion): {pool_manager.alpha}")
    print(f"  Gamma (regular proportion): {pool_manager.gamma}")

    print("\nSimulating bag processing...")
    for i in range(20):
        num_instances = np.random.randint(50, 200)
        features = torch.randn(num_instances, 512)
        attention_weights = torch.softmax(torch.randn(num_instances), dim=0)
        label = i % num_classes
        prediction = label

        pool_manager.update_pools(features, attention_weights, label, prediction)

    pool_manager.print_statistics()

    print("\nTesting synthetic bag generation...")
    generator = SyntheticBagGenerator(
        pool_manager=pool_manager,
        average_bag_size=100
    )

    for class_id in rare_classes:
        if pool_manager.has_sufficient_instances(class_id, min_instances=10):
            virtual_features, virtual_label, metadata = generator.generate_virtual_bag(
                class_id=class_id,
                return_metadata=True
            )

            if virtual_features is not None:
                print(f"\n✓ Generated virtual bag for class {class_id}:")
                print(f"  Shape: {virtual_features.shape}")
                print(f"  Metadata: {metadata}")

    print("\n" + "="*60)
    print("✅ Synthetic bag generator test complete!")
