import torch
from torch.utils.data import Dataset, ConcatDataset
from typing import List, Tuple, Optional, Dict
import numpy as np


class VirtualBagDataset(Dataset):
    """
    Dataset containing only virtual (synthetically generated) bags.
    """

    def __init__(self, virtual_bags: List[Tuple[torch.Tensor, int]]):
        """
        Initialize virtual bag dataset.

        Args:
            virtual_bags: List of (features, label) tuples
        """
        self.virtual_bags = virtual_bags

    def __len__(self):
        return len(self.virtual_bags)

    def __getitem__(self, idx):
        return self.virtual_bags[idx]


class SyntheticBagDataset(Dataset):
    """
    Dataset wrapper that combines real bags with virtual bags.

    This follows the paper's approach:
    - During warmup epochs (0 to warmup_epochs): Use only real bags
    - After warmup: Use real bags + virtual bags from previous epoch
    """

    def __init__(self,
                 real_dataset: Dataset,
                 virtual_bags: Optional[List[Tuple[torch.Tensor, int]]] = None,
                 use_virtual: bool = False):
        """
        Initialize synthetic bag dataset.

        Args:
            real_dataset: Base dataset with real bags
            virtual_bags: List of virtual bags to include
            use_virtual: Whether to include virtual bags
        """
        self.real_dataset = real_dataset
        self.virtual_bags = virtual_bags or []
        self.use_virtual = use_virtual

        if self.use_virtual and len(self.virtual_bags) > 0:
            self.virtual_dataset = VirtualBagDataset(self.virtual_bags)
            self.combined_dataset = ConcatDataset([self.real_dataset, self.virtual_dataset])
        else:
            self.combined_dataset = self.real_dataset
            self.virtual_dataset = None

        self._preserve_dataset_attributes()

    def _preserve_dataset_attributes(self):
        """Preserve important attributes from base dataset."""
        if hasattr(self.real_dataset, 'label_dict'):
            self.label_dict = self.real_dataset.label_dict

        if hasattr(self.real_dataset, 'label_to_diagnosis'):
            self.label_to_diagnosis = self.real_dataset.label_to_diagnosis

        if hasattr(self.real_dataset, 'diagnosis_to_label'):
            self.diagnosis_to_label = self.real_dataset.diagnosis_to_label

        if hasattr(self.real_dataset, 'h5_files'):
            self.h5_files = self.real_dataset.h5_files

    def __len__(self):
        return len(self.combined_dataset)

    def __getitem__(self, idx):
        return self.combined_dataset[idx]

    def update_virtual_bags(self, new_virtual_bags: List[Tuple[torch.Tensor, int]]):
        """
        Update the virtual bags used in this dataset.

        This should be called between epochs to update with newly generated bags.

        Args:
            new_virtual_bags: New list of virtual bags
        """
        self.virtual_bags = new_virtual_bags

        if self.use_virtual and len(self.virtual_bags) > 0:
            self.virtual_dataset = VirtualBagDataset(self.virtual_bags)
            self.combined_dataset = ConcatDataset([self.real_dataset, self.virtual_dataset])
        else:
            self.combined_dataset = self.real_dataset
            self.virtual_dataset = None

    def enable_virtual_bags(self):
        """Enable use of virtual bags."""
        if not self.use_virtual:
            self.use_virtual = True
            self.update_virtual_bags(self.virtual_bags)

    def disable_virtual_bags(self):
        """Disable use of virtual bags (use only real bags)."""
        self.use_virtual = False
        self.combined_dataset = self.real_dataset
        self.virtual_dataset = None

    def get_statistics(self) -> Dict:
        """Get statistics about the dataset composition."""
        return {
            'total_samples': len(self),
            'real_samples': len(self.real_dataset),
            'virtual_samples': len(self.virtual_bags) if self.use_virtual else 0,
            'virtual_enabled': self.use_virtual,
            'virtual_percentage': (len(self.virtual_bags) / len(self) * 100) if len(self) > 0 else 0
        }

    def print_statistics(self):
        """Print dataset statistics."""
        stats = self.get_statistics()
        print("\n" + "="*60)
        print("SYNTHETIC BAG DATASET STATISTICS")
        print("="*60)
        print(f"Total samples: {stats['total_samples']}")
        print(f"  Real bags: {stats['real_samples']}")
        print(f"  Virtual bags: {stats['virtual_samples']}")
        print(f"  Virtual percentage: {stats['virtual_percentage']:.1f}%")
        print(f"Virtual bags enabled: {stats['virtual_enabled']}")
        print("="*60)


class EpochBasedSyntheticDataset(Dataset):
    """
    Dataset that automatically manages virtual bags based on training epoch.

    This implements the paper's approach more directly:
    - Epochs 0-warmup: Only real bags
    - Epochs > warmup: Real bags + virtual bags generated in previous epoch
    """

    def __init__(self,
                 real_dataset: Dataset,
                 warmup_epochs: int = 25):
        """
        Initialize epoch-based synthetic dataset.

        Args:
            real_dataset: Base dataset with real bags
            warmup_epochs: Number of warmup epochs before using virtual bags
        """
        self.real_dataset = real_dataset
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0

        self.virtual_bags_history = {}
        self.current_virtual_bags = []

        self._preserve_dataset_attributes()

    def _preserve_dataset_attributes(self):
        """Preserve important attributes from base dataset."""
        if hasattr(self.real_dataset, 'label_dict'):
            self.label_dict = self.real_dataset.label_dict

        if hasattr(self.real_dataset, 'label_to_diagnosis'):
            self.label_to_diagnosis = self.real_dataset.label_to_diagnosis

        if hasattr(self.real_dataset, 'diagnosis_to_label'):
            self.diagnosis_to_label = self.real_dataset.diagnosis_to_label

        if hasattr(self.real_dataset, 'h5_files'):
            self.h5_files = self.real_dataset.h5_files

    def set_epoch(self, epoch: int):
        """
        Set the current epoch and update virtual bags accordingly.

        Args:
            epoch: Current training epoch
        """
        self.current_epoch = epoch

        if epoch < self.warmup_epochs:
            self.current_virtual_bags = []
        elif epoch - 1 in self.virtual_bags_history:
            self.current_virtual_bags = self.virtual_bags_history[epoch - 1]
        else:
            self.current_virtual_bags = []

    def register_virtual_bags(self, epoch: int, virtual_bags: List[Tuple[torch.Tensor, int]]):
        """
        Register virtual bags for a specific epoch.

        Args:
            epoch: Epoch these bags were generated in
            virtual_bags: List of (features, label) tuples
        """
        self.virtual_bags_history[epoch] = virtual_bags

    def __len__(self):
        if self.current_epoch < self.warmup_epochs:
            return len(self.real_dataset)
        else:
            return len(self.real_dataset) + len(self.current_virtual_bags)

    def __getitem__(self, idx):
        real_dataset_size = len(self.real_dataset)

        if idx < real_dataset_size:
            return self.real_dataset[idx]
        else:
            virtual_idx = idx - real_dataset_size
            return self.current_virtual_bags[virtual_idx]

    def is_in_warmup(self) -> bool:
        """Check if currently in warmup phase."""
        return self.current_epoch < self.warmup_epochs

    def get_statistics(self) -> Dict:
        """Get statistics about current dataset state."""
        return {
            'current_epoch': self.current_epoch,
            'warmup_epochs': self.warmup_epochs,
            'in_warmup': self.is_in_warmup(),
            'total_samples': len(self),
            'real_samples': len(self.real_dataset),
            'virtual_samples': len(self.current_virtual_bags),
            'epochs_with_virtual_bags': len(self.virtual_bags_history)
        }


def create_synthetic_dataloader(real_dataset: Dataset,
                               virtual_bags: List[Tuple[torch.Tensor, int]],
                               batch_size: int = 32,
                               shuffle: bool = True,
                               num_workers: int = 4,
                               use_virtual: bool = True,
                               collate_fn=None):
    """
    Create a DataLoader with synthetic bags.

    Args:
        real_dataset: Base dataset with real bags
        virtual_bags: List of virtual bags to include
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of worker processes
        use_virtual: Whether to include virtual bags
        collate_fn: Custom collate function (if None, uses default)

    Returns:
        DataLoader with combined real + virtual bags
    """
    from torch.utils.data import DataLoader
    from .feature_dataset_phase_2 import collate_fn as default_collate_fn

    if collate_fn is None:
        collate_fn = default_collate_fn

    dataset = SyntheticBagDataset(
        real_dataset=real_dataset,
        virtual_bags=virtual_bags,
        use_virtual=use_virtual
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=True
    )

    return dataloader


if __name__ == '__main__':
    print("Testing Synthetic Bag Dataset...")
    print("="*60)

    class MockRealDataset(Dataset):
        def __init__(self, n_samples=100):
            self.n_samples = n_samples
            self.label_dict = {f'sample_{i}': i % 3 for i in range(n_samples)}

        def __len__(self):
            return self.n_samples

        def __getitem__(self, idx):
            features = torch.randn(50, 512)
            label = idx % 3
            return features, label

    real_dataset = MockRealDataset(n_samples=100)
    print(f"✓ Created mock real dataset with {len(real_dataset)} samples")

    virtual_bags = []
    for i in range(30):
        features = torch.randn(50, 512)
        label = i % 3
        virtual_bags.append((features, label))

    print(f"✓ Created {len(virtual_bags)} mock virtual bags")

    print("\nTesting SyntheticBagDataset...")
    synthetic_dataset = SyntheticBagDataset(
        real_dataset=real_dataset,
        virtual_bags=virtual_bags,
        use_virtual=True
    )

    synthetic_dataset.print_statistics()

    print("\nTesting sampling from combined dataset...")
    for i in [0, 50, 100, 120]:
        if i < len(synthetic_dataset):
            features, label = synthetic_dataset[i]
            source = "real" if i < len(real_dataset) else "virtual"
            print(f"  Sample {i} ({source}): features {features.shape}, label {label}")

    print("\n" + "="*60)
    print("Testing EpochBasedSyntheticDataset...")
    epoch_dataset = EpochBasedSyntheticDataset(
        real_dataset=real_dataset,
        warmup_epochs=5
    )

    print("Simulating training epochs...")
    for epoch in range(8):
        epoch_dataset.set_epoch(epoch)

        if epoch >= 5:
            epoch_virtual_bags = []
            for i in range(10 + epoch):
                features = torch.randn(50, 512)
                label = i % 3
                epoch_virtual_bags.append((features, label))

            epoch_dataset.register_virtual_bags(epoch, epoch_virtual_bags)

        stats = epoch_dataset.get_statistics()
        print(f"\nEpoch {epoch}:")
        print(f"  In warmup: {stats['in_warmup']}")
        print(f"  Total samples: {stats['total_samples']}")
        print(f"  Real: {stats['real_samples']}, Virtual: {stats['virtual_samples']}")

    print("\n" + "="*60)
    print("✅ Synthetic bag dataset tests complete!")
