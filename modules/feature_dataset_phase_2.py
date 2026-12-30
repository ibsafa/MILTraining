import torch
from torch.utils.data import Dataset, DataLoader, Sampler, BatchSampler
import h5py
import glob
import os
import torch.nn.functional as F
import pandas as pd
import time
import numpy as np
import hashlib
from sklearn.model_selection import train_test_split

class FeatureDataset(Dataset):
    def __init__(self, h5_directory, master_df, allowed_slide_names=None,
                 min_patches=50, max_patches=1000, random_sampling=True, class_names=None,
                 fixed_subsample=False):
        """
        Dataset for loading features from H5 files with patch count filtering and sampling.

        Args:
            h5_directory (str): Directory containing H5 files
            master_df (pd.DataFrame): DataFrame containing diagnosis labels based on slide_name
            allowed_slide_names (set, optional): Set of slide names to include. If None, includes all slides in master_df.
            min_patches (int): Minimum number of patches required to include a slide
            max_patches (int): Maximum number of patches to sample from each slide
            random_sampling (bool): Whether to randomly sample patches when > max_patches
            class_names (list, optional): Ordered list of class names to use for label mapping.
                                         If provided, overrides automatic mapping from master_df.
                                         Diagnoses not in class_names will be assigned label -1.
        """
        self.min_patches = min_patches
        self.max_patches = max_patches
        self.random_sampling = random_sampling
        self.epoch = 0
        self.use_full_slides = False
        self.fixed_subsample = fixed_subsample

        if class_names is not None:
            self.diagnosis_to_label = {diagnosis: idx for idx, diagnosis in enumerate(class_names)}
            self.label_to_diagnosis = {idx: diagnosis for idx, diagnosis in enumerate(class_names)}

            print(f"Using provided class mapping ({len(class_names)} classes):")
            for diagnosis, label in self.diagnosis_to_label.items():
                count = (master_df['diagnosis'] == diagnosis).sum()
                print(f"  {diagnosis}: {count} slides (label: {label})")

            unique_diagnoses_in_data = set(master_df['diagnosis'].unique())
            unmapped_diagnoses = unique_diagnoses_in_data - set(class_names)
            if unmapped_diagnoses:
                print(f"\n  ⚠️  Diagnoses in data not in class mapping (will be assigned label -1):")
                for diagnosis in sorted(unmapped_diagnoses):
                    count = (master_df['diagnosis'] == diagnosis).sum()
                    print(f"    - {diagnosis}: {count} slides")
                    self.diagnosis_to_label[diagnosis] = -1
        else:
            unique_diagnoses = sorted(master_df['diagnosis'].unique())
            self.diagnosis_to_label = {diagnosis: idx for idx, diagnosis in enumerate(unique_diagnoses)}
            self.label_to_diagnosis = {idx: diagnosis for idx, diagnosis in enumerate(unique_diagnoses)}

            print(f"Found {len(unique_diagnoses)} unique diagnoses:")
            for diagnosis, label in self.diagnosis_to_label.items():
                count = (master_df['diagnosis'] == diagnosis).sum()
                print(f"  {diagnosis}: {count} slides (label: {label})")

        self.label_dict = dict(zip(master_df['slide_name'],
                                 master_df['diagnosis'].map(self.diagnosis_to_label)))
        
        all_h5_files = glob.glob(os.path.join(h5_directory, '*.h5'))
        if not all_h5_files:
            raise ValueError(f"No H5 files found in {h5_directory}")
        
        self.h5_files = []
        self.patch_counts = {}
        available_slide_names = set(master_df['slide_name'])

        if allowed_slide_names is not None:
            available_slide_names = available_slide_names.intersection(allowed_slide_names)

        excluded_insufficient_patches = 0
        excluded_slides_list = []

        for h5_file in all_h5_files:
            filename = os.path.basename(h5_file)
            slide_name = filename.replace('.h5', '.svs')

            if slide_name in available_slide_names:
                if self.min_patches > 0:
                    try:
                        with h5py.File(h5_file, 'r') as f:
                            patch_count = f['features'].shape[0]
                            self.patch_counts[h5_file] = min(patch_count, self.max_patches)

                            if patch_count < self.min_patches:
                                excluded_insufficient_patches += 1
                                excluded_slides_list.append((slide_name, patch_count))
                                continue
                    except Exception as e:
                        print(f"Warning: Could not read {h5_file}, skipping: {e}")
                        continue
                else:
                    try:
                        with h5py.File(h5_file, 'r') as f:
                            patch_count = f['features'].shape[0]
                            self.patch_counts[h5_file] = min(patch_count, self.max_patches)
                    except Exception as e:
                        print(f"Warning: Could not read {h5_file}, skipping: {e}")
                        continue

                self.h5_files.append(h5_file)

        if not self.h5_files:
            raise ValueError(f"No H5 files found that match slide_names in master_df")

        print(f"Found {len(self.h5_files)} H5 files matching master_df out of {len(all_h5_files)} total H5 files")
        if excluded_insufficient_patches > 0:
            print(f"Excluded {excluded_insufficient_patches} slides with < {self.min_patches} patches:")
            for slide_name, patch_count in excluded_slides_list:
                print(f"  - {slide_name}: {patch_count} patches")

        if self.patch_counts:
            patch_counts_list = list(self.patch_counts.values())
            print(f"Patch count statistics:")
            print(f"  Min patches: {min(patch_counts_list)}")
            print(f"  Max patches: {max(patch_counts_list)}")
            print(f"  Mean patches: {np.mean(patch_counts_list):.1f}")
            print(f"  Median patches: {np.median(patch_counts_list):.1f}")

        if allowed_slide_names is not None:
            actual_slide_names = set()
            for h5_file in self.h5_files:
                filename = os.path.basename(h5_file)
                slide_name = filename.replace('.h5', '.svs')
                actual_slide_names.add(slide_name)

            filtered_df = master_df[master_df['slide_name'].isin(actual_slide_names)]
            class_counts = filtered_df['diagnosis'].value_counts()
            print("Class distribution in this dataset:")
            for diagnosis in self.diagnosis_to_label:
                count = class_counts.get(diagnosis, 0)
                print(f"  {diagnosis}: {count} slides")
    
    def __len__(self):
        return len(self.h5_files)

    def set_epoch(self, epoch):
        """Set the epoch for epoch-wise random sampling."""
        self.epoch = epoch

    def set_full_slide_mode(self, use_full_slides=True):
        """Toggle full-slide evaluation mode (ignores max_patches limit)."""
        self.use_full_slides = use_full_slides

    def __getitem__(self, idx):
        h5_file = self.h5_files[idx]
        filename = os.path.basename(h5_file)
        slide_name = filename.replace('.h5', '.svs')
        diagnosis = self.label_dict[slide_name]

        with h5py.File(h5_file, 'r') as f:
            features = f['features'][:]
            features = torch.from_numpy(features)

            num_patches = features.shape[0]

            if not self.use_full_slides and self.random_sampling and num_patches > self.max_patches:
                key = slide_name if self.fixed_subsample else f"{self.epoch}:{slide_name}"
                seed = int(hashlib.sha256(key.encode('utf-8')).hexdigest()[:8], 16)
                rng = np.random.RandomState(seed=seed)

                patch_indices = rng.choice(num_patches, size=self.max_patches, replace=False)
                features = features[patch_indices]

            return features, diagnosis


class BagSizeStratifiedBatchSampler(BatchSampler):
    """
    BatchSampler that groups slides by bag size to create more homogeneous batches.
    Uses dynamic binning based on dataset distribution (quartiles/quintiles).
    """

    def __init__(self, dataset, batch_size, num_bins=4, shuffle=True, drop_last=True):
        """
        Args:
            dataset: FeatureDataset with patch_counts attribute
            batch_size: Batch size for training
            num_bins: Number of bag size bins to create
            shuffle: Whether to shuffle within bins
            drop_last: Whether to drop the last incomplete batch in each bin
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_bins = num_bins
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.epoch = 0

        if not hasattr(dataset, 'patch_counts'):
            raise ValueError("Dataset must have patch_counts attribute")

        self._create_bins()

    def _create_bins(self):
        """Create dynamic bins based on patch count distribution."""
        patch_counts = [self.dataset.patch_counts[h5_file] for h5_file in self.dataset.h5_files]

        percentiles = np.linspace(0, 100, self.num_bins + 1)
        bin_edges = np.percentile(patch_counts, percentiles)

        bin_edges = np.unique(bin_edges)
        if len(bin_edges) < self.num_bins + 1:
            min_patches = min(patch_counts)
            max_patches = max(patch_counts)
            bin_edges = np.linspace(min_patches, max_patches + 1, self.num_bins + 1)

        self.bins = [[] for _ in range(len(bin_edges) - 1)]
        bin_counts = [0] * len(self.bins)

        for idx, h5_file in enumerate(self.dataset.h5_files):
            patch_count = self.dataset.patch_counts[h5_file]

            bin_idx = np.digitize(patch_count, bin_edges) - 1
            bin_idx = max(0, min(bin_idx, len(self.bins) - 1))

            self.bins[bin_idx].append(idx)
            bin_counts[bin_idx] += 1

        print(f"Bag size stratified sampling - {self.num_bins} bins:")
        for i, (bin_start, bin_end) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
            count = bin_counts[i]
            if count > 0:
                bin_patch_counts = [self.dataset.patch_counts[self.dataset.h5_files[idx]] for idx in self.bins[i]]
                avg_patches = np.mean(bin_patch_counts)
                print(f"  Bin {i+1}: [{int(bin_start)}-{int(bin_end)}] patches, {count} slides, avg: {avg_patches:.1f}")
            else:
                print(f"  Bin {i+1}: [{int(bin_start)}-{int(bin_end)}] patches, 0 slides")

    def set_epoch(self, epoch):
        """Set epoch for reproducible shuffling."""
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.epoch)

        all_batches = []

        for bin_indices in self.bins:
            if len(bin_indices) == 0:
                continue

            if self.shuffle:
                shuffled_indices = torch.randperm(len(bin_indices), generator=generator).tolist()
                bin_indices = [bin_indices[i] for i in shuffled_indices]

            for i in range(0, len(bin_indices), self.batch_size):
                batch = bin_indices[i:i + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    all_batches.append(batch)

        if self.shuffle:
            batch_indices = torch.randperm(len(all_batches), generator=generator).tolist()
            all_batches = [all_batches[i] for i in batch_indices]

        for batch in all_batches:
            yield batch

    def __len__(self):
        total_batches = 0
        for bin_indices in self.bins:
            if self.drop_last:
                total_batches += len(bin_indices) // self.batch_size
            else:
                total_batches += (len(bin_indices) + self.batch_size - 1) // self.batch_size
        return total_batches


def collate_fn(batch):
    """
    Custom collate function for dynamic padding within each batch.
    
    Args:
        batch: List of (features, diagnosis) tuples
        
    Returns:
        Tuple of (padded_features_batch, diagnosis_batch)
    """
    features_list, diagnosis_list = zip(*batch)
    
    max_features_in_batch = max(features.shape[0] for features in features_list)
    
    padded_features = []
    for features in features_list:
        padded = F.pad(features, (0, 0, 0, max_features_in_batch - features.shape[0]))
        padded_features.append(padded)
    
    features_batch = torch.stack(padded_features)
    diagnosis_batch = torch.tensor(diagnosis_list)
    
    return features_batch, diagnosis_batch

def collate_fn_with_mask(batch):
    """
    Custom collate function that returns a padding mask alongside padded features.

    Args:
        batch: List of (features, diagnosis) tuples

    Returns:
        Tuple of (padded_features_batch, diagnosis_batch, attention_mask)
        attention_mask: Boolean tensor [batch_size, max_seq_len] where True = real patch, False = padding
    """
    features_list, diagnosis_list = zip(*batch)

    max_features_in_batch = max(features.shape[0] for features in features_list)

    padded_features = []
    masks = []
    for features in features_list:
        num_real = features.shape[0]
        padded = F.pad(features, (0, 0, 0, max_features_in_batch - num_real))
        padded_features.append(padded)
        mask = torch.zeros(max_features_in_batch, dtype=torch.bool)
        mask[:num_real] = True
        masks.append(mask)

    features_batch = torch.stack(padded_features)
    diagnosis_batch = torch.tensor(diagnosis_list)
    mask_batch = torch.stack(masks)

    return features_batch, diagnosis_batch, mask_batch


def patient_level_split(master_df, val_split=0.2, test_split=0.1, random_state=42,
                       stratify_by_slide_distribution=True, max_iterations=100,
                       holdout_slide_names=None):
    """
    Split the dataset at the patient level to avoid data leakage.

    Args:
        master_df (pd.DataFrame): DataFrame containing slide_name, MRN, and diagnosis columns
        val_split (float): Fraction of patients for validation
        test_split (float): Fraction of patients for test set
        random_state (int): Random seed for reproducible splits
        stratify_by_slide_distribution (bool): Whether to try to maintain slide-level diagnosis distribution
        max_iterations (int): Maximum iterations to try for balanced splits
        holdout_slide_names (set, optional): Set of slide names to hold out BEFORE train/val/test split.
            These slides (and their patients) are completely excluded from training/validation
            and returned as a separate held-out set. Useful for pathologist-reviewed test sets.

    Returns:
        tuple: (train_slides, val_slides, test_slides, holdout_slides) - sets of slide names for each split
            If holdout_slide_names is None, holdout_slides will be an empty set.
    """
    holdout_slides = set()
    holdout_patients = set()

    if holdout_slide_names is not None and len(holdout_slide_names) > 0:
        holdout_slides = set(master_df['slide_name']).intersection(holdout_slide_names)

        if len(holdout_slides) > 0:
            holdout_patients = set(master_df[master_df['slide_name'].isin(holdout_slides)]['MRN'])

            print(f"\n{'='*60}")
            print("HELD-OUT TEST SET (Pathologist-Reviewed)")
            print(f"{'='*60}")
            print(f"Requested holdout slides: {len(holdout_slide_names)}")
            print(f"Matched holdout slides in master_df: {len(holdout_slides)}")
            print(f"Holdout patients: {len(holdout_patients)}")

            holdout_df = master_df[master_df['slide_name'].isin(holdout_slides)]
            print(f"Holdout class distribution:")
            for diagnosis, count in holdout_df['diagnosis'].value_counts().items():
                print(f"  {diagnosis}: {count}")

            master_df = master_df[~master_df['MRN'].isin(holdout_patients)].copy()
            print(f"\nRemaining slides after holdout exclusion: {len(master_df)}")
            print(f"Remaining patients after holdout exclusion: {master_df['MRN'].nunique()}")
            print(f"{'='*60}\n")
        else:
            print(f"Warning: No holdout slides matched in master_df (requested {len(holdout_slide_names)})")

    patient_diagnosis_stats = master_df.groupby('MRN')['diagnosis'].agg(['nunique', 'count']).reset_index()
    patient_diagnosis_stats.columns = ['MRN', 'unique_diagnoses', 'slide_count']
    
    mixed_diagnosis_patients = patient_diagnosis_stats[patient_diagnosis_stats['unique_diagnoses'] > 1]['MRN'].tolist()
    consistent_diagnosis_patients = patient_diagnosis_stats[patient_diagnosis_stats['unique_diagnoses'] == 1]['MRN'].tolist()
    
    print(f"Total patients: {len(patient_diagnosis_stats)}")
    print(f"Patients with consistent diagnoses: {len(consistent_diagnosis_patients)}")
    print(f"Patients with mixed diagnoses: {len(mixed_diagnosis_patients)}")
    
    slide_diagnosis_counts = master_df['diagnosis'].value_counts()
    total_slides = len(master_df)
    target_class_distribution = slide_diagnosis_counts / total_slides
    
    print(f"Slide-level diagnosis distribution:")
    print(slide_diagnosis_counts)
    print(f"Target class distribution:")
    for diagnosis, proportion in target_class_distribution.items():
        print(f"  {diagnosis}: {proportion:.3f}")
    
    all_patients = master_df['MRN'].unique()
    
    if not stratify_by_slide_distribution or len(mixed_diagnosis_patients) > len(consistent_diagnosis_patients) * 0.3:
        print("Using random patient splits (no stratification due to mixed diagnoses)")
        
        train_val_patients, test_patients = train_test_split(
            all_patients,
            test_size=test_split,
            random_state=random_state
        )
        
        if val_split > 0:
            val_size_adjusted = val_split / (1 - test_split)
            train_patients, val_patients = train_test_split(
                train_val_patients,
                test_size=val_size_adjusted,
                random_state=random_state
            )
        else:
            train_patients = train_val_patients
            val_patients = np.array([])
            
    else:
        print("Attempting to balance slide-level diagnosis distribution across all classes...")
        
        best_split = None
        best_balance_score = float('inf')
        
        np.random.seed(random_state)
        
        for iteration in range(max_iterations):
            shuffled_patients = np.random.permutation(all_patients)
            
            n_test = int(len(shuffled_patients) * test_split)
            n_val = int(len(shuffled_patients) * val_split) if val_split > 0 else 0
            
            test_patients = shuffled_patients[:n_test]
            val_patients = shuffled_patients[n_test:n_test+n_val] if n_val > 0 else np.array([])
            train_patients = shuffled_patients[n_test+n_val:]
            
            train_slides_temp = master_df[master_df['MRN'].isin(train_patients)]
            val_slides_temp = master_df[master_df['MRN'].isin(val_patients)] if len(val_patients) > 0 else pd.DataFrame()
            test_slides_temp = master_df[master_df['MRN'].isin(test_patients)]
            
            balance_score = 0
            
            if len(train_slides_temp) > 0:
                train_class_dist = train_slides_temp['diagnosis'].value_counts() / len(train_slides_temp)
                for diagnosis in target_class_distribution.index:
                    train_prop = train_class_dist.get(diagnosis, 0)
                    target_prop = target_class_distribution[diagnosis]
                    balance_score += abs(train_prop - target_prop)
            
            if len(val_slides_temp) > 0:
                val_class_dist = val_slides_temp['diagnosis'].value_counts() / len(val_slides_temp)
                for diagnosis in target_class_distribution.index:
                    val_prop = val_class_dist.get(diagnosis, 0)
                    target_prop = target_class_distribution[diagnosis]
                    balance_score += abs(val_prop - target_prop)
            
            if test_split > 0 and len(test_slides_temp) > 0:
                test_class_dist = test_slides_temp['diagnosis'].value_counts() / len(test_slides_temp)
                for diagnosis in target_class_distribution.index:
                    test_prop = test_class_dist.get(diagnosis, 0)
                    target_prop = target_class_distribution[diagnosis]
                    balance_score += abs(test_prop - target_prop)
            
            if balance_score < best_balance_score:
                best_balance_score = balance_score
                best_split = (train_patients, val_patients, test_patients)
                
                threshold = 0.4 if test_split > 0 else 0.3
                if balance_score < threshold:
                    break
        
        train_patients, val_patients, test_patients = best_split
        print(f"Best balance score after {min(iteration+1, max_iterations)} iterations: {best_balance_score:.4f}")
    
    print(f"Train patients: {len(train_patients)}")
    print(f"Validation patients: {len(val_patients)}")
    print(f"Test patients: {len(test_patients)}")
    
    train_slides = set(master_df[master_df['MRN'].isin(train_patients)]['slide_name'])
    val_slides = set(master_df[master_df['MRN'].isin(val_patients)]['slide_name']) if len(val_patients) > 0 else set()
    test_slides = set(master_df[master_df['MRN'].isin(test_patients)]['slide_name'])
    
    print(f"Train slides: {len(train_slides)}")
    print(f"Validation slides: {len(val_slides)}")
    print(f"Test slides: {len(test_slides)}")
    
    train_df = master_df[master_df['slide_name'].isin(train_slides)]
    val_df = master_df[master_df['slide_name'].isin(val_slides)] if val_slides else pd.DataFrame()
    test_df = master_df[master_df['slide_name'].isin(test_slides)] if test_slides else pd.DataFrame()
    
    print("Actual slide-level diagnosis distribution:")
    print(f"Train: {train_df['diagnosis'].value_counts().to_dict()}")
    if len(val_df) > 0:
        print(f"Val: {val_df['diagnosis'].value_counts().to_dict()}")
    if len(test_df) > 0:
        print(f"Test: {test_df['diagnosis'].value_counts().to_dict()}")
    
    print("\nClass proportions:")
    if len(train_df) > 0:
        train_proportions = train_df['diagnosis'].value_counts() / len(train_df)
        print(f"Train proportions: {train_proportions.to_dict()}")
    if len(val_df) > 0:
        val_proportions = val_df['diagnosis'].value_counts() / len(val_df)
        print(f"Val proportions: {val_proportions.to_dict()}")
    if len(test_df) > 0:
        test_proportions = test_df['diagnosis'].value_counts() / len(test_df)
        print(f"Test proportions: {test_proportions.to_dict()}")
    
    train_patient_set = set(master_df[master_df['slide_name'].isin(train_slides)]['MRN'])
    val_patient_set = set(master_df[master_df['slide_name'].isin(val_slides)]['MRN'])
    test_patient_set = set(master_df[master_df['slide_name'].isin(test_slides)]['MRN'])
    
    assert len(train_patient_set.intersection(val_patient_set)) == 0, "Patient overlap between train and val!"
    if test_slides:
        assert len(train_patient_set.intersection(test_patient_set)) == 0, "Patient overlap between train and test!"
        assert len(val_patient_set.intersection(test_patient_set)) == 0, "Patient overlap between val and test!"
    
    print("✓ Verified no patient overlap between splits")

    if holdout_slides:
        assert len(train_patient_set.intersection(holdout_patients)) == 0, "Patient overlap between train and holdout!"
        assert len(val_patient_set.intersection(holdout_patients)) == 0, "Patient overlap between val and holdout!"
        if test_slides:
            assert len(test_patient_set.intersection(holdout_patients)) == 0, "Patient overlap between test and holdout!"
        print(f"✓ Verified no patient overlap with holdout set ({len(holdout_slides)} slides, {len(holdout_patients)} patients)")

    return train_slides, val_slides, test_slides, holdout_slides

def create_patient_level_datasets(h5_directory, master_df, val_split=0.2, test_split=0.1, random_state=42,
                                stratify_by_slide_distribution=True, max_iterations=100,
                                min_patches=50, max_patches=1000, random_sampling=True, class_names=None,
                                holdout_slide_names=None, fixed_subsample=False):
    """
    Create train, validation, and test datasets with patient-level splits and patch filtering.

    Args:
        h5_directory (str): Directory containing H5 files
        master_df (pd.DataFrame): DataFrame containing slide_name, MRN, and diagnosis columns
        val_split (float): Fraction of patients for validation
        test_split (float): Fraction of patients for test set
        random_state (int): Random seed for reproducible splits
        stratify_by_slide_distribution (bool): Whether to try to maintain slide-level diagnosis distribution
        max_iterations (int): Maximum iterations to try for balanced splits
        min_patches (int): Minimum number of patches required to include a slide
        max_patches (int): Maximum number of patches to sample from each slide
        random_sampling (bool): Whether to randomly sample patches when > max_patches
        holdout_slide_names (set, optional): Set of slide names to hold out as a separate test set

    Returns:
        tuple: (train_dataset, val_dataset, test_dataset, holdout_dataset)
    """
    train_slides, val_slides, test_slides, holdout_slides = patient_level_split(
        master_df, val_split=val_split, test_split=test_split, random_state=random_state,
        stratify_by_slide_distribution=stratify_by_slide_distribution, max_iterations=max_iterations,
        holdout_slide_names=holdout_slide_names
    )

    train_dataset = FeatureDataset(h5_directory, master_df, allowed_slide_names=train_slides,
                                 min_patches=min_patches, max_patches=max_patches, random_sampling=random_sampling,
                                 class_names=class_names, fixed_subsample=fixed_subsample)
    val_dataset = FeatureDataset(h5_directory, master_df, allowed_slide_names=val_slides,
                               min_patches=min_patches, max_patches=max_patches, random_sampling=random_sampling,
                               class_names=class_names, fixed_subsample=fixed_subsample) if val_slides else None
    test_dataset = FeatureDataset(h5_directory, master_df, allowed_slide_names=test_slides,
                                min_patches=min_patches, max_patches=max_patches, random_sampling=random_sampling,
                                class_names=class_names, fixed_subsample=fixed_subsample) if test_slides else None
    holdout_dataset = FeatureDataset(h5_directory, master_df, allowed_slide_names=holdout_slides,
                                    min_patches=min_patches, max_patches=max_patches, random_sampling=random_sampling,
                                    class_names=class_names, fixed_subsample=fixed_subsample) if holdout_slides else None

    return train_dataset, val_dataset, test_dataset, holdout_dataset

def create_patient_level_dataloaders(h5_directory, master_df, train_batch_size=32,
                                   val_batch_size=1, test_batch_size=1, num_workers=4,
                                   val_split=0.2, test_split=0.1, random_state=42,
                                   stratify_by_slide_distribution=True, max_iterations=100,
                                   min_patches=50, max_patches=1000, random_sampling=True,
                                   use_bag_size_stratification=True, num_bins=4, class_names=None,
                                   holdout_slide_names=None, use_attention_mask=False, fixed_subsample=False):
    """
    Create DataLoaders for train, validation, and test sets with patient-level splits,
    patch filtering, and optional bag size stratification.

    Args:
        h5_directory (str): Directory containing H5 files
        master_df (pd.DataFrame): DataFrame containing slide_name, MRN, and diagnosis columns
        train_batch_size (int): Number of H5 files to process in each training batch (default: 32)
        val_batch_size (int): Number of H5 files to process in each validation batch (default: 1)
        test_batch_size (int): Number of H5 files to process in each test batch (default: 1)
        num_workers (int): Number of worker processes for data loading
        val_split (float): Fraction of patients for validation
        test_split (float): Fraction of patients for test set
        random_state (int): Random seed for reproducible splits
        stratify_by_slide_distribution (bool): Whether to try to maintain slide-level diagnosis distribution
        max_iterations (int): Maximum iterations to try for balanced splits
        min_patches (int): Minimum number of patches required to include a slide
        max_patches (int): Maximum number of patches to sample from each slide
        random_sampling (bool): Whether to randomly sample patches when > max_patches
        use_bag_size_stratification (bool): Whether to use bag size stratified sampling for training
        num_bins (int): Number of bins for bag size stratification
        holdout_slide_names (set, optional): Set of slide names to hold out as a separate test set
            (e.g., pathologist-reviewed slides). These slides and their patients are excluded
            from train/val/test splits.

    Returns:
        tuple: (train_dataloader, val_dataloader, test_dataloader, holdout_dataloader)
    """
    train_dataset, val_dataset, test_dataset, holdout_dataset = create_patient_level_datasets(
        h5_directory, master_df, val_split=val_split, test_split=test_split, random_state=random_state,
        stratify_by_slide_distribution=stratify_by_slide_distribution, max_iterations=max_iterations,
        min_patches=min_patches, max_patches=max_patches, random_sampling=random_sampling,
        class_names=class_names, holdout_slide_names=holdout_slide_names, fixed_subsample=fixed_subsample
    )

    active_collate_fn = collate_fn_with_mask if use_attention_mask else collate_fn

    if use_bag_size_stratification and train_dataset is not None:
        print(f"Using bag size stratified sampling for training with {num_bins} bins (batch_size={train_batch_size})")
        train_batch_sampler = BagSizeStratifiedBatchSampler(
            train_dataset, batch_size=train_batch_size, num_bins=num_bins, shuffle=True, drop_last=True
        )
        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            num_workers=num_workers,
            collate_fn=active_collate_fn
        )
    else:
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=train_batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=active_collate_fn,
            drop_last=True
        )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=active_collate_fn
    ) if val_dataset else None

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=active_collate_fn
    ) if test_dataset else None

    holdout_dataloader = DataLoader(
        holdout_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=active_collate_fn
    ) if holdout_dataset else None

    return train_dataloader, val_dataloader, test_dataloader, holdout_dataloader

def create_feature_dataloader(h5_directory, master_df, batch_size=1, num_workers=4):
    """
    Create a DataLoader for the FeatureDataset with dynamic padding (backward compatibility).
    
    Args:
        h5_directory (str): Directory containing H5 files
        master_df (pd.DataFrame): DataFrame containing diagnosis labels based on slide_name
        batch_size (int): Number of H5 files to process in each batch
        num_workers (int): Number of worker processes for data loading
        
    Returns:
        DataLoader: DataLoader instance for the FeatureDataset with dynamic padding
    """
    dataset = FeatureDataset(h5_directory, master_df)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )

if __name__ == "__main__":
    print("Testing FeatureDataset with Patient-Level Splitting for Multi-Class Classification...")
    print("=" * 80)
    
    master_df_path = "/media/hdd4/ali/projects/core_biopsy_ai/core_biopsy_he_8groups_100each.csv"
    h5_directory = "/media/hdd4/ali/projects/core_biopsy_ai/output_combined/20x_256px_0px_overlap/features_uni_v2"
    
    print("Loading master dataframe...")
    master_df = pd.read_csv(master_df_path)
    print(f"Master dataframe loaded with {len(master_df)} rows")
    print(f"Unique patients (MRN): {master_df['MRN'].nunique()}")
    print(f"Unique slides: {master_df['slide_name'].nunique()}")
    print(f"Unique diagnoses: {master_df['diagnosis'].nunique()}")
    print(f"Diagnosis distribution:")
    print(master_df['diagnosis'].value_counts().sort_index())
    
    print("\n--- Testing Patient-Level Splitting (with test set) ---")
    start_time = time.time()
    
    train_dataloader, val_dataloader, test_dataloader = create_patient_level_dataloaders(
        h5_directory=h5_directory,
        master_df=master_df,
        batch_size=2,
        num_workers=2,
        val_split=0.2,
        test_split=0.1,
        random_state=42,
        stratify_by_slide_distribution=True,
        max_iterations=50
    )
    
    creation_time = time.time() - start_time
    print(f"DataLoader creation time: {creation_time:.3f} seconds")
    
    dataloaders = [
        ("Train", train_dataloader),
        ("Validation", val_dataloader),
        ("Test", test_dataloader)
    ]
    
    for split_name, dataloader in dataloaders:
        if dataloader is None:
            print(f"\n--- {split_name} DataLoader ---")
            print("Dataset is None (as expected)")
            continue
            
        print(f"\n--- {split_name} DataLoader ---")
        print(f"Dataset size: {len(dataloader.dataset)} slides")
        
        print("Loading first 2 batches...")
        for i, (features_batch, diagnosis_batch) in enumerate(dataloader):
            if i >= 2:
                break
                
            print(f"  Batch {i+1}:")
            print(f"    Features shape: {features_batch.shape}")
            print(f"    Diagnosis shape: {diagnosis_batch.shape}")
            print(f"    Diagnosis labels: {diagnosis_batch.tolist()}")
            
            first_sample = features_batch[0]
            non_zero_mask = torch.any(first_sample != 0, dim=1)
            actual_features = torch.sum(non_zero_mask).item()
            print(f"    Actual feature vectors in first sample: {actual_features}")
            
            if hasattr(dataloader.dataset, 'label_to_diagnosis'):
                diagnosis_names = [dataloader.dataset.label_to_diagnosis[label.item()] for label in diagnosis_batch]
                print(f"    Diagnosis names: {diagnosis_names}")
    
    print("\n" + "="*60)
    print("--- Testing Patient-Level Splitting (NO test set, test_split=0) ---")
    start_time = time.time()
    
    train_dataloader_no_test, val_dataloader_no_test, test_dataloader_no_test = create_patient_level_dataloaders(
        h5_directory=h5_directory,
        master_df=master_df,
        batch_size=2,
        num_workers=2,
        val_split=0.3,
        test_split=0.0,
        random_state=42,
        stratify_by_slide_distribution=True,
        max_iterations=50
    )
    
    creation_time = time.time() - start_time
    print(f"DataLoader creation time: {creation_time:.3f} seconds")
    
    dataloaders_no_test = [
        ("Train", train_dataloader_no_test),
        ("Validation", val_dataloader_no_test),
        ("Test", test_dataloader_no_test)
    ]
    
    for split_name, dataloader in dataloaders_no_test:
        if dataloader is None:
            print(f"\n--- {split_name} DataLoader ---")
            print("Dataset is None (as expected for test_split=0)")
            continue
            
        print(f"\n--- {split_name} DataLoader ---")
        print(f"Dataset size: {len(dataloader.dataset)} slides")
        
        print("Loading first batch...")
        for i, (features_batch, diagnosis_batch) in enumerate(dataloader):
            if i >= 1:
                break
                
            print(f"  Batch {i+1}:")
            print(f"    Features shape: {features_batch.shape}")
            print(f"    Diagnosis shape: {diagnosis_batch.shape}")
            print(f"    Diagnosis labels: {diagnosis_batch.tolist()}")
            
            if hasattr(dataloader.dataset, 'label_to_diagnosis'):
                diagnosis_names = [dataloader.dataset.label_to_diagnosis[label.item()] for label in diagnosis_batch]
                print(f"    Diagnosis names: {diagnosis_names}")
            break
    
    print("\n--- Verifying Patient-Level Separation (Both Scenarios) ---")
    
    print("Scenario 1 (with test set):")
    train_slides_1 = set()
    val_slides_1 = set()
    test_slides_1 = set()
    
    for h5_file in train_dataloader.dataset.h5_files:
        slide_name = os.path.basename(h5_file).replace('.h5', '.svs')
        train_slides_1.add(slide_name)
    
    if val_dataloader:
        for h5_file in val_dataloader.dataset.h5_files:
            slide_name = os.path.basename(h5_file).replace('.h5', '.svs')
            val_slides_1.add(slide_name)
    
    if test_dataloader:
        for h5_file in test_dataloader.dataset.h5_files:
            slide_name = os.path.basename(h5_file).replace('.h5', '.svs')
            test_slides_1.add(slide_name)
    
    train_patients_1 = set(master_df[master_df['slide_name'].isin(train_slides_1)]['MRN'])
    val_patients_1 = set(master_df[master_df['slide_name'].isin(val_slides_1)]['MRN'])
    test_patients_1 = set(master_df[master_df['slide_name'].isin(test_slides_1)]['MRN'])
    
    print(f"  Train: {len(train_patients_1)} patients")
    print(f"  Val: {len(val_patients_1)} patients")
    print(f"  Test: {len(test_patients_1)} patients")
    
    print("Scenario 2 (no test set):")
    train_slides_2 = set()
    val_slides_2 = set()
    
    for h5_file in train_dataloader_no_test.dataset.h5_files:
        slide_name = os.path.basename(h5_file).replace('.h5', '.svs')
        train_slides_2.add(slide_name)
    
    if val_dataloader_no_test:
        for h5_file in val_dataloader_no_test.dataset.h5_files:
            slide_name = os.path.basename(h5_file).replace('.h5', '.svs')
            val_slides_2.add(slide_name)
    
    train_patients_2 = set(master_df[master_df['slide_name'].isin(train_slides_2)]['MRN'])
    val_patients_2 = set(master_df[master_df['slide_name'].isin(val_slides_2)]['MRN'])
    
    print(f"  Train: {len(train_patients_2)} patients")
    print(f"  Val: {len(val_patients_2)} patients")
    print(f"  Test: 0 patients (None)")
    
    overlap_1 = len(train_patients_1.intersection(val_patients_1))
    overlap_1_test = len(train_patients_1.intersection(test_patients_1)) + len(val_patients_1.intersection(test_patients_1))
    overlap_2 = len(train_patients_2.intersection(val_patients_2))
    
    print(f"Patient overlaps:")
    print(f"  Scenario 1: Train-Val={overlap_1}, with Test={overlap_1_test}")
    print(f"  Scenario 2: Train-Val={overlap_2}")
    
    if overlap_1 == 0 and overlap_1_test == 0 and overlap_2 == 0:
        print("✓ SUCCESS: No patient overlap in either scenario!")
    else:
        print("✗ ERROR: Patient overlap detected!")
    
    print("\n" + "=" * 80)
    print("Multi-class patient-level splitting test completed!")
    print("✓ Works with test_split > 0 (3-way split)")
    print("✓ Works with test_split = 0 (2-way split)")  
    print("✓ Supports multi-class classification (8 classes)")
    print("✓ Automatically maps diagnosis names to integer labels")
    print("✓ Attempts to balance class distribution across splits")
    print("This approach ensures that all slides from the same patient")
    print("stay in the same split, preventing data leakage in multi-class scenarios.") 
