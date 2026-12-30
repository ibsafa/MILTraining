import torch
from torch.utils.data import Dataset, DataLoader
import h5py
import glob
import os
import torch.nn.functional as F
import pandas as pd
import time
import numpy as np
from sklearn.model_selection import train_test_split

class FeatureDataset(Dataset):
    def __init__(self, h5_directory, master_df, allowed_slide_names=None):
        """
        Dataset for loading features from H5 files.
        
        Args:
            h5_directory (str): Directory containing H5 files
            master_df (pd.DataFrame): DataFrame containing diagnosis labels based on slide_name
            allowed_slide_names (set, optional): Set of slide names to include. If None, includes all slides in master_df.
        """
        self.label_dict = dict(zip(master_df['slide_name'], 
                                 (master_df['DIAGNOSIS'].str.lower() == 'positive').astype(int)))
        
        all_h5_files = glob.glob(os.path.join(h5_directory, '*.h5'))
        if not all_h5_files:
            raise ValueError(f"No H5 files found in {h5_directory}")
        
        self.h5_files = []
        available_slide_names = set(master_df['slide_name'])
        
        if allowed_slide_names is not None:
            available_slide_names = available_slide_names.intersection(allowed_slide_names)
        
        for h5_file in all_h5_files:
            filename = os.path.basename(h5_file)
            slide_name = filename.replace('.h5', '.svs')
            
            if slide_name in available_slide_names:
                self.h5_files.append(h5_file)
        
        if not self.h5_files:
            raise ValueError(f"No H5 files found that match slide_names in master_df")
        
        print(f"Found {len(self.h5_files)} H5 files matching master_df out of {len(all_h5_files)} total H5 files")
        
    def __len__(self):
        return len(self.h5_files)
    
    def __getitem__(self, idx):
        h5_file = self.h5_files[idx]
        filename = os.path.basename(h5_file)
        slide_name = filename.replace('.h5', '.svs')
        diagnosis = self.label_dict[slide_name]
        
        with h5py.File(h5_file, 'r') as f:
            features = f['features'][:]
            features = torch.from_numpy(features)
            
            return features, diagnosis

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

def patient_level_split(master_df, val_split=0.2, test_split=0.1, random_state=42, 
                       stratify_by_slide_distribution=True, max_iterations=100):
    """
    Split the dataset at the patient level to avoid data leakage.
    
    Args:
        master_df (pd.DataFrame): DataFrame containing slide_name, MRN, and DIAGNOSIS columns
        val_split (float): Fraction of patients for validation
        test_split (float): Fraction of patients for test set
        random_state (int): Random seed for reproducible splits
        stratify_by_slide_distribution (bool): Whether to try to maintain slide-level diagnosis distribution
        max_iterations (int): Maximum iterations to try for balanced splits
        
    Returns:
        tuple: (train_slides, val_slides, test_slides) - sets of slide names for each split
    """
    patient_diagnosis_stats = master_df.groupby('MRN')['DIAGNOSIS'].agg(['nunique', 'count']).reset_index()
    patient_diagnosis_stats.columns = ['MRN', 'unique_diagnoses', 'slide_count']
    
    mixed_diagnosis_patients = patient_diagnosis_stats[patient_diagnosis_stats['unique_diagnoses'] > 1]['MRN'].tolist()
    consistent_diagnosis_patients = patient_diagnosis_stats[patient_diagnosis_stats['unique_diagnoses'] == 1]['MRN'].tolist()
    
    print(f"Total patients: {len(patient_diagnosis_stats)}")
    print(f"Patients with consistent diagnoses: {len(consistent_diagnosis_patients)}")
    print(f"Patients with mixed diagnoses: {len(mixed_diagnosis_patients)}")
    
    slide_diagnosis_counts = master_df['DIAGNOSIS'].value_counts()
    total_slides = len(master_df)
    target_positive_ratio = slide_diagnosis_counts.get('positive', 0) / total_slides
    
    print(f"Slide-level diagnosis distribution:")
    print(slide_diagnosis_counts)
    print(f"Target positive ratio: {target_positive_ratio:.3f}")
    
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
        print("Attempting to balance slide-level diagnosis distribution...")
        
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
            
            train_pos_ratio = (train_slides_temp['DIAGNOSIS'] == 'positive').mean() if len(train_slides_temp) > 0 else 0
            val_pos_ratio = (val_slides_temp['DIAGNOSIS'] == 'positive').mean() if len(val_slides_temp) > 0 else target_positive_ratio
            
            balance_score = (abs(train_pos_ratio - target_positive_ratio) + 
                           abs(val_pos_ratio - target_positive_ratio))
            
            if test_split > 0:
                test_pos_ratio = (test_slides_temp['DIAGNOSIS'] == 'positive').mean() if len(test_slides_temp) > 0 else 0
                balance_score += abs(test_pos_ratio - target_positive_ratio)
            
            if balance_score < best_balance_score:
                best_balance_score = balance_score
                best_split = (train_patients, val_patients, test_patients)
                
                threshold = 0.05 if test_split > 0 else 0.04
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
    print(f"Train: {train_df['DIAGNOSIS'].value_counts().to_dict()} (pos ratio: {(train_df['DIAGNOSIS'] == 'positive').mean():.3f})")
    if len(val_df) > 0:
        print(f"Val: {val_df['DIAGNOSIS'].value_counts().to_dict()} (pos ratio: {(val_df['DIAGNOSIS'] == 'positive').mean():.3f})")
    if len(test_df) > 0:
        print(f"Test: {test_df['DIAGNOSIS'].value_counts().to_dict()} (pos ratio: {(test_df['DIAGNOSIS'] == 'positive').mean():.3f})")
    
    train_patient_set = set(master_df[master_df['slide_name'].isin(train_slides)]['MRN'])
    val_patient_set = set(master_df[master_df['slide_name'].isin(val_slides)]['MRN'])
    test_patient_set = set(master_df[master_df['slide_name'].isin(test_slides)]['MRN'])
    
    assert len(train_patient_set.intersection(val_patient_set)) == 0, "Patient overlap between train and val!"
    if test_slides:
        assert len(train_patient_set.intersection(test_patient_set)) == 0, "Patient overlap between train and test!"
        assert len(val_patient_set.intersection(test_patient_set)) == 0, "Patient overlap between val and test!"
    
    print("✓ Verified no patient overlap between splits")
    
    return train_slides, val_slides, test_slides

def create_patient_level_datasets(h5_directory, master_df, val_split=0.2, test_split=0.1, random_state=42,
                                stratify_by_slide_distribution=True, max_iterations=100):
    """
    Create train, validation, and test datasets with patient-level splits.
    
    Args:
        h5_directory (str): Directory containing H5 files
        master_df (pd.DataFrame): DataFrame containing slide_name, MRN, and DIAGNOSIS columns
        val_split (float): Fraction of patients for validation
        test_split (float): Fraction of patients for test set
        random_state (int): Random seed for reproducible splits
        stratify_by_slide_distribution (bool): Whether to try to maintain slide-level diagnosis distribution
        max_iterations (int): Maximum iterations to try for balanced splits
        
    Returns:
        tuple: (train_dataset, val_dataset, test_dataset)
    """
    train_slides, val_slides, test_slides = patient_level_split(
        master_df, val_split=val_split, test_split=test_split, random_state=random_state,
        stratify_by_slide_distribution=stratify_by_slide_distribution, max_iterations=max_iterations
    )
    
    train_dataset = FeatureDataset(h5_directory, master_df, allowed_slide_names=train_slides)
    val_dataset = FeatureDataset(h5_directory, master_df, allowed_slide_names=val_slides) if val_slides else None
    test_dataset = FeatureDataset(h5_directory, master_df, allowed_slide_names=test_slides) if test_slides else None
    
    return train_dataset, val_dataset, test_dataset

def create_patient_level_dataloaders(h5_directory, master_df, batch_size=1, num_workers=4, 
                                   val_split=0.2, test_split=0.1, random_state=42,
                                   stratify_by_slide_distribution=True, max_iterations=100):
    """
    Create DataLoaders for train, validation, and test sets with patient-level splits.
    
    Args:
        h5_directory (str): Directory containing H5 files
        master_df (pd.DataFrame): DataFrame containing slide_name, MRN, and DIAGNOSIS columns
        batch_size (int): Number of H5 files to process in each batch
        num_workers (int): Number of worker processes for data loading
        val_split (float): Fraction of patients for validation
        test_split (float): Fraction of patients for test set
        random_state (int): Random seed for reproducible splits
        stratify_by_slide_distribution (bool): Whether to try to maintain slide-level diagnosis distribution
        max_iterations (int): Maximum iterations to try for balanced splits
        
    Returns:
        tuple: (train_dataloader, val_dataloader, test_dataloader)
    """
    train_dataset, val_dataset, test_dataset = create_patient_level_datasets(
        h5_directory, master_df, val_split=val_split, test_split=test_split, random_state=random_state,
        stratify_by_slide_distribution=stratify_by_slide_distribution, max_iterations=max_iterations
    )
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    ) if val_dataset else None
    
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    ) if test_dataset else None
    
    return train_dataloader, val_dataloader, test_dataloader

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
    print("Testing FeatureDataset with Patient-Level Splitting...")
    print("=" * 60)
    
    master_df_path = "/media/hddC3/ali/skinAI_phase_2/llm_filtering/llm_new_pos_neg_w_classification_neither_removed.csv"
    h5_directory = "/media/hddC3/ali/skinAI_phase_2/output_combined/20x_224px_0px_overlap/features_uni_v1"
    
    print("Loading master dataframe...")
    master_df = pd.read_csv(master_df_path)
    print(f"Master dataframe loaded with {len(master_df)} rows")
    print(f"Unique patients (MRN): {master_df['MRN'].nunique()}")
    print(f"Unique slides: {master_df['slide_name'].nunique()}")
    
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
            print(f"    Diagnosis values: {diagnosis_batch.tolist()}")
            
            first_sample = features_batch[0]
            non_zero_mask = torch.any(first_sample != 0, dim=1)
            actual_features = torch.sum(non_zero_mask).item()
            print(f"    Actual feature vectors in first sample: {actual_features}")
    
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
            print(f"    Diagnosis values: {diagnosis_batch.tolist()}")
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
    
    print("\n" + "=" * 60)
    print("Patient-level splitting test completed!")
    print("✓ Works with test_split > 0 (3-way split)")
    print("✓ Works with test_split = 0 (2-way split)")  
    print("This approach ensures that all slides from the same patient")
    print("stay in the same split, preventing data leakage.") 
