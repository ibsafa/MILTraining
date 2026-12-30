import torch
import pandas as pd
import numpy as np
import os
from typing import Dict, List, Set, Tuple, Optional, Union
from collections import defaultdict, Counter
import h5py

from .feature_dataset_phase_2 import FeatureDataset


class CaseAwareFeatureDataset(FeatureDataset):
    """
    Extension of FeatureDataset that maintains case-to-slide mappings.

    This dataset can operate in two modes:
    1. Slide-level mode (like original FeatureDataset)
    2. Case-level mode (returns all slides for a case)
    """

    def __init__(self, h5_directory, master_df, case_column='case_id',
                 allowed_slide_names=None, min_patches=50, max_patches=1000,
                 random_sampling=True, mode='slide'):
        """
        Initialize case-aware feature dataset.

        Args:
            h5_directory: Directory containing H5 files
            master_df: DataFrame with slide_name, case_id, and diagnosis columns
            case_column: Column name for case identifiers
            allowed_slide_names: Set of slide names to include (optional)
            min_patches: Minimum number of patches required
            max_patches: Maximum number of patches to sample
            random_sampling: Whether to randomly sample patches
            mode: 'slide' for slide-level iteration, 'case' for case-level iteration
        """
        super().__init__(h5_directory, master_df, allowed_slide_names,
                        min_patches, max_patches, random_sampling)

        self.case_column = case_column
        self.mode = mode

        if case_column not in master_df.columns:
            raise ValueError(f"Case column '{case_column}' not found in master_df")

        self._build_case_mappings(master_df)

        print(f"\nCase-level statistics:")
        print(f"  Total cases: {len(self.case_to_slides)}")
        print(f"  Slides per case (mean): {np.mean(self.slides_per_case):.1f}")
        print(f"  Slides per case (median): {np.median(self.slides_per_case):.1f}")
        print(f"  Min slides per case: {min(self.slides_per_case)}")
        print(f"  Max slides per case: {max(self.slides_per_case)}")

        case_diagnosis_counts = Counter(self.case_to_diagnosis.values())
        print(f"  Cases per diagnosis:")
        for diagnosis, count in sorted(case_diagnosis_counts.items()):
            diagnosis_name = self.label_to_diagnosis[diagnosis]
            print(f"    {diagnosis_name}: {count} cases")

    def _build_case_mappings(self, master_df):
        """Build mappings between cases and slides."""
        actual_slide_names = set()
        for h5_file in self.h5_files:
            filename = os.path.basename(h5_file)
            slide_name = filename.replace('.h5', '.svs')
            actual_slide_names.add(slide_name)

        filtered_df = master_df[master_df['slide_name'].isin(actual_slide_names)]

        self.case_to_slides = defaultdict(list)
        self.case_to_diagnosis = {}
        self.slide_to_case = {}

        for _, row in filtered_df.iterrows():
            case_id = row[self.case_column]
            slide_name = row['slide_name']
            diagnosis = self.diagnosis_to_label[row['diagnosis']]

            self.case_to_slides[case_id].append(slide_name)
            self.slide_to_case[slide_name] = case_id

            if case_id in self.case_to_diagnosis:
                if self.case_to_diagnosis[case_id] != diagnosis:
                    print(f"Warning: Case {case_id} has mixed diagnoses")
            else:
                self.case_to_diagnosis[case_id] = diagnosis

        self.case_to_slides = {case_id: sorted(slides)
                              for case_id, slides in self.case_to_slides.items()}

        self.slides_per_case = [len(slides) for slides in self.case_to_slides.values()]
        self.case_ids = list(self.case_to_slides.keys())

    def set_mode(self, mode: str):
        """Set dataset mode: 'slide' or 'case'."""
        if mode not in ['slide', 'case']:
            raise ValueError("Mode must be 'slide' or 'case'")
        self.mode = mode

    def __len__(self):
        if self.mode == 'slide':
            return super().__len__()
        else:
            return len(self.case_ids)

    def __getitem__(self, idx):
        if self.mode == 'slide':
            return super().__getitem__(idx)
        else:
            return self._get_case_item(idx)

    def _get_case_item(self, idx):
        """Get all slides for a case."""
        case_id = self.case_ids[idx]
        slide_names = self.case_to_slides[case_id]
        case_diagnosis = self.case_to_diagnosis[case_id]

        case_features = []
        case_metadata = []

        for slide_name in slide_names:
            h5_filename = slide_name.replace('.svs', '.h5')
            h5_file = None

            for full_path in self.h5_files:
                if os.path.basename(full_path) == h5_filename:
                    h5_file = full_path
                    break

            if h5_file is None:
                continue

            with h5py.File(h5_file, 'r') as f:
                features = f['features'][:]
                features = torch.from_numpy(features)

                num_patches = features.shape[0]
                if self.random_sampling and num_patches > self.max_patches:
                    rng = np.random.RandomState(seed=hash((self.epoch, slide_name)) % (2**32))
                    patch_indices = rng.choice(num_patches, size=self.max_patches, replace=False)
                    features = features[patch_indices]

                case_features.append(features)
                case_metadata.append({
                    'slide_name': slide_name,
                    'h5_file': h5_file,
                    'num_patches': features.shape[0],
                    'original_patches': num_patches
                })

        return {
            'case_id': case_id,
            'features': case_features,
            'diagnosis': case_diagnosis,
            'slide_metadata': case_metadata,
            'num_slides': len(case_features)
        }

    def get_case_by_id(self, case_id):
        """Get case data by case ID."""
        if case_id not in self.case_to_slides:
            raise ValueError(f"Case {case_id} not found")

        idx = self.case_ids.index(case_id)
        return self._get_case_item(idx)

    def get_slide_case_mapping(self) -> Dict[str, str]:
        """Return mapping from slide name to case ID."""
        return self.slide_to_case.copy()

    def get_case_slide_mapping(self) -> Dict[str, List[str]]:
        """Return mapping from case ID to list of slide names."""
        return dict(self.case_to_slides)

    def get_cases_by_diagnosis(self, diagnosis: Union[str, int]) -> List[str]:
        """Get list of case IDs for a given diagnosis."""
        if isinstance(diagnosis, str):
            if diagnosis not in self.diagnosis_to_label:
                raise ValueError(f"Diagnosis '{diagnosis}' not found")
            diagnosis_label = self.diagnosis_to_label[diagnosis]
        else:
            diagnosis_label = diagnosis

        return [case_id for case_id, case_diag in self.case_to_diagnosis.items()
                if case_diag == diagnosis_label]

    def split_cases_by_patient(self, patient_column='MRN', master_df=None,
                              val_split=0.2, test_split=0.1, random_state=42) -> Tuple[Set[str], Set[str], Set[str]]:
        """
        Split cases by patient to avoid data leakage.

        Args:
            patient_column: Column name for patient identifiers
            master_df: Original master DataFrame (if not provided, uses slide names only)
            val_split: Fraction for validation
            test_split: Fraction for test
            random_state: Random seed

        Returns:
            (train_case_ids, val_case_ids, test_case_ids)
        """
        if master_df is None:
            from sklearn.model_selection import train_test_split

            case_ids = list(self.case_ids)
            if test_split > 0:
                train_val_cases, test_cases = train_test_split(
                    case_ids, test_size=test_split, random_state=random_state
                )
                if val_split > 0:
                    val_size_adj = val_split / (1 - test_split)
                    train_cases, val_cases = train_test_split(
                        train_val_cases, test_size=val_size_adj, random_state=random_state
                    )
                else:
                    train_cases, val_cases = train_val_cases, []
            else:
                if val_split > 0:
                    train_cases, val_cases = train_test_split(
                        case_ids, test_size=val_split, random_state=random_state
                    )
                    test_cases = []
                else:
                    train_cases, val_cases, test_cases = case_ids, [], []

            return set(train_cases), set(val_cases), set(test_cases)

        if patient_column not in master_df.columns:
            raise ValueError(f"Patient column '{patient_column}' not found in master_df")

        case_to_patient = {}
        for case_id in self.case_ids:
            slide_names = self.case_to_slides[case_id]
            case_df = master_df[master_df['slide_name'].isin(slide_names)]
            if not case_df.empty:
                patients = case_df[patient_column].unique()
                if len(patients) == 1:
                    case_to_patient[case_id] = patients[0]
                else:
                    print(f"Warning: Case {case_id} spans multiple patients: {patients}")
                    case_to_patient[case_id] = patients[0]

        unique_patients = list(set(case_to_patient.values()))

        from sklearn.model_selection import train_test_split
        if test_split > 0:
            train_val_patients, test_patients = train_test_split(
                unique_patients, test_size=test_split, random_state=random_state
            )
            if val_split > 0:
                val_size_adj = val_split / (1 - test_split)
                train_patients, val_patients = train_test_split(
                    train_val_patients, test_size=val_size_adj, random_state=random_state
                )
            else:
                train_patients, val_patients = train_val_patients, []
        else:
            if val_split > 0:
                train_patients, val_patients = train_test_split(
                    unique_patients, test_size=val_split, random_state=random_state
                )
                test_patients = []
            else:
                train_patients, val_patients, test_patients = unique_patients, [], []

        train_cases = {case_id for case_id, patient in case_to_patient.items() if patient in train_patients}
        val_cases = {case_id for case_id, patient in case_to_patient.items() if patient in val_patients}
        test_cases = {case_id for case_id, patient in case_to_patient.items() if patient in test_patients}

        print(f"Patient-level case splitting:")
        print(f"  Train: {len(train_patients)} patients, {len(train_cases)} cases")
        print(f"  Val: {len(val_patients)} patients, {len(val_cases)} cases")
        print(f"  Test: {len(test_patients)} patients, {len(test_cases)} cases")

        return train_cases, val_cases, test_cases


def create_case_level_data_for_evaluation(dataset: CaseAwareFeatureDataset,
                                        case_ids: Optional[List[str]] = None) -> Dict:
    """
    Create case-level data structure suitable for evaluation.

    Args:
        dataset: CaseAwareFeatureDataset instance
        case_ids: List of case IDs to include (None = all cases)

    Returns:
        Dict mapping case_id to {'features': List[torch.Tensor], 'label': int}
    """
    if case_ids is None:
        case_ids = dataset.case_ids

    case_data = {}

    original_mode = dataset.mode
    dataset.set_mode('case')

    for case_id in case_ids:
        try:
            case_item = dataset.get_case_by_id(case_id)
            case_data[case_id] = {
                'features': case_item['features'],
                'label': case_item['diagnosis']
            }
        except Exception as e:
            print(f"Warning: Could not load case {case_id}: {e}")
            continue

    dataset.set_mode(original_mode)

    return case_data


def load_case_mapping_from_csv(csv_path: str, slide_column: str = 'slide_name',
                              case_column: str = 'case_id') -> Dict[str, List[str]]:
    """
    Load case-to-slide mapping from CSV file.

    Args:
        csv_path: Path to CSV file
        slide_column: Column name for slide identifiers
        case_column: Column name for case identifiers

    Returns:
        Dict mapping case_id to list of slide_names
    """
    df = pd.read_csv(csv_path)

    if slide_column not in df.columns or case_column not in df.columns:
        raise ValueError(f"Required columns {slide_column}, {case_column} not found in CSV")

    case_mapping = defaultdict(list)
    for _, row in df.iterrows():
        case_id = row[case_column]
        slide_name = row[slide_column]
        case_mapping[case_id].append(slide_name)

    return dict(case_mapping)
