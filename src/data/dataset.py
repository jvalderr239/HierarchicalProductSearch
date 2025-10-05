"""
Dataset Module

Custom dataset classes for hierarchical classification.
Includes:
- HierarchicalDataset: basic tensor-based dataset
- ProductCatalogDataset: loads features and hierarchical labels from CSV
- create_dataloaders: splits datasets into train/val/test loaders
- BalancedBatchSampler: sampler for balanced mini-batches
"""

from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


class HierarchicalDataset(Dataset):
    """
    Dataset for hierarchical classification with multiple label levels.

    Args:
        features: Product features [num_samples, feature_dim]
        labels: List of labels at each hierarchy level [num_samples] for each level
        hierarchy_names: Optional names for each level's classes
        transform: Optional transform to apply to features

    Example:
        >>> features = np.random.randn(1000, 512)
        >>> labels = [
        ...     np.random.randint(0, 10, 1000),   # Level 0
        ...     np.random.randint(0, 50, 1000),   # Level 1
        ...     np.random.randint(0, 200, 1000)   # Level 2
        ... ]
        >>> dataset = HierarchicalDataset(features, labels)
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: List[np.ndarray],
        hierarchy_names: Optional[List[List[str]]] = None,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        assert len(features) == len(labels[0]), "Features and labels must have same length"

        self.features: torch.FloatTensor = torch.FloatTensor(features)
        self.labels: List[torch.LongTensor] = [torch.LongTensor(label) for label in labels]
        self.hierarchy_names: Optional[List[List[str]]] = hierarchy_names
        self.transform = transform
        self.num_levels: int = len(labels)

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Get a single sample.

        Returns:
            Tuple of (features, [label_level_0, label_level_1, ...])
        """
        features = self.features[idx]
        labels = [label[idx] for label in self.labels]

        if self.transform is not None:
            features = self.transform(features)

        return features, labels

    def get_class_counts(self) -> List[Dict[int, int]]:
        """
        Compute class distribution at each hierarchy level.

        Returns:
            List of dicts mapping class_id -> count per level
        """
        counts: List[Dict[int, int]] = []
        for level_labels in self.labels:
            unique, counts_array = torch.unique(level_labels, return_counts=True)
            counts_dict = {int(u): int(c) for u, c in zip(unique, counts_array)}
            counts.append(counts_dict)
        return counts

    def get_class_weights(self) -> List[torch.Tensor]:
        """
        Calculate inverse-frequency weights per level for handling class imbalance.

        Returns:
            List of tensors [num_classes_level_i] containing weights
        """
        weights: List[torch.Tensor] = []
        for level_labels in self.labels:
            unique, counts = torch.unique(level_labels, return_counts=True)
            num_classes = len(unique)
            class_weights = torch.zeros(num_classes)
            total_samples = len(level_labels)
            for cls, count in zip(unique, counts):
                class_weights[cls] = total_samples / (num_classes * count)
            weights.append(class_weights)
        return weights


class ProductCatalogDataset(Dataset):
    """
    Dataset for hierarchical product catalog data loaded from CSV.

    Args:
        csv_path: Path to CSV file
        feature_columns: Columns to use as features
        hierarchy_columns: Columns for hierarchy labels (in order)
        transform: Optional feature transform

    Example CSV format:
        product_id,feature_1,feature_2,...,department,category,subcategory
        1,0.5,0.3,...,Electronics,Phones,Smartphones
    """

    def __init__(
        self,
        csv_path: str,
        feature_columns: List[str],
        hierarchy_columns: List[str],
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):  # pylint: disable: too-many-instance-attributes
        self.df = pd.read_csv(csv_path)
        self.feature_columns = feature_columns
        self.hierarchy_columns = hierarchy_columns
        self.transform = transform

        self.label_encoders: List[Dict[str, int]] = []
        self.label_decoders: List[Dict[int, str]] = []

        for col in hierarchy_columns:
            unique_labels = sorted(self.df[col].unique())
            encoder = {label: idx for idx, label in enumerate(unique_labels)}
            decoder = {idx: label for label, idx in encoder.items()}
            self.label_encoders.append(encoder)
            self.label_decoders.append(decoder)

        self.features: torch.FloatTensor = torch.FloatTensor(self.df[feature_columns].values)
        self.labels: List[torch.LongTensor] = [
            torch.LongTensor([encoder[label] for label in self.df[col]])
            for encoder, col in zip(self.label_encoders, hierarchy_columns)
        ]

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        features = self.features[idx]
        labels = [label[idx] for label in self.labels]
        if self.transform is not None:
            features = self.transform(features)
        return features, labels

    def decode_labels(self, encoded_labels: List[int]) -> List[str]:
        """
        Convert encoded label indices back to original string labels.

        Returns:
            List of label strings
        """
        return [decoder[label] for decoder, label in zip(self.label_decoders, encoded_labels)]

    def get_hierarchy_info(self) -> Dict:
        """
        Get metadata about the hierarchy.

        Returns:
            Dictionary with number of levels, level names, class counts, and class names
        """
        return {
            "num_levels": len(self.hierarchy_columns),
            "level_names": self.hierarchy_columns,
            "num_classes": [len(encoder) for encoder in self.label_encoders],
            "class_names": [list(decoder.values()) for decoder in self.label_decoders],
        }


def create_dataloaders(  # pylint: --disable: too-many-positional-arguments
    dataset: HierarchicalDataset,
    batch_size: int = 32,
    train_split: float = 0.8,
    val_split: float = 0.1,
    num_workers: int = 4,
    seed: int = 42,
) -> Dict[str, DataLoader]:
    """
    Create train/val/test dataloaders from a hierarchical dataset.

    Args:
        dataset: A PyTorch Dataset returning (features, [labels per level])
        batch_size: Batch size
        train_split: Fraction for training
        val_split: Fraction for validation
        num_workers: DataLoader workers
        seed: Random seed

    Returns:
        Dictionary with 'train', 'val', 'test' DataLoaders
    """
    torch.manual_seed(seed)
    dataset_size = len(dataset)
    train_size = int(train_split * dataset_size)
    val_size = int(val_split * dataset_size)
    test_size = dataset_size - train_size - val_size

    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size, test_size], generator=torch.Generator().manual_seed(seed)
    )

    dataloaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
    }

    return dataloaders


class BalancedBatchSampler(Sampler):
    """
    Sampler that creates balanced batches for imbalanced datasets.

    Args:
        labels: Tensor of class labels
        batch_size: Desired batch size
        samples_per_class: Number of samples per class in a batch
    """

    def __init__(
        self, labels: torch.Tensor, batch_size: int, samples_per_class: Optional[int] = None
    ):
        super().__init__()
        self.labels: torch.Tensor = labels
        self.batch_size: int = batch_size
        self.class_indices: Dict[int, List[int]] = {}

        # Group indices by class
        for idx, label in enumerate(labels):
            label_int = int(label)
            if label_int not in self.class_indices:
                self.class_indices[label_int] = []
            self.class_indices[label_int].append(idx)

        self.num_classes = len(self.class_indices)
        self.samples_per_class = samples_per_class or (batch_size // self.num_classes)

    def __iter__(self):
        """
        Yield balanced batches across classes.

        Each batch contains `samples_per_class` examples per class (or as close as possible),
        shuffled within each class.
        """
        # Shuffle indices within each class
        for indices in self.class_indices.values():
            np.random.shuffle(indices)

        # Create iterators for each class
        class_iters: Dict[int, Iterator[int]] = {
            label: iter(indices) for label, indices in self.class_indices.items()
        }

        # Compute maximum number of batches
        min_class_len = min(len(indices) for indices in self.class_indices.values())
        max_batches = (min_class_len * self.num_classes) // self.batch_size

        for _ in range(max_batches):
            batch: List[int] = []

            for cls, _ in self.class_indices.items():
                for _ in range(self.samples_per_class):
                    try:
                        batch.append(next(class_iters[cls]))
                    except StopIteration:
                        # Reshuffle and reset iterator
                        np.random.shuffle(self.class_indices[cls])
                        class_iters[cls] = iter(self.class_indices[cls])
                        batch.append(
                            next(class_iters[cls])
                        )  # pylint: disable=stop-iteration-return

                    if len(batch) >= self.batch_size:
                        break
                if len(batch) >= self.batch_size:
                    break

            yield batch[: self.batch_size]

    def __len__(self) -> int:
        """Approximate number of batches."""
        min_samples = min(len(indices) for indices in self.class_indices.values())
        return (min_samples * self.num_classes) // self.batch_size
