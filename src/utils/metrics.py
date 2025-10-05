"""
Metrics Module

Evaluation metrics for hierarchical classification.
"""

from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


class HierarchicalMetrics:
    """
    Compute evaluation metrics for hierarchical classification.

    Tracks accuracy, precision, recall, F1 at each hierarchy level.

    Args:
        num_classes_per_level: Number of classes at each level
    """

    def __init__(self, num_classes_per_level: List[int]):
        self.num_classes_per_level = num_classes_per_level
        self.num_levels = len(num_classes_per_level)

        self.predictions: List[List[int]] = [[] for _ in range(self.num_levels)]
        self.targets: List[List[int]] = [[] for _ in range(self.num_levels)]

    def reset(self) -> None:
        """Reset all metrics."""
        self.predictions = [[] for _ in range(self.num_levels)]
        self.targets = [[] for _ in range(self.num_levels)]

    def update(self, predictions: List[torch.Tensor], targets: List[torch.Tensor]):
        """
        Update metrics with batch predictions.

        Args:
            predictions: List of prediction logits at each level
            targets: List of ground truth labels at each level
        """
        for level, (pred, target) in enumerate(zip(predictions, targets)):
            # Get predicted classes
            pred_classes = torch.argmax(pred, dim=-1)

            # Store predictions and targets
            self.predictions[level].extend(pred_classes.cpu().numpy().tolist())
            self.targets[level].extend(target.cpu().numpy().tolist())

    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics.

        Returns:
            Dictionary of metric names and values
        """
        metrics = {}

        for level in range(self.num_levels):
            preds = np.array(self.predictions[level])
            targets = np.array(self.targets[level])

            # Accuracy
            acc = accuracy_score(targets, preds)
            metrics[f"accuracy_level_{level}"] = acc

            # Precision, Recall, F1
            precision, recall, f1, _ = precision_recall_fscore_support(
                targets, preds, average="weighted", zero_division=0
            )

            metrics[f"precision_level_{level}"] = precision
            metrics[f"recall_level_{level}"] = recall
            metrics[f"f1_level_{level}"] = f1

        # Overall accuracy (all levels correct)
        hierarchical_acc = self._compute_hierarchical_accuracy()
        metrics["hierarchical_accuracy"] = hierarchical_acc

        return metrics

    def _compute_hierarchical_accuracy(self) -> float:
        """
        Compute strict hierarchical accuracy.
        Sample is correct only if ALL levels are predicted correctly.
        """
        if len(self.predictions[0]) == 0:
            return 0.0

        num_samples = len(self.predictions[0])
        correct = 0

        for i in range(num_samples):
            all_correct = all(
                self.predictions[level][i] == self.targets[level][i]
                for level in range(self.num_levels)
            )
            if all_correct:
                correct += 1

        return correct / num_samples

    def get_confusion_matrices(self) -> List[np.ndarray]:
        """Get confusion matrix for each level."""
        matrices = []
        for level in range(self.num_levels):
            preds = np.array(self.predictions[level])
            targets = np.array(self.targets[level])
            cm = confusion_matrix(targets, preds, labels=range(self.num_classes_per_level[level]))
            matrices.append(cm)
        return matrices

    def compute_per_class_metrics(self, level: int) -> Dict[int, Dict[str, float]]:
        """
        Compute per-class metrics for a specific level.

        Args:
            level: Hierarchy level

        Returns:
            Dictionary mapping class_id to metrics
        """
        preds = np.array(self.predictions[level])
        targets = np.array(self.targets[level])

        precision, recall, f1, support = precision_recall_fscore_support(
            targets, preds, labels=range(self.num_classes_per_level[level]), zero_division=0
        )

        per_class = {}
        for cls_id in range(self.num_classes_per_level[level]):
            per_class[cls_id] = {
                "precision": float(precision[cls_id]),
                "recall": float(recall[cls_id]),
                "f1": float(f1[cls_id]),
                "support": int(support[cls_id]),
            }

        return per_class


class HierarchicalConsistencyMetric:
    """
    Measure consistency between hierarchical predictions.

    Checks if child predictions are consistent with parent predictions
    based on the hierarchy structure.
    """

    def __init__(self, hierarchy_matrix: torch.Tensor):
        """
        Args:
            hierarchy_matrix: Binary matrix [num_child, num_parent] encoding relationships
        """
        self.hierarchy_matrix = hierarchy_matrix.cpu().numpy()
        self.reset()

    def reset(self):
        """Reset metrics."""
        self.parent_preds = []
        self.child_preds = []

    def update(self, parent_predictions: torch.Tensor, child_predictions: torch.Tensor):
        """
        Update with batch of predictions.

        Args:
            parent_predictions: Parent level predictions [batch, num_parent]
            child_predictions: Child level predictions [batch, num_child]
        """
        parent_classes = torch.argmax(parent_predictions, dim=-1).cpu().numpy()
        child_classes = torch.argmax(child_predictions, dim=-1).cpu().numpy()

        self.parent_preds.extend(parent_classes)
        self.child_preds.extend(child_classes)

    def compute(self) -> float:
        """
        Compute consistency score.

        Returns:
            Fraction of predictions that are hierarchically consistent
        """
        if len(self.parent_preds) == 0:
            return 0.0

        consistent = 0
        total = len(self.parent_preds)

        for parent_cls, child_cls in zip(self.parent_preds, self.child_preds):
            # Check if child belongs to predicted parent
            if self.hierarchy_matrix[child_cls, parent_cls] == 1:
                consistent += 1

        return consistent / total
