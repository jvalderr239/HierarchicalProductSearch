"""
Hierarchical Loss Functions

Custom loss functions that enforce parent-child consistency in hierarchical classification.
"""

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn


class HierarchicalLoss(nn.Module):
    """
    Custom loss function for hierarchical classification.

    Combines standard cross-entropy loss with a hierarchical consistency penalty
    that ensures child predictions are consistent with parent predictions.

    Loss formulation:
        L_total = Σ L_ce(pred_i, target_i) + α * L_hierarchy

    where L_hierarchy penalizes inconsistent predictions across levels using
    KL-divergence between parent predictions and aggregated child predictions.

    Args:
        hierarchy_matrix: Binary matrix [num_child, num_parent] encoding
                         parent-child relationships. Entry (i,j) = 1 if
                         child i belongs to parent j.
        alpha: Weight for hierarchical consistency loss
        class_weights: Optional per-class weights for imbalanced datasets
        label_smoothing: Label smoothing factor for regularization

    Example:
        >>> # 10 parents, 50 children
        >>> hierarchy = torch.zeros(50, 10)
        >>> for i in range(10):
        ...     hierarchy[i*5:(i+1)*5, i] = 1  # Each parent has 5 children
        >>> loss_fn = HierarchicalLoss(hierarchy, alpha=0.3)
        >>> predictions = [pred_level_0, pred_level_1]  # Logits
        >>> targets = [target_level_0, target_level_1]  # Class indices
        >>> loss = loss_fn(predictions, targets)
    """

    def __init__(
        self,
        hierarchy_matrix: torch.Tensor,
        alpha: float = 0.3,
        class_weights: Optional[List[torch.Tensor]] = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()

        self.register_buffer("hierarchy_matrix", hierarchy_matrix)
        self.alpha = alpha
        self.label_smoothing = label_smoothing

        # Store class weights for each level
        if class_weights is not None:
            for i, weights in enumerate(class_weights):
                self.register_buffer(f"class_weights_{i}", weights)
        self.class_weights = class_weights

    def forward(
        self,
        predictions: List[torch.Tensor],
        targets: List[torch.Tensor],
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Calculate hierarchical loss.

        Args:
            predictions: List of predictions at each level [batch, num_classes_i]
            targets: List of ground truth labels at each level [batch]
            weights: Optional sample weights [batch]

        Returns:
            Scalar loss value as a tensor
        """
        total_loss: torch.Tensor = torch.tensor(0.0, device=predictions[0].device)

        # Cross-entropy loss at each level
        for i, (pred, target) in enumerate(zip(predictions, targets)):
            class_weight = getattr(self, f"class_weights_{i}", None) if self.class_weights else None

            ce_loss = F.cross_entropy(
                pred,
                target,
                weight=class_weight,
                label_smoothing=self.label_smoothing,
                reduction="none",
            )

            if weights is not None:
                ce_loss = ce_loss * weights

            total_loss = total_loss + ce_loss.mean()

        # Hierarchical consistency loss
        if len(predictions) > 1 and self.alpha > 0:
            hierarchy_loss = self._compute_hierarchy_loss(predictions)
            total_loss = total_loss + self.alpha * hierarchy_loss

        return total_loss

    def _compute_hierarchy_loss(self, predictions: List[torch.Tensor]) -> torch.Tensor:
        """
        Compute hierarchical consistency loss using KL divergence.

        The loss ensures that child class probabilities, when aggregated to
        parent level, match the parent class probabilities.
        """
        hierarchy_loss: torch.Tensor = torch.tensor(0.0, device=predictions[0].device)
        num_pairs: int = 0

        for i in range(len(predictions) - 1):
            # Get parent and child predictions
            parent_pred = predictions[i]
            child_pred = predictions[i + 1]

            # Convert to probabilities
            parent_prob = F.softmax(parent_pred, dim=-1)
            child_prob = F.softmax(child_pred, dim=-1)

            # Aggregate child probabilities to parent level
            expected_parent = torch.matmul(child_prob, self.hierarchy_matrix)

            # Normalize to ensure valid probability distribution
            expected_parent = expected_parent / (expected_parent.sum(dim=-1, keepdim=True) + 1e-8)

            # KL divergence: D_KL(parent || expected_parent)
            kl_loss = F.kl_div(parent_prob.log(), expected_parent, reduction="batchmean")

            hierarchy_loss = hierarchy_loss + kl_loss
            num_pairs += 1

        if num_pairs == 0:
            return torch.tensor(0.0, device=predictions[0].device)

        return hierarchy_loss / num_pairs

    def get_level_losses(
        self, predictions: List[torch.Tensor], targets: List[torch.Tensor]
    ) -> Dict[str, float]:
        """
        Get separate loss values for each level (for monitoring).

        Returns:
            Dictionary with keys 'level_0', 'level_1', ..., 'hierarchy'
        """
        losses: Dict[str, float] = {}

        for i, (pred, target) in enumerate(zip(predictions, targets)):
            class_weight = getattr(self, f"class_weights_{i}", None) if self.class_weights else None

            ce_loss = F.cross_entropy(
                pred, target, weight=class_weight, label_smoothing=self.label_smoothing
            )
            losses[f"level_{i}"] = ce_loss.item()

        if len(predictions) > 1:
            losses["hierarchy"] = self._compute_hierarchy_loss(predictions).item()

        return losses


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.

    Focal Loss = -α(1-p)^γ * log(p)

    Focuses training on hard examples by down-weighting easy examples.

    Args:
        alpha: Weighting factor for class imbalance
        gamma: Focusing parameter (higher = more focus on hard examples)
        reduction: Loss reduction method
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Calculate focal loss.

        Args:
            predictions: Model predictions [batch, num_classes]
            targets: Ground truth labels [batch]

        Returns:
            Scalar loss value as a tensor
        """
        probs: torch.Tensor = F.softmax(predictions, dim=-1)
        target_probs: torch.Tensor = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        focal_weight: torch.Tensor = (1 - target_probs) ** self.gamma
        ce_loss: torch.Tensor = F.cross_entropy(predictions, targets, reduction="none")
        focal_loss: torch.Tensor = self.alpha * focal_weight * ce_loss

        if self.reduction == "mean":
            return torch.as_tensor(focal_loss.mean())
        if self.reduction == "sum":
            return torch.as_tensor(focal_loss.sum())
        return torch.as_tensor(focal_loss)


def create_hierarchy_matrix(
    parent_child_mapping: Dict[int, List[int]], num_parent: int, num_child: int
) -> torch.Tensor:
    """
    Create binary matrix encoding parent-child relationships.

    Args:
        parent_child_mapping: Dict mapping parent class idx to list of child indices
        num_parent: Number of parent classes
        num_child: Number of child classes

    Returns:
        Binary matrix [num_child, num_parent]

    Example:
        >>> mapping = {0: [0, 1, 2], 1: [3, 4, 5], 2: [6, 7, 8, 9]}
        >>> matrix = create_hierarchy_matrix(mapping, num_parent=3, num_child=10)
    """
    matrix = torch.zeros(num_child, num_parent)
    for parent_idx, child_indices in parent_child_mapping.items():
        for child_idx in child_indices:
            if child_idx < num_child and parent_idx < num_parent:
                matrix[child_idx, parent_idx] = 1.0
    return matrix
