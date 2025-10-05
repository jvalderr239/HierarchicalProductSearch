"""
Hierarchical Classifier Module

Multi-output neural network for hierarchical classification with cascading predictions.
"""

from typing import List

import torch
import torch.nn.functional as F
from torch import nn

from .attention import MultiHeadAttentionPooling


class HierarchicalClassifier(nn.Module):
    """
    Multi-output neural network for hierarchical product classification.

    Features:
    - Shared feature extractor across all hierarchy levels
    - Cascading predictions (parent features inform child predictions)
    - Optional attention-based feature pooling
    - Batch normalization and dropout for regularization

    Architecture:
        Input → Shared Features → Level 1 Classifier
                                ↓ (concatenate features)
                             Level 2 Classifier
                                ↓ (concatenate features)
                             Level 3 Classifier

    Args:
        input_dim: Dimension of input features
        hidden_dims: List of hidden layer dimensions for shared feature extractor
        num_classes_per_level: List specifying number of classes at each hierarchy level
        dropout: Dropout probability for regularization
        use_attention: Whether to use multi-head attention for feature pooling
        use_batchnorm: Whether to use batch normalization

    Example:
        >>> model = HierarchicalClassifier(
        ...     input_dim=512,
        ...     hidden_dims=[256, 128],
        ...     num_classes_per_level=[10, 50, 200]
        ... )
        >>> x = torch.randn(32, 512)
        >>> predictions = model(x)  # Returns list of 3 tensors
    """

    def __init__(  # pylint: disable=too-many-positional-arguments
        self,
        input_dim: int,
        hidden_dims: List[int],
        num_classes_per_level: List[int],
        dropout: float = 0.3,
        use_attention: bool = True,
        use_batchnorm: bool = True,
    ):
        super().__init__()

        self.num_levels = len(num_classes_per_level)
        self.use_attention = use_attention
        self.use_batchnorm = use_batchnorm

        # Build shared feature extractor
        self.feature_extractor = self._build_feature_extractor(
            input_dim, hidden_dims, dropout, use_batchnorm
        )

        # Optional attention pooling
        if use_attention:
            self.attention_pool = MultiHeadAttentionPooling(embed_dim=hidden_dims[-1], num_heads=8)

        # Build level-specific classifiers
        self.classifiers = self._build_classifiers(hidden_dims[-1], num_classes_per_level, dropout)

    def _build_feature_extractor(
        self, input_dim: int, hidden_dims: List[int], dropout: float, use_batchnorm: bool
    ) -> nn.Sequential:
        """Build shared feature extraction network."""
        layers: List[nn.Module] = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))

            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_dim))

            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))

            prev_dim = hidden_dim

        return nn.Sequential(*layers)

    def _build_classifiers(
        self, feature_dim: int, num_classes_per_level: List[int], dropout: float
    ) -> nn.ModuleList:
        """Build level-specific classification heads."""
        classifiers = nn.ModuleList()

        for i, num_classes in enumerate(num_classes_per_level):
            # Input size = shared features + previous level predictions
            input_size = feature_dim
            if i > 0:
                input_size += num_classes_per_level[i - 1]

            # Two-layer classifier for each level
            classifier = nn.Sequential(
                nn.Linear(input_size, feature_dim // 2),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(feature_dim // 2, num_classes),
            )
            classifiers.append(classifier)

        return classifiers

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward pass through hierarchical classifier.

        Args:
            x: Input features [batch_size, input_dim]

        Returns:
            List of predictions at each hierarchy level, each [batch_size, num_classes_i]
        """
        # Extract shared features
        features = self.feature_extractor(x)

        # Apply attention pooling if enabled
        if self.use_attention:
            if len(features.shape) == 2:
                # Add sequence dimension for attention
                features = features.unsqueeze(1)
            features = self.attention_pool(features)

        # Hierarchical classification with cascading
        predictions = []
        prev_pred = None

        for i, classifier in enumerate(self.classifiers):
            if i == 0:
                # First level uses only shared features
                level_input = features
            else:
                # Subsequent levels use features + parent softmax probabilities
                if prev_pred is not None:
                    parent_probs = F.softmax(prev_pred, dim=-1)
                    level_input = torch.cat([features, parent_probs], dim=-1)
                else:
                    level_input = features

            pred = classifier(level_input)
            predictions.append(pred)
            prev_pred = pred

        return predictions

    def predict(self, x: torch.Tensor, return_probs: bool = False) -> List[torch.Tensor]:
        """
        Make predictions with optional probability output.

        Args:
            x: Input features
            return_probs: If True, return softmax probabilities instead of logits

        Returns:
            List of predictions or probabilities at each level
        """
        self.eval()
        with torch.no_grad():
            predictions = self.forward(x)

            if return_probs:
                predictions = [F.softmax(pred, dim=-1) for pred in predictions]

            return predictions

    def get_num_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_feature_extractor(self):
        """Freeze shared feature extractor for fine-tuning."""
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

    def unfreeze_feature_extractor(self):
        """Unfreeze shared feature extractor."""
        for param in self.feature_extractor.parameters():
            param.requires_grad = True
