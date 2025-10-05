import pytest
import torch

from models.hierarchical_classifier import HierarchicalClassifier


def test_model_forward():
    input_dim = 16
    hidden_dims = [32, 16]
    num_classes_per_level = [3, 4]
    batch_size = 8

    model = HierarchicalClassifier(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        num_classes_per_level=num_classes_per_level,
        dropout=0.1,
        use_attention=False,
    )

    x = torch.randn(batch_size, input_dim)
    outputs = model(x)

    # Should return list of tensors, one per level
    assert isinstance(outputs, list)
    assert len(outputs) == len(num_classes_per_level)

    for i, out in enumerate(outputs):
        assert out.shape == (batch_size, num_classes_per_level[i])


def test_model_with_attention():
    input_dim = 8
    hidden_dims = [16]
    num_classes_per_level = [2, 3]
    model = HierarchicalClassifier(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        num_classes_per_level=num_classes_per_level,
        dropout=0.0,
        use_attention=True,
    )

    x = torch.randn(4, input_dim)
    outputs = model(x)
    assert all(o.shape[0] == x.shape[0] for o in outputs)
