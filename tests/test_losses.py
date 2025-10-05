import pytest
import torch

from models.losses import hierarchical_cross_entropy


def test_hierarchical_cross_entropy_basic():
    batch_size = 5
    num_classes_per_level = [3, 4]

    # Fake logits and targets
    logits = [torch.randn(batch_size, n) for n in num_classes_per_level]
    targets = [torch.randint(0, n, (batch_size,)) for n in num_classes_per_level]

    loss = hierarchical_cross_entropy(logits, targets)
    assert isinstance(loss, torch.Tensor)
    assert loss.item() >= 0


def test_hierarchical_cross_entropy_shape_mismatch():
    batch_size = 4
    logits = [torch.randn(batch_size, 3)]
    targets = [torch.randint(0, 3, (5,))]  # wrong batch size

    with pytest.raises(RuntimeError):
        hierarchical_cross_entropy(logits, targets)
