import pytest
import torch

from search.search_engine import HierarchicalSearchEngine


class DummyModel(torch.nn.Module):
    def __init__(self, num_classes_per_level):
        super().__init__()
        self.num_classes_per_level = num_classes_per_level

    def forward(self, x):
        batch_size = x.shape[0]
        return [torch.randn(batch_size, n) for n in self.num_classes_per_level]


@pytest.fixture
def dummy_search_engine():
    num_classes_per_level = [3, 2]
    model = DummyModel(num_classes_per_level)
    hierarchy_names = [["A", "B", "C"], ["X", "Y"]]
    return HierarchicalSearchEngine(model=model, hierarchy_names=hierarchy_names)


def test_predict_shapes(dummy_search_engine):
    x = torch.randn(5, 10)
    preds = dummy_search_engine.predict(x, return_probs=True, return_top_k=2)
    assert "predictions" in preds
    assert len(preds["predictions"]) == 2  # two levels
    for level in preds["predictions"]:
        assert len(level["predictions"]) == 5  # batch size
        for sample in level["predictions"]:
            assert len(sample) == 2  # top_k


def test_faceted_search_filtering(dummy_search_engine):
    x = torch.randn(10, 10)
    # Apply filter that may exclude some classes
    results = dummy_search_engine.faceted_search(x, filters={0: [0]}, top_k=5)
    assert isinstance(results, list)
    for r in results:
        assert "index" in r
        assert "confidence" in r
        assert "categories" in r


def test_available_facets(dummy_search_engine):
    x = torch.randn(8, 10)
    facets = dummy_search_engine.get_available_facets(x)
    assert isinstance(facets, dict)
    assert all(isinstance(v, list) for v in facets.values())
