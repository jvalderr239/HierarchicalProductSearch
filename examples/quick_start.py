"""
Quick Start Example

Simple example showing basic usage of hierarchical classifier.
"""

import sys
from pathlib import Path

import torch

from losses.hierarchical_loss import HierarchicalLoss, create_hierarchy_matrix
from models.hierarchical_classifier import HierarchicalClassifier
from search.search_engine import HierarchicalSearchEngine

sys.path.append(str(Path(__file__).parent.parent / "src"))


def main():
    print("=" * 60)
    print("Hierarchical Product Classification - Quick Start")
    print("=" * 60)

    # Configuration
    INPUT_DIM = 512
    HIDDEN_DIMS = [256, 128]
    NUM_CLASSES_PER_LEVEL = [10, 50, 200]  # Department, Category, Subcategory

    print("\n1. Creating Model...")
    model = HierarchicalClassifier(
        input_dim=INPUT_DIM,
        hidden_dims=HIDDEN_DIMS,
        num_classes_per_level=NUM_CLASSES_PER_LEVEL,
        dropout=0.3,
        use_attention=True,
    )
    print(f"   ✓ Model created with {model.get_num_parameters():,} parameters")

    # Create sample data
    print("\n2. Generating Sample Data...")
    num_samples = 100
    features = torch.randn(num_samples, INPUT_DIM)
    print(f"   ✓ Generated {num_samples} samples with {INPUT_DIM}-dim features")

    # Forward pass
    print("\n3. Running Forward Pass...")
    model.eval()
    with torch.no_grad():
        predictions = model(features)

    print(f"   ✓ Got predictions at {len(predictions)} hierarchy levels:")
    for i, pred in enumerate(predictions):
        print(f"     - Level {i}: shape {pred.shape}")

    # Create hierarchy matrix
    print("\n4. Creating Hierarchy Structure...")
    parent_child_mapping = {
        i: list(range(i * 5, (i + 1) * 5)) for i in range(NUM_CLASSES_PER_LEVEL[0])
    }
    hierarchy_matrix = create_hierarchy_matrix(
        parent_child_mapping, NUM_CLASSES_PER_LEVEL[0], NUM_CLASSES_PER_LEVEL[1]
    )
    print(f"   ✓ Hierarchy matrix created: {hierarchy_matrix.shape}")
    print(f"     Example: Department 0 → Categories {parent_child_mapping[0]}")

    # Calculate loss (example)
    print("\n5. Computing Hierarchical Loss...")
    criterion = HierarchicalLoss(hierarchy_matrix, alpha=0.3)

    # Generate dummy labels
    labels = [torch.randint(0, n, (num_samples,)) for n in NUM_CLASSES_PER_LEVEL]

    loss = criterion(predictions, labels)
    print(f"   ✓ Loss computed: {loss.item():.4f}")

    # Get detailed loss breakdown
    loss_breakdown = criterion.get_level_losses(predictions, labels)
    for key, value in loss_breakdown.items():
        print(f"     - {key}: {value:.4f}")

    # Search engine demo
    print("\n6. Initializing Search Engine...")
    hierarchy_names = [
        [f"Dept_{i}" for i in range(NUM_CLASSES_PER_LEVEL[0])],
        [f"Cat_{i}" for i in range(NUM_CLASSES_PER_LEVEL[1])],
        [f"SubCat_{i}" for i in range(NUM_CLASSES_PER_LEVEL[2])],
    ]

    search_engine = HierarchicalSearchEngine(model=model, hierarchy_names=hierarchy_names)
    print("   ✓ Search engine initialized")

    # Run search with filters
    print("\n7. Running Faceted Search...")
    test_features = features[:20]

    # Search without filters
    results = search_engine.faceted_search(test_features, filters=None, top_k=5)
    print(f"   ✓ Found {len(results)} results (no filters)")

    # Search with department filter
    results_filtered = search_engine.faceted_search(
        test_features, filters={0: [0, 1, 2]}, top_k=5  # Only departments 0, 1, 2
    )
    print(f"   ✓ Found {len(results_filtered)} results (with department filter)")

    # Show sample result
    if results:
        print("\n   Sample Result:")
        result = results[0]
        print(f"     Index: {result['index']}")
        print(f"     Confidence: {result['confidence']:.4f}")
        print("     Categories:")
        for cat in result["categories"]:
            print(
                f"       Level {cat['level']}: {cat['name']} " f"(prob: {cat['probability']:.4f})"
            )

    # Get available facets
    print("\n8. Getting Available Facets...")
    available_facets = search_engine.get_available_facets(test_features, current_filters=None)
    print("   ✓ Available facets at each level:")
    for level_idx, facets in available_facets.items():
        print(f"     Level {level_idx}: {len(facets)} unique categories")
        # Show top 3
        for class_id, name, count in facets[:3]:
            print(f"       - {name}: {count} items")

    # Model properties
    print("\n9. Model Properties...")
    print(f"   Number of parameters: {model.get_num_parameters():,}")
    print(f"   Number of hierarchy levels: {model.num_levels}")
    print(f"   Uses attention: {model.use_attention}")

    print("\n" + "=" * 60)
    print("Quick Start Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Train model: python scripts/train.py --config configs/base_config.yaml")
    print("  2. Run inference: python scripts/inference.py --checkpoint model.pt")
    print("  3. Check notebooks/03_demo.ipynb for detailed examples")
    print()


if __name__ == "__main__":
    main()
