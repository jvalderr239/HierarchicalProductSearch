"""
Inference Script

Run inference with trained hierarchical classifier.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, cast

import numpy as np
import pandas as pd
import torch
import yaml
from numpy.typing import NDArray

# Add src to path before importing local modules
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.hierarchical_classifier import HierarchicalClassifier  # noqa: E402
from search.search_engine import HierarchicalSearchEngine  # noqa: E402

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("inference.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument(
        "--input", type=str, required=True, help="Path to input features (npy or csv)"
    )
    parser.add_argument("--output", type=str, default="predictions.json", help="Output file path")
    parser.add_argument(
        "--format", type=str, default="json", choices=["json", "csv"], help="Output format"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for inference",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for inference")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    return parser.parse_args()


def load_features(input_path: str) -> NDArray[np.float32]:
    """Load features from file."""
    path = Path(input_path)
    logger.info("Loading features from %s...", input_path)

    if path.suffix == ".npy":
        features = cast(NDArray[np.float32], np.load(input_path))
        logger.debug("Loaded numpy array with shape %s", features.shape)
    elif path.suffix == ".csv":
        df = pd.read_csv(input_path)
        features = cast(NDArray[np.float32], df.values)
        logger.debug("Loaded CSV with shape %s", features.shape)
    else:
        raise ValueError("Unsupported file format: %s" % path.suffix)

    return features.astype(np.float32)


def load_model(config, checkpoint_path, device):
    """Load model from checkpoint."""
    logger.info("Initializing model...")
    try:
        model = HierarchicalClassifier(
            input_dim=config["model"]["input_dim"],
            hidden_dims=config["model"]["hidden_dims"],
            num_classes_per_level=config["model"]["num_classes_per_level"],
            dropout=config["model"]["dropout"],
            use_attention=config["model"]["use_attention"],
        )
        logger.debug("Model architecture: %s", model)
    except Exception as e:
        logger.error("Failed to initialize model: %s", e)
        raise

    # Load checkpoint
    logger.info("Loading checkpoint from %s...", checkpoint_path)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        logger.info("Model loaded successfully with %d parameters", model.get_num_parameters())

        if "epoch" in checkpoint:
            logger.info("Checkpoint from epoch %s", checkpoint["epoch"])
        if "metrics" in checkpoint:
            logger.debug("Checkpoint metrics: %s", checkpoint["metrics"])
    except Exception as e:
        logger.error("Failed to load checkpoint: %s", e)
        raise

    return model


def run_inference(
    search_engine: Any, features: NDArray[np.float32], batch_size: int
) -> List[Dict[str, Any]]:
    """Run inference on features in batches."""
    logger.info("Running inference...")
    all_predictions: List[Dict[str, Any]] = []

    num_batches = (len(features) + batch_size - 1) // batch_size
    logger.info("Processing %d batches of size %d", num_batches, batch_size)

    for batch_idx, i in enumerate(range(0, len(features), batch_size)):
        batch_features = torch.FloatTensor(features[i : i + batch_size])

        try:
            with torch.no_grad():
                batch_predictions = search_engine.predict(
                    batch_features, return_probs=True, return_top_k=3
                )

            all_predictions.append(batch_predictions)

            if (batch_idx + 1) % 10 == 0:
                logger.info(
                    "Processed batch %d/%d (%d/%d samples)",
                    batch_idx + 1,
                    num_batches,
                    min(i + batch_size, len(features)),
                    len(features),
                )
        except Exception as e:
            logger.error("Error processing batch %d: %s", batch_idx, e)
            raise

    return all_predictions


def combine_predictions(
    all_predictions: List[Dict[str, Any]],
    num_levels: int,
) -> Dict[str, Any]:
    """Combine batch predictions into single structure."""
    logger.info("Inference complete, combining predictions...")

    combined_predictions: Dict[str, Any] = {
        "predictions": [
            {"level": level_idx, "level_name": f"level_{level_idx}", "predictions": []}
            for level_idx in range(num_levels)
        ]
    }

    for batch_pred in all_predictions:
        preds = batch_pred["predictions"]
        for level_idx, level_data in enumerate(preds):
            combined_predictions["predictions"][level_idx]["predictions"].extend(
                level_data["predictions"]
            )

    logger.info(
        "Combined predictions for %d samples",
        len(combined_predictions["predictions"][0]["predictions"]),
    )
    return combined_predictions


def export_json(predictions: Dict[str, Any], output_path: str):
    """Export predictions to JSON."""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2)
    logger.info("Predictions saved to %s", output_path)


def export_csv(predictions: Dict[str, Any], output_path: str) -> None:
    """Export predictions to CSV."""
    rows = []
    num_samples = len(predictions["predictions"][0]["predictions"])

    for sample_idx in range(num_samples):
        row = {"sample_id": sample_idx}
        for level_result in predictions["predictions"]:
            level = level_result["level"]
            for k, pred in enumerate(level_result["predictions"][sample_idx][:3]):
                row[f"level_{level}_top{k+1}_class"] = pred["class_id"]
                row[f"level_{level}_top{k+1}_category"] = pred["category_name"]
                row[f"level_{level}_top{k+1}_prob"] = pred["probability"]
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8")
    logger.info("Predictions saved to %s (%d rows)", output_path, len(rows))


def print_sample_predictions(predictions: Dict[str, Any], num_samples: int = 5) -> None:
    """Print sample predictions."""
    logger.info("Sample predictions (first %d):", num_samples)
    for i in range(min(num_samples, len(predictions["predictions"][0]["predictions"]))):
        sample_info = [f"Sample {i}:"]
        for level_result in predictions["predictions"]:
            level = level_result["level"]
            pred = level_result["predictions"][i][0]
            sample_info.append(
                "  Level %d: %s (prob: %.4f)" % (level, pred["category_name"], pred["probability"])
            )
        logger.info("\n".join(sample_info))


def main():
    """Run the full inference pipeline."""
    args = parse_args()

    if args.verbose:
        logger.setLevel(logging.DEBUG)

    logger.info("Starting inference pipeline")

    # Load config
    try:
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info("Loaded config from %s", args.config)
    except Exception as e:
        logger.error("Failed to load config: %s", e)
        raise

    device = torch.device(args.device)
    logger.info("Using device: %s", device)

    # Load model
    model = load_model(config, args.checkpoint, device)

    # Load features
    try:
        features = load_features(args.input)
        logger.info("Loaded %d samples with dimension %d", len(features), features.shape[1])
    except Exception as e:
        logger.error("Failed to load features: %s", e)
        raise

    # Create hierarchy names
    hierarchy_names = [
        [f"Class_{i}_L{level}" for i in range(n)]
        for level, n in enumerate(config["model"]["num_classes_per_level"])
    ]
    logger.debug("Created hierarchy with %d levels", len(hierarchy_names))

    # Initialize search engine
    logger.info("Initializing search engine...")
    search_engine = HierarchicalSearchEngine(
        model=model, hierarchy_names=hierarchy_names, device=str(device)
    )

    # Run inference
    all_predictions = run_inference(search_engine, features, args.batch_size)

    # Combine predictions
    combined_predictions = combine_predictions(
        all_predictions, len(config["model"]["num_classes_per_level"])
    )

    # Export predictions
    logger.info("Exporting predictions to %s (format: %s)...", args.output, args.format)
    try:
        if args.format == "json":
            export_json(combined_predictions, args.output)
        if args.format == "csv":
            export_csv(combined_predictions, args.output)
        else:
            raise ValueError("Unsupported format")
    except Exception as e:
        logger.error("Failed to export predictions: %s", e)
        raise

    # Print sample predictions
    print_sample_predictions(combined_predictions)

    logger.info("Inference pipeline completed successfully!")


if __name__ == "__main__":
    main()
