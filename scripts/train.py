"""
Training Script

Main training loop for hierarchical classification model.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.optim as optim
import yaml
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data.dataset import HierarchicalDataset, create_dataloaders
from losses.hierarchical_loss import HierarchicalLoss, create_hierarchy_matrix
from models.hierarchical_classifier import HierarchicalClassifier
from utils.metrics import HierarchicalMetrics

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("training.log")],
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train hierarchical classifier")
    parser.add_argument(
        "--config", type=str, default="configs/base_config.yaml", help="Path to config file"
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use for training",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
            assert isinstance(config, dict)
        logger.info("Loaded config from %s", config_path)
        return config
    except Exception as e:
        logger.error("Failed to load config: %s", e)
        raise


def train_epoch(model, dataloader, criterion, optimizer, device, metrics, epoch, writer):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0

    pbar = tqdm(dataloader, desc="Epoch %d" % epoch)
    for batch_idx, (features, labels) in enumerate(pbar):
        features = features.to(device)
        labels = [label.to(device) for label in labels]

        optimizer.zero_grad()
        predictions = model(features)
        loss = criterion(predictions, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        metrics.update(predictions, labels)

        pbar.set_postfix({"loss": loss.item()})

        global_step = epoch * len(dataloader) + batch_idx
        writer.add_scalar("train/batch_loss", loss.item(), global_step)

        if batch_idx % 100 == 0:
            logger.debug("Batch %d/%d, Loss: %.4f", batch_idx, len(dataloader), loss.item())

    epoch_loss = total_loss / len(dataloader)
    epoch_metrics = metrics.compute()
    metrics.reset()
    logger.info("Epoch %d training completed - Loss: %.4f", epoch, epoch_loss)

    return epoch_loss, epoch_metrics


def validate(model, dataloader, criterion, device, metrics):
    """Validate model."""
    model.eval()
    total_loss = 0.0
    logger.info("Running validation...")

    with torch.no_grad():
        for features, labels in tqdm(dataloader, desc="Validating"):
            features = features.to(device)
            labels = [label.to(device) for label in labels]

            predictions = model(features)
            loss = criterion(predictions, labels)
            total_loss += loss.item()
            metrics.update(predictions, labels)

    avg_loss = total_loss / len(dataloader)
    val_metrics = metrics.compute()
    metrics.reset()
    logger.info("Validation completed - Loss: %.4f", avg_loss)

    return avg_loss, val_metrics


def save_checkpoint(model, optimizer, epoch, metrics, path):
    """Save model checkpoint."""
    try:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        }
        torch.save(checkpoint, path)
        logger.info("Checkpoint saved to %s", path)
    except Exception as e:
        logger.error("Failed to save checkpoint: %s", e)
        raise


def main():
    args = parse_args()

    if args.verbose:
        logger.setLevel(logging.DEBUG)

    logger.info("=" * 60)
    logger.info("Starting Hierarchical Classification Training")
    logger.info("=" * 60)

    config = load_config(args.config)

    device = torch.device(args.device)
    logger.info("Using device: %s", device)

    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    logger.info("Output directory: %s", output_dir)

    writer = SummaryWriter(output_dir / "runs")
    logger.info("TensorBoard logs: %s", output_dir / "runs")

    logger.info("Loading data...")
    num_samples = 10000
    features = np.random.randn(num_samples, config["model"]["input_dim"]).astype(np.float32)
    labels = [
        np.random.randint(0, n, num_samples) for n in config["model"]["num_classes_per_level"]
    ]
    logger.warning("Using synthetic data - replace with actual dataset!")
    logger.info("Dataset size: %d samples", num_samples)

    dataset = HierarchicalDataset(features, labels)
    dataloaders = create_dataloaders(
        dataset,
        batch_size=config["training"]["batch_size"],
        train_split=0.8,
        val_split=0.1,
        num_workers=4,
    )
    logger.info("Train batches: %d", len(dataloaders["train"]))
    logger.info("Val batches: %d", len(dataloaders["val"]))
    logger.info("Test batches: %d", len(dataloaders["test"]))

    parent_child = {
        i: list(range(i * 5, (i + 1) * 5))
        for i in range(config["model"]["num_classes_per_level"][0])
    }
    hierarchy_matrix = create_hierarchy_matrix(
        parent_child,
        config["model"]["num_classes_per_level"][0],
        config["model"]["num_classes_per_level"][1],
    )
    logger.debug("Hierarchy matrix shape: %s", hierarchy_matrix.shape)

    logger.info("Initializing model...")
    try:
        model = HierarchicalClassifier(
            input_dim=config["model"]["input_dim"],
            hidden_dims=config["model"]["hidden_dims"],
            num_classes_per_level=config["model"]["num_classes_per_level"],
            dropout=config["model"]["dropout"],
            use_attention=config["model"]["use_attention"],
        ).to(device)

        num_params = model.get_num_parameters()
        logger.info("Model initialized with %,d parameters", num_params)
        logger.debug("Model architecture:\n%s", model)
    except Exception as e:
        logger.error("Failed to initialize model: %s", e)
        raise

    criterion = HierarchicalLoss(
        hierarchy_matrix.to(device),
        alpha=config["loss"]["alpha"],
        label_smoothing=config["loss"]["label_smoothing"],
    )
    logger.info("Loss function: HierarchicalLoss (alpha=%s)", config["loss"]["alpha"])

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    logger.info(
        "Optimizer: AdamW (lr=%s, weight_decay=%s)",
        config["training"]["learning_rate"],
        config["training"]["weight_decay"],
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True
    )
    logger.info("Scheduler: ReduceLROnPlateau")

    train_metrics = HierarchicalMetrics(config["model"]["num_classes_per_level"])
    val_metrics = HierarchicalMetrics(config["model"]["num_classes_per_level"])

    start_epoch = 0
    best_val_loss = float("inf")

    if args.checkpoint:
        logger.info("Loading checkpoint from %s", args.checkpoint)
        try:
            checkpoint = torch.load(args.checkpoint, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = checkpoint["epoch"] + 1
            logger.info("Resumed from epoch %d", start_epoch)
            if "metrics" in checkpoint:
                logger.info("Previous metrics: %s", checkpoint["metrics"])
        except Exception as e:
            logger.error("Failed to load checkpoint: %s", e)
            raise

    num_epochs = config["training"]["num_epochs"]
    logger.info("=" * 60)
    logger.info("Starting training for %d epochs (starting from epoch %d)", num_epochs, start_epoch)
    logger.info("=" * 60)

    for epoch in range(start_epoch, num_epochs):
        logger.info("\n%s", "=" * 60)
        logger.info("Epoch %d/%d", epoch, num_epochs - 1)
        logger.info("%s", "=" * 60)

        train_loss, train_metrics_dict = train_epoch(
            model, dataloaders["train"], criterion, optimizer, device, train_metrics, epoch, writer
        )
        val_loss, val_metrics_dict = validate(
            model, dataloaders["val"], criterion, device, val_metrics
        )

        old_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]["lr"]
        if old_lr != new_lr:
            logger.info("Learning rate changed: %.6f -> %.6f", old_lr, new_lr)

        logger.info("Epoch %d Summary:", epoch)
        logger.info("  Train Loss: %.4f", train_loss)
        logger.info("  Val Loss: %.4f", val_loss)
        logger.info("  Learning Rate: %.6f", optimizer.param_groups[0]["lr"])

        for level in range(len(config["model"]["num_classes_per_level"])):
            logger.info(
                "  Level %d - Train Acc: %.4f, Val Acc: %.4f",
                level,
                train_metrics_dict[f"accuracy_level_{level}"],
                val_metrics_dict[f"accuracy_level_{level}"],
            )

        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("val/loss", val_loss, epoch)
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)
        for key, value in train_metrics_dict.items():
            writer.add_scalar("train/%s" % key, value, epoch)
        for key, value in val_metrics_dict.items():
            writer.add_scalar("val/%s" % key, value, epoch)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            logger.info("New best validation loss: %.4f", best_val_loss)
            save_checkpoint(
                model, optimizer, epoch, val_metrics_dict, checkpoint_dir / "best_model.pt"
            )

        if (epoch + 1) % config["training"]["save_every"] == 0:
            save_checkpoint(
                model,
                optimizer,
                epoch,
                val_metrics_dict,
                checkpoint_dir / f"checkpoint_epoch_{epoch}.pt",
            )

        save_checkpoint(
            model, optimizer, epoch, val_metrics_dict, checkpoint_dir / "checkpoint_latest.pt"
        )

    logger.info("=" * 60)
    logger.info("Training complete!")
    logger.info("Best validation loss: %.4f", best_val_loss)
    logger.info("Model saved to: %s", checkpoint_dir / "best_model.pt")
    logger.info("=" * 60)

    writer.close()


if __name__ == "__main__":
    main()
