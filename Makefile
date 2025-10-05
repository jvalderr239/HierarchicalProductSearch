.PHONY: help install install-dev format lint test clean

help:
	@echo "Available commands:"
	@echo ""
	@echo "Setup & Installation:"
	@echo "  make install       - Install package and dependencies"
	@echo "  make install-dev   - Install with development dependencies"
	@echo "  make pre-commit    - Install pre-commit hooks"
	@echo ""
	@echo "Code Quality:"
	@echo "  make format        - Format code with black and isort"
	@echo "  make lint          - Run linting checks (flake8, mypy, pylint)"
	@echo "  make test          - Run pytest with coverage"
	@echo "  make check         - Run format, lint, and test"
	@echo "  make clean         - Remove build artifacts and cache"
	@echo ""
	@echo "Training:"
	@echo "  make train         - Train model with base config"
	@echo "  make train-verbose - Train with verbose/debug logging"
	@echo "  make train-resume  - Resume training from latest checkpoint"
	@echo "  make train-gpu     - Train on GPU (explicit)"
	@echo "  make train-cpu     - Train on CPU (explicit)"
	@echo ""
	@echo "Inference:"
	@echo "  make infer-json    - Run inference (JSON output)"
	@echo "                       Usage: make infer-json INPUT=data/test.npy OUTPUT=results.json"
	@echo "  make infer-csv     - Run inference (CSV output)"
	@echo "                       Usage: make infer-csv INPUT=data/test.npy OUTPUT=results.csv"
	@echo "  make infer-verbose - Run inference with verbose logging"
	@echo ""
	@echo "Monitoring & Logs:"
	@echo "  make tensorboard   - Start TensorBoard server (port 6006)"
	@echo "  make logs          - Show last 50 lines of training/inference logs"
	@echo "  make logs-follow   - Follow training log in real-time"
	@echo ""
	@echo "Examples:"
	@echo "  make demo          - Run quick start example"

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"
	pre-commit install

format:
	@echo "Running black..."
	black src scripts examples tests
	@echo "Running isort..."
	isort src scripts examples tests
	@echo "Formatting complete!"

lint:
	@echo "Running flake8..."
	flake8 src scripts examples --max-line-length=100 --extend-ignore=E203,W503
	@echo "Running mypy..."
	mypy src scripts
	@echo "Running pylint..."
	pylint src scripts
	@echo "Linting complete!"

test:
	@echo "Running tests..."
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing
	@echo "Tests complete! Coverage report: htmlcov/index.html"

clean:
	@echo "Cleaning up..."
	rm -rf build dist *.egg-info
	rm -rf .pytest_cache .mypy_cache .coverage htmlcov
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	@echo "Clean complete!"

pre-commit:
	pre-commit install
	@echo "Pre-commit hooks installed!"

check: format lint test
	@echo "All checks passed!"

# Training shortcuts
train:
	python scripts/train.py --config configs/base_config.yaml

train-verbose:
	python scripts/train.py --config configs/base_config.yaml --verbose

train-resume:
	python scripts/train.py --config configs/base_config.yaml --checkpoint checkpoints/checkpoint_latest.pt

train-gpu:
	python scripts/train.py --config configs/base_config.yaml --device cuda

train-cpu:
	python scripts/train.py --config configs/base_config.yaml --device cpu

# Inference shortcuts
infer:
	@echo "Usage: make infer INPUT=path/to/features.npy [OUTPUT=predictions.json] [FORMAT=json|csv]"
	@echo "Example: make infer INPUT=data/test.npy OUTPUT=results.json FORMAT=json"

infer-json:
	python scripts/inference.py \
		--checkpoint checkpoints/best_model.pt \
		--config configs/base_config.yaml \
		--input $(INPUT) \
		--output $(or $(OUTPUT),predictions.json) \
		--format json

infer-csv:
	python scripts/inference.py \
		--checkpoint checkpoints/best_model.pt \
		--config configs/base_config.yaml \
		--input $(INPUT) \
		--output $(or $(OUTPUT),predictions.csv) \
		--format csv

infer-verbose:
	python scripts/inference.py \
		--checkpoint checkpoints/best_model.pt \
		--config configs/base_config.yaml \
		--input $(INPUT) \
		--output $(or $(OUTPUT),predictions.json) \
		--format json \
		--verbose

# Monitoring
tensorboard:
	tensorboard --logdir outputs/runs --port 6006

logs:
	@echo "=== Training Logs ==="
	@tail -n 50 training.log
	@echo ""
	@echo "=== Inference Logs ==="
	@tail -n 50 inference.log

logs-follow:
	tail -f training.log

demo:
	python examples/quick_start.py