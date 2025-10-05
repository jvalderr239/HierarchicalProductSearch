# Development Setup Guide

Complete guide for setting up development environment with code quality tools.

## Quick Setup

```bash
# 1. Clone and enter repository
git clone https://github.com/jvalderr239/HierachicalProductSearch.git
cd hierarchical-classification

# 2. Create conda environment
conda create -n hier-dev python=3.10 -y
conda activate hier-dev

# 3. Install PyTorch
conda install pytorch torchvision cpuonly -c pytorch -y

# 4. Install package with dev dependencies
pip install -e ".[dev]"

# 5. Install pre-commit hooks
pre-commit install

# 6. Test setup
make demo
```

## What Gets Installed

### Core Dependencies
- PyTorch, NumPy, Pandas, scikit-learn
- Matplotlib, Seaborn (visualization)
- PyYAML, tqdm, tensorboard

### Development Tools
- **black** - Code formatter
- **isort** - Import sorter
- **flake8** - Linter
- **mypy** - Type checker
- **pylint** - Advanced linter
- **pytest** - Testing framework
- **pre-commit** - Git hooks

## Using Make Commands

```bash
# Format code automatically
make format

# Run all linters
make lint

# Run tests with coverage
make test

# Do everything (format + lint + test)
make check

# Clean build artifacts
make clean

# Train model
make train

# Run demo
make demo
```

## Code Quality Tools

### 1. Black (Code Formatter)

Automatically formats your code to a consistent style.

```bash
# Format all code
black src scripts examples tests

# Check without changing
black --check src

# Format single file
black src/models/hierarchical_classifier.py
```

**Configuration:** See `[tool.black]` in `pyproject.toml`
- Line length: 100
- Target: Python 3.8+

### 2. isort (Import Sorter)

Sorts and organizes imports.

```bash
# Sort imports
isort src scripts examples tests

# Check without changing
isort --check src

# Sort single file
isort src/models/hierarchical_classifier.py
```

**Configuration:** See `[tool.isort]` in `pyproject.toml`
- Profile: black (compatible with black)
- Line length: 100

### 3. flake8 (Linter)

Checks for style violations and potential bugs.

```bash
# Lint all code
flake8 src scripts examples

# Lint single file
flake8 src/models/hierarchical_classifier.py
```

**Configuration:** See `.flake8` file
- Max line length: 100
- Ignores: E203, E266, E501, W503

### 4. mypy (Type Checker)

Static type checking for Python.

```bash
# Type check all code
mypy src scripts

# Type check single file
mypy src/models/hierarchical_classifier.py
```

**Configuration:** See `[tool.mypy]` in `pyproject.toml`
- Python version: 3.10
- Strict equality checks enabled

### 5. pylint (Advanced Linter)

More comprehensive linting.

```bash
# Lint with pylint
pylint src scripts

# Lint single file
pylint src/models/hierarchical_classifier.py

# Get score
pylint --score=y src
```

**Configuration:** See `[tool.pylint]` in `pyproject.toml`
- Max line length: 100
- Some rules disabled for practicality

### 6. pytest (Testing)

Run unit tests with coverage.

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test
pytest tests/test_models.py

# Run with verbose output
pytest -v
```

**Configuration:** See `[tool.pytest.ini_options]` in `pyproject.toml`
- Test directory: tests/
- Coverage reports: HTML + terminal

## Pre-commit Hooks

Pre-commit runs checks automatically before each commit.

### Install
```bash
pre-commit install
```

### What Gets Checked
1. Trailing whitespace removal
2. End-of-file fixing
3. YAML/JSON/TOML syntax
4. Large file detection
5. Black formatting
6. isort import sorting
7. flake8 linting
8. mypy type checking
9. pylint linting

### Manual Run
```bash
# Run on all files
pre-commit run --all-files

# Run specific hook
pre-commit run black --all-files

# Skip hooks for one commit
git commit --no-verify
```

## Development Workflow

### 1. Before Starting Work
```bash
# Pull latest changes
git pull origin main

# Create feature branch
git checkout -b feature/my-feature
```

### 2. While Coding
```bash
# Format code frequently
make format

# Run tests
make test
```

### 3. Before Committing
```bash
# Run all checks
make check

# If checks pass, commit
git add .
git commit -m "Add feature: description"

# Pre-commit hooks run automatically
```

### 4. Before Pushing
```bash
# Final check
make check

# Push
git push origin feature/my-feature
```

## Writing Good Code

### Style Guidelines

1. **Line Length:** Max 100 characters
2. **Imports:** Organized by isort (stdlib, third-party, local)
3. **Docstrings:** Google style
4. **Type Hints:** Use where helpful
5. **Naming:**
   - Functions: `snake_case`
   - Classes: `PascalCase`
   - Constants: `UPPER_CASE`

### Example Well-Formatted Code

```python
"""Module docstring."""
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from models.base import BaseModel


class HierarchicalClassifier(BaseModel):
    """
    Hierarchical classifier with cascading predictions.
    
    Args:
        input_dim: Input feature dimension
        hidden_dims: List of hidden layer dimensions
        num_classes_per_level: Number of classes at each level
    
    Example:
        >>> model = HierarchicalClassifier(512, [256, 128], [10, 50, 200])
        >>> x = torch.randn(32, 512)
        >>> predictions = model(x)
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        num_classes_per_level: List[int],
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        # ... rest of init
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Forward pass through model."""
        # Implementation
        return predictions
```

## Testing Guidelines

### Write Tests For
- New features
- Bug fixes
- Edge cases
- Integration points

### Test Structure
```python
import pytest
import torch

from models.hierarchical_classifier import HierarchicalClassifier


def test_model_creation():
    """Test model can be created with valid parameters."""
    model = HierarchicalClassifier(512, [256, 128], [10, 50, 200])
    assert model is not None
    assert model.num_levels == 3


def test_forward_pass():
    """Test forward pass produces correct output shapes."""
    model = HierarchicalClassifier(512, [256, 128], [10, 50, 200])
    x = torch.randn(32, 512)
    predictions = model(x)
    
    assert len(predictions) == 3
    assert predictions[0].shape == (32, 10)
    assert predictions[1].shape == (32, 50)
    assert predictions[2].shape == (32, 200)


@pytest.mark.parametrize("batch_size", [1, 16, 64])
def test_different_batch_sizes(batch_size):
    """Test model works with different batch sizes."""
    model = HierarchicalClassifier(512, [256, 128], [10, 50, 200])
    x = torch.randn(batch_size, 512)
    predictions = model(x)
    assert predictions[0].shape[0] == batch_size
```

## Continuous Integration

The project uses GitHub Actions (when set up) to:
- Run tests on multiple Python versions
- Check code formatting
- Run linters
- Generate coverage reports

## Troubleshooting

### Black and flake8 Conflict
If black formats code that flake8 complains about:
```bash
# Update .flake8 to ignore those rules
# Already configured: E203, W503
```

### Pre-commit Hook Fails
```bash
# See what failed
pre-commit run --all-files

# Fix issues
make format
make lint

# Try commit again
git commit
```

### Import Errors in Tests
```bash
# Make sure package is installed in editable mode
pip install -e .
```

## Resources

- [Black Documentation](https://black.readthedocs.io/)
- [isort Documentation](https://pycqa.github.io/isort/)
- [flake8 Documentation](https://flake8.pycqa.org/)
- [mypy Documentation](https://mypy.readthedocs.io/)
- [pytest Documentation](https://docs.pytest.org/)
- [pre-commit Documentation](https://pre-commit.com/)

## Questions?

Open an issue or contact: jvalderr239@gmail.com