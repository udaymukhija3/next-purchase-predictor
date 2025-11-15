# Contributing to Next Purchase Predictor

Thank you for your interest in contributing! This document provides guidelines and instructions for contributing to the project.

## Code of Conduct

This project adheres to a code of conduct. By participating, you are expected to uphold this code. Please be respectful and constructive in all interactions.

## How to Contribute

### Reporting Bugs

If you find a bug, please create an issue with:
- A clear, descriptive title
- Steps to reproduce the bug
- Expected behavior
- Actual behavior
- Environment details (OS, Python version, package version)
- Error messages and stack traces if applicable

### Suggesting Enhancements

Enhancement suggestions are welcome! Please create an issue with:
- A clear, descriptive title
- Detailed description of the proposed enhancement
- Use cases and examples
- Why this enhancement would be useful

### Pull Requests

1. **Fork the repository** and create your branch from `main`

2. **Set up development environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   make install-dev
   ```

3. **Make your changes**
   - Write clear, documented code
   - Add type hints to all functions
   - Follow PEP 8 style guidelines
   - Add tests for new functionality
   - Update documentation as needed

4. **Run quality checks**
   ```bash
   make quality    # Run all quality checks
   make test-cov   # Run tests with coverage
   ```

5. **Commit your changes**
   - Use clear, descriptive commit messages
   - Follow conventional commits format:
     - `feat:` for new features
     - `fix:` for bug fixes
     - `docs:` for documentation changes
     - `test:` for test additions/changes
     - `refactor:` for code refactoring
     - `chore:` for maintenance tasks

6. **Push to your fork** and submit a pull request

## Development Workflow

### Initial Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/next-purchase-predictor.git
cd next-purchase-predictor

# Add upstream remote
git remote add upstream https://github.com/ORIGINAL_OWNER/next-purchase-predictor.git

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install development dependencies
make install-dev
```

### Making Changes

```bash
# Create a feature branch
git checkout -b feature/my-feature

# Make your changes
# ...

# Run tests
make test

# Run code quality checks
make quality

# Format code
make format

# Commit changes
git add .
git commit -m "feat: add my feature"

# Push to your fork
git push origin feature/my-feature
```

### Keeping Your Fork Updated

```bash
# Fetch upstream changes
git fetch upstream

# Merge upstream main into your main
git checkout main
git merge upstream/main

# Push updates to your fork
git push origin main
```

## Code Style

### Python Code

- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/)
- Use [black](https://github.com/psf/black) for formatting (line length 100)
- Use [isort](https://pycqa.github.io/isort/) for import sorting
- Add type hints to all functions
- Write docstrings in Google style

### Example

```python
"""Module docstring."""

from typing import List, Optional

import pandas as pd

from next_purchase_predictor.utils.logging_config import get_logger

logger = get_logger(__name__)


def process_data(
    data: pd.DataFrame,
    column_name: str,
    threshold: Optional[float] = None,
) -> List[str]:
    """
    Process data and return filtered results.

    Args:
        data: Input dataframe to process
        column_name: Name of column to filter on
        threshold: Optional threshold value for filtering

    Returns:
        List of filtered values

    Raises:
        ValueError: If column_name not in dataframe
    """
    if column_name not in data.columns:
        raise ValueError(f"Column {column_name} not found")

    logger.info(f"Processing {len(data)} rows")

    # Implementation
    ...

    return results
```

## Testing

### Writing Tests

- Place tests in the `tests/` directory, mirroring the `src/` structure
- Use pytest fixtures for common setup
- Aim for >80% code coverage
- Test edge cases and error conditions

### Example Test

```python
"""Tests for data processing module."""

import pytest
import pandas as pd

from next_purchase_predictor.data.loader import TransactionLoader
from next_purchase_predictor.utils.exceptions import DataValidationError


def test_load_valid_data(sample_csv):
    """Test loading valid CSV data."""
    loader = TransactionLoader()
    df = loader.load(sample_csv)

    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0


def test_load_invalid_data_raises_error():
    """Test that loading invalid data raises appropriate error."""
    loader = TransactionLoader()

    with pytest.raises(DataValidationError, match="File not found"):
        loader.load("nonexistent.csv")
```

### Running Tests

```bash
# Run all tests
make test

# Run with coverage
make test-cov

# Run specific test file
pytest tests/data/test_loader.py -v

# Run tests matching a pattern
pytest -k "test_load" -v
```

## Documentation

### Docstrings

Use Google-style docstrings for all public functions, classes, and modules.

```python
def function(arg1: str, arg2: int) -> bool:
    """
    Brief description of function.

    Longer description if needed, explaining the purpose and behavior.

    Args:
        arg1: Description of arg1
        arg2: Description of arg2

    Returns:
        Description of return value

    Raises:
        ValueError: Description of when this is raised
        TypeError: Description of when this is raised

    Example:
        >>> function("test", 42)
        True
    """
```

### README Updates

If your changes affect usage, update the README.md with:
- Installation instructions if dependencies change
- Usage examples if API changes
- Configuration if new options added

## Review Process

1. All submissions require review before merging
2. Reviewers will check:
   - Code quality and style
   - Test coverage
   - Documentation completeness
   - Compatibility with existing code
3. Address reviewer feedback by pushing new commits
4. Once approved, a maintainer will merge your PR

## Questions?

If you have questions about contributing, feel free to:
- Open an issue with the `question` label
- Reach out to maintainers

Thank you for contributing to Next Purchase Predictor! 🎉
