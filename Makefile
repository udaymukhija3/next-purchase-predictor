.PHONY: help install install-dev test test-cov lint format type-check clean docker-build docker-run docs

help:  ## Show this help message
	@echo "Usage: make [target]"
	@echo ""
	@echo "Available targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install package and production dependencies
	pip install -e .

install-dev:  ## Install package with development dependencies
	pip install -e ".[dev]"
	pre-commit install

install-all:  ## Install package with all dependencies (dev + docs)
	pip install -e ".[all]"
	pre-commit install

test:  ## Run tests
	pytest tests/ -v

test-cov:  ## Run tests with coverage report
	pytest tests/ -v --cov=src/next_purchase_predictor --cov-report=term-missing --cov-report=html
	@echo "Coverage report generated in htmlcov/index.html"

test-fast:  ## Run fast tests only (exclude slow tests)
	pytest tests/ -v -m "not slow"

lint:  ## Run linting checks (flake8)
	flake8 src/ tests/ --max-line-length=100 --extend-ignore=E203,W503

format:  ## Format code with black and isort
	black src/ tests/
	isort src/ tests/

format-check:  ## Check code formatting without making changes
	black --check src/ tests/
	isort --check-only src/ tests/

type-check:  ## Run static type checking with mypy
	mypy src/

quality:  ## Run all quality checks (lint, format-check, type-check)
	$(MAKE) format-check
	$(MAKE) lint
	$(MAKE) type-check

pre-commit:  ## Run pre-commit hooks on all files
	pre-commit run --all-files

clean:  ## Clean build artifacts and cache files
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf .eggs/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf mlruns/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete

train:  ## Train model using default config
	python scripts/train.py --config config.yaml

predict:  ## Generate predictions using trained model
	python scripts/predict.py --config config.yaml

docker-build:  ## Build Docker image
	docker build -t next-purchase-predictor:latest -f docker/Dockerfile .

docker-run:  ## Run Docker container
	docker-compose -f docker/docker-compose.yml up

docker-shell:  ## Open shell in Docker container
	docker run -it --rm -v $(PWD):/workspace next-purchase-predictor:latest /bin/bash

docs:  ## Build documentation
	cd docs && make html
	@echo "Documentation built in docs/_build/html/index.html"

sample-data:  ## Generate sample transaction data for testing
	python scripts/generate_sample_data.py

mlflow-ui:  ## Start MLflow UI server
	mlflow ui --backend-store-uri sqlite:///mlflow.db

dashboard:  ## Launch Streamlit dashboard
	npp-dashboard

api:  ## Launch FastAPI server
	npp-api --reload

build:  ## Build package for distribution
	python -m build
	@echo "Package built successfully in dist/"

build-check:  ## Check package build without building
	python -m build --sdist --wheel --outdir dist/check
	rm -rf dist/check

publish-test:  ## Publish to TestPyPI
	python -m twine upload --repository testpypi dist/*

publish:  ## Publish to PyPI (use with caution!)
	@echo "WARNING: This will publish to PyPI. Are you sure? [y/N]"
	@read -r REPLY; \
	if [ "$$REPLY" = "y" ] || [ "$$REPLY" = "Y" ]; then \
		python -m twine upload dist/*; \
	else \
		echo "Cancelled."; \
	fi

all: install-dev quality test  ## Run full development setup and checks
