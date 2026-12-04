# mlkit - A reusable, production-grade Python ML utility package.
[![CI](https://github.com/elveena-castelino/mlkit/actions/workflows/ci.yml/badge.svg)](https://github.com/elveena-castelino/mlkit/actions/workflows/ci.yml)

### A small, dependency-light machine learning toolkit: preprocessing, classification metric, k-nearest neighbours and k-means, plus an end-to-end pipeline that cannot leak test data into training.
### Built from scratch on NumPy. 

## What it does:
- **Preprocessing:** train/test splitting, z-score standardisation, min-max scaling and one-hot encoding.
- **Metrics:** accuracy, precision, recall and F1 (binary, positive label = 1), with explicit handling of degenerate cases.
- **Models:** k-nearest neighbours (chunked, so the distance matrix never blows up) and k-means clustering.
- **Pipeline:** `train_knn_classifier` chains split -> scale -> fit -> score, in the only order that doesn't leak.

## Install:

```bash
git clone https://github.com/elveena-castelino/mlkit.git
cd mlkit
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell
source .venv/bin/activate       # macOS / Linux
pip install -e ".[dev]"
```

> Requires Python 3.12 or newer

## Development:

```python
pytest
pytest --cov=src --cov-report=term-missing
mypy src
ruff check src tests
ruff format --check src tests
pre-commit run --all-files
```

## Project Layout:
```text
mlkit/
├── src/mlkit/
│   ├── __init__.py          # public exports
│   ├── exceptions.py        # MlkitError, EmptyInputError, InvalidInputError
│   ├── utils.py             # chunked()
│   ├── preprocessing.py     # split, standardise, min_max_scale, one_hot_encode
│   ├── metrics.py           # accuracy, precision, recall, f1
│   ├── model.py             # knn_predict, kmeans
│   └── pipeline.py          # train_knn_classifier, KnnResult
├── tests/
│   ├── test_preprocessing.py
│   ├── test_metrics.py
│   ├── test_model.py
│   └── test_pipeline.py
├── pyproject.toml
├── .pre-commit-config.yaml
└── README.md
```

## Continuous integration

Every push to `main` and every pull request runs `.github/workflows/ci.yml` on GitHub Actions. The workflow runs four checks across Python 3.11 and 3.12:

The Python versions run in parallel with `fail-fast: false`, so a failure on 3.11 doesn't hide a failure on 3.12. pip's cache is enabled, which cuts install time from about 60 seconds to about 10 on repeat runs.
