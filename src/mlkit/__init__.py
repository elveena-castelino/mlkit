"""mlkit - small, tested ML utilities built on NumPy.

Public API
----------
Preprocessing : train_test_split, standardise, min_max_scale, one_hot_encode
Metrics       : accuracy, precision, recall, f1
Models        : knn_predict, kmeans
Pipeline      : train_knn_classifier, KnnResult
Utilities     : chunked
Exceptions    : MLKitError, EmptyInputError, InvalidInputError
"""

from __future__ import annotations

from .exceptions import EmptyInputError, InvalidInputError, MLKitError
from .metrics import accuracy, f1, precision, recall
from .model import kmeans, knn_predict
from .pipeline import KnnResult, train_knn_classifier
from .preprocessing import min_max_scale, one_hot_encode, train_test_split, standardise
from .utils import chunked

__version__ = "0.1.0"

__all__ = [
    # version
    "__version__",
    # exceptions
    "MLKitError",
    "EmptyInputError",
    "InvalidInputError",
    # utilities
    "chunked",
    # preprocessing
    "train_test_split",
    "standardise",
    "min_max_scale",
    "one_hot_encode",
    # metrics
    "accuracy",
    "precision",
    "recall",
    "f1",
    # models
    "knn_predict",
    "kmeans",
    # pipeline
    "train_knn_classifier",
    "KnnResult",
]
