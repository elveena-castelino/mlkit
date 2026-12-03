"""End-to-end pipelines that chain preprocessing, model and metrics.

The point of this module is that the correct order of operations is the
only order available. Scaling before splitting leaks test-set statistics
into training and inflates every score; a pipeline that does the split
first cannot make that mistake.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from mlkit.exceptions import InvalidInputError
from mlkit.metrics import accuracy, f1
from mlkit.model import knn_predict
from mlkit.preprocessing import standardise, train_test_split

IntArray = npt.NDArray[np.int_]


@dataclass(frozen=True)
class KnnResult:
    """The outcome of one kNN classification run.

    Deliberately small: it holds scores and predictions, not the fitted
    scaler or the training data. Adding a predict() method that carries
    those is the natural next step, and would be the right change if the
    capstone ever needs to score new points after the run.
    """

    accuracy: float
    f1: float
    predictions: IntArray
    y_true: IntArray
    n_train: int
    n_test: int


def train_knn_classifier(
    X: Sequence[Sequence[float]],
    y: Sequence[int],
    *,
    test_size: float = 0.2,
    k: int = 3,
    seed: int | None = None,
) -> KnnResult:
    """Split, scale, fit and score a kNN classifier in one call.

    The scaler is fitted on the training rows only and then applied to
    both halves. Fitting it on the full dataset first would leak the test
    set's mean and standard deviation into training, which inflates the
    reported accuracy and is the single most common mistake in this
    pipeline.

    Args:
        X: 2D numeric features, one row per sample.
        y: 1D integer labels, one per row of X.
        test_size: Fraction of rows held out for testing, in (0, 1).
        k: Number of neighbours for the vote.
        seed: Random seed for the split.

    Returns:
        A KnnResult with accuracy, macro F1, predictions, true labels and
        the size of each split.

    Raises:
        InvalidInputError: if X is empty, has no columns, or X and y
            disagree in length.
    """
    if len(X) == 0:
        raise InvalidInputError("X is empty")

    if len(X) != len(y):
        raise InvalidInputError(f"length mismatch: X has {len(X)} rows, y has {len(y)}")

    first = np.asarray(X[0], dtype=np.float64)

    if first.ndim != 1 or first.shape[0] == 0:
        raise InvalidInputError("X must be 2D with at least one column.")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, seed=seed)

    X_train_scaled, mean, std = standardise(X_train)
    X_test_scaled, _, _ = standardise(X_test, mean=mean, std=std)

    predictions, _ = knn_predict(X_train_scaled, y_train, X_test_scaled, k=k)

    y_true = np.asarray(y_test, dtype=np.int_)

    return KnnResult(
        accuracy=accuracy(y_true, predictions),
        f1=f1(y_true, predictions),
        predictions=predictions,
        y_true=y_true,
        n_train=len(X_train),
        n_test=len(X_test),
    )
