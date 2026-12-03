"""Classification metrics: accuracy, precision, recall, F1"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from mlkit.exceptions import EmptyInputError, InvalidInputError

IntArray: TypeAlias = npt.NDArray[np.int_]
IntLike: TypeAlias = Sequence[int] | npt.NDArray[np.int_]


def _as_int_array(name: str, values: IntLike) -> IntArray:
    """Convert values to a 1D int array, raising on bad input."""
    if len(values) == 0:
        raise EmptyInputError(f"{name} is empty")

    arr = np.asarray(values)

    if arr.ndim != 1:
        raise InvalidInputError(f"{name} must be 1D, got {arr.ndim}D instead.")

    if not np.issubdtype(arr.dtype, np.integer):
        raise InvalidInputError(f"{name} must contain integers, got dtype {arr.dtype} instead.")

    return arr.astype(np.int_, copy=False)


def _check_same_length(y_true: IntArray, y_pred: IntArray) -> None:
    """Raise if two arrays differ in length."""
    if y_true.shape[0] != y_pred.shape[0]:
        raise InvalidInputError(
            f"length mismatch: y_true has {y_true.shape[0]}, y_pred has {y_pred.shape[0]}"
        )


def accuracy(y_true: IntLike, y_pred: IntLike) -> float:
    """Fraction of predictions that match the truth.
    Returns a float in [0,1]."""

    t = _as_int_array("y_true", y_true)
    p = _as_int_array("y_pred", y_pred)
    _check_same_length(t, p)

    return float(np.mean(t == p))


def precision(y_true: IntLike, y_pred: IntLike, *, positive_label: int = 1) -> float:
    """Of everything predicted positive, how many were actually positive.
    Returns 0.0 when nothing was predicted positive."""

    t = _as_int_array("y_true", y_true)
    p = _as_int_array("y_pred", y_pred)
    _check_same_length(t, p)

    predicted_pos = p == positive_label
    n_predicted_pos = int(np.sum(predicted_pos))

    if n_predicted_pos == 0:
        return 0.0

    true_pos = np.sum((p == positive_label) & (t == positive_label))
    return float(true_pos / n_predicted_pos)


def recall(y_true: IntLike, y_pred: IntLike, *, positive_label: int = 1) -> float:
    """Of everything actually positive, how many were caught.
    Returns 0.0 when there are no actual positives."""

    t = _as_int_array("y_true", y_true)
    p = _as_int_array("y_pred", y_pred)
    _check_same_length(t, p)

    actual_pos = t == positive_label
    n_actual_pos = int(np.sum(actual_pos))

    if n_actual_pos == 0:
        return 0.0

    true_pos = (t == positive_label) & (p == positive_label)
    return float(np.sum(true_pos)) / float(n_actual_pos)


def f1(y_true: IntLike, y_pred: IntLike, *, positive_label: int = 1) -> float:
    """Harmonic mean of precision and recall.
    Returns 0.0 when precision and recall are both 0."""

    prec = precision(y_true, y_pred, positive_label=positive_label)
    rec = recall(y_true, y_pred, positive_label=positive_label)

    if prec + rec == 0.0:
        return 0.0

    return float(2 * prec * rec / (prec + rec))
