"""Preprocessing: splitting, scaling and encoding.

Every scaler follows the same contract:

    scaled, params = fit_and_apply(X_train)      # fit on train
    test_scaled, _ = apply(X_test, **params)     # reuse on test

Fitting on the test set leaks information and inflates your score. Always
fit on train, apply to test.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

from mlkit.exceptions import EmptyInputError, InvalidInputError

FloatArray: TypeAlias = npt.NDArray[np.float64]
ArrayLike: TypeAlias = Sequence[Sequence[float]] | npt.NDArray[np.float64]


def _as_2d_float(name: str, X: ArrayLike) -> FloatArray:
    """Convert to a 2D float array, raising on bad input."""
    if len(X) == 0:
        raise EmptyInputError(f"{name} is empty")

    arr = np.asarray(X, dtype=np.float64)

    if arr.ndim != 2:
        raise InvalidInputError(f"{name} must be 2D, got {arr.ndim}D instead.")

    if arr.shape[1] == 0:
        raise InvalidInputError(f"{name} must have at least one column.")

    return arr


def train_test_split(
    X: ArrayLike,
    y: Sequence[int] | npt.NDArray[np.int_],
    *,
    test_size: float = 0.2,
    seed: int | None = None,
) -> tuple[FloatArray, FloatArray, npt.NDArray[np.int_], npt.NDArray[np.int_]]:
    """Shuffle and split X and y into train and test sets.

    Args:
        X: 2D feature matrix, one row per sample.
        y: 1D labels, same length as X.
        test_size: Fraction in (0, 1) held out for testing.
        seed: Random seed for reproducible shuffling.

    Returns:
        (X_train, X_test, y_train, y_test).

    Raises:
        EmptyInputError: if X is empty.
        InvalidInputError: if X is not 2D, lengths differ, X has no columns,
            or test_size is not strictly between 0 and 1.
    """
    if not 0.0 < test_size < 1.0:
        raise InvalidInputError(f"test_size must be in (0, 1), got {test_size}")

    Xa = _as_2d_float("X", X)
    ya = np.asarray(y)

    if ya.ndim != 1:
        raise InvalidInputError(f"y must be 1D, got {ya.ndim}D instead.")

    if Xa.shape[0] != ya.shape[0]:
        raise InvalidInputError(f"length mismatch: X has {Xa.shape[0]} rows, y has {ya.shape[0]}")

    n = int(Xa.shape[0])
    n_test = round(n * test_size)

    if n_test == 0 or n_test == n:
        raise InvalidInputError(f"test_size={test_size} on {n} samples gives an empty split.")

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)

    test_idx = idx[:n_test]
    train_idx = idx[n_test:]

    return Xa[train_idx], Xa[test_idx], ya[train_idx], ya[test_idx]


def standardise(
    X: ArrayLike,
    *,
    mean: FloatArray | None = None,
    std: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Z-score each column: (x - mean) / std.

    With mean and std omitted, they are computed from X (fit mode).
    With them supplied, they are used as given (transform mode).

    Args:
        X: 2D array, one row per sample.
        mean: Per-column means. Computed from X if None.
        std: Per-column standard deviations. Computed from X if None.

    Returns:
        (scaled, mean, std). Always return the parameters so the caller
        can apply the same transform to the test set.

    Raises:
        EmptyInputError: if X is empty.
        InvalidInputError: if X is not 2D, has no columns, or any column
            has zero standard deviation.
    """
    Xa = _as_2d_float("X", X)

    fitted = mean is None and std is None

    if fitted:
        m = Xa.mean(axis=0)
        s = Xa.std(axis=0)

        if np.any(s == 0):
            bad = int(np.flatnonzero(s == 0)[0])
            raise InvalidInputError(
                f"column {bad} has zero standard deviation; cannot standardise."
            )
    else:
        if mean is None or std is None:
            raise InvalidInputError("mean and std must be given together or not at all.")

        m = np.asarray(mean, dtype=np.float64)
        s = np.asarray(std, dtype=np.float64)

        if m.shape != (Xa.shape[1],) or s.shape != (Xa.shape[1],):
            raise InvalidInputError(
                f"mean and std must each have {Xa.shape[1]} values, "
                f"got {m.shape} and {s.shape}."
            )

        if np.any(s == 0):
            raise InvalidInputError("std contains a zero; cannot standardise.")

    return (Xa - m) / s, m, s


def min_max_scale(
    X: ArrayLike,
    *,
    min_: FloatArray | None = None,
    max_: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Scale each column to [0, 1]: (x - min) / (max - min).

    With min_ and max_ omitted, they are computed from X (fit mode).
    With them supplied, they are used as given (transform mode).

    Returns:
        (scaled, min_, max_).

    Raises:
        EmptyInputError: if X is empty.
        InvalidInputError: if X is not 2D, has no columns, or any column
            has zero range.
    """
    Xa = _as_2d_float("X", X)

    fitted = min_ is None and max_ is None

    if fitted:
        lo = Xa.min(axis=0)
        hi = Xa.max(axis=0)

        if np.any(hi == lo):
            bad = int(np.flatnonzero(hi == lo)[0])
            raise InvalidInputError(f"column {bad} has zero range; cannot min-max scale.")
    else:
        if min_ is None or max_ is None:
            raise InvalidInputError("min_ and max_ must be given together or not at all.")

        lo = np.asarray(min_, dtype=np.float64)
        hi = np.asarray(max_, dtype=np.float64)

        if lo.shape != (Xa.shape[1],) or hi.shape != (Xa.shape[1],):
            raise InvalidInputError(
                f"min_ and max_ must each have {Xa.shape[1]} values, "
                f"got {lo.shape} and {hi.shape}."
            )

        if np.any(hi == lo):
            raise InvalidInputError("max_ equals min_ in at least one column.")

    return (Xa - lo) / (hi - lo), lo, hi


def one_hot_encode(
    values: Sequence[Any],
    *,
    categories: Sequence[Any] | None = None,
) -> tuple[npt.NDArray[np.int_], list[Any]]:
    """One-hot encode a 1D sequence of labels.

    With categories omitted, they are the sorted unique values of `values`
    (fit mode). With them supplied, they are used as given (transform mode),
    so unseen labels in `values` raise.

    Returns:
        (matrix, categories). The matrix has one row per input value and
        one column per category, in the returned category order.

    Raises:
        EmptyInputError: if values is empty.
        InvalidInputError: if values is 2D, or contains a value not in
            categories.
    """
    if len(values) == 0:
        raise EmptyInputError("values is empty")

    arr = np.asarray(values, dtype=object)

    if arr.ndim != 1:
        raise InvalidInputError(f"values must be 1D, got {arr.ndim}D instead.")

    if categories is None:
        cats = list(dict.fromkeys(sorted(arr.tolist(), key=str)))
    else:
        cats = list(categories)

        if len(cats) == 0:
            raise InvalidInputError("categories is empty")

    index = {c: i for i, c in enumerate(cats)}
    matrix = np.zeros((arr.shape[0], len(cats)), dtype=np.int_)

    for row, value in enumerate(arr.tolist()):
        if value not in index:
            raise InvalidInputError(f"value {value!r} at row {row} is not in categories {cats}.")
        matrix[row, index[value]] = 1

    return matrix, cats
