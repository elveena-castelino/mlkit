"""Models: k-nearest neighbours and k-means, from scratch.

Both are written with explicit loops over small pieces rather than one
big vectorised expression, because the point of this module is to show
the algorithm, not to be fast. The one exception is the distance matrix,
which is vectorised because a Python loop over every pair would be too
slow to demonstrate on real data.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from mlkit.exceptions import EmptyInputError, InvalidInputError
from mlkit.utils import chunked

FloatArray: TypeAlias = npt.NDArray[np.float64]
IntArray: TypeAlias = npt.NDArray[np.int_]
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


def _squared_distances(a: FloatArray, b: FloatArray) -> FloatArray:
    """Pairwise squared Euclidean distances between rows of a and rows of b.

    Uses the identity ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x.y, which turns
    the whole computation into one matrix multiply.
    """
    a_sq = np.sum(a * a, axis=1)[:, np.newaxis]
    b_sq = np.sum(b * b, axis=1)[np.newaxis, :]
    result: FloatArray = a_sq + b_sq - 2.0 * (a @ b.T)
    return result


def knn_predict(
    X_train: ArrayLike,
    y_train: Sequence[int] | npt.NDArray[np.int_],
    X_test: ArrayLike,
    *,
    k: int = 3,
    chunk_size: int = 256,
) -> tuple[IntArray, FloatArray]:
    """Classify X_test by majority vote of its k nearest training points.

    The test set is processed in chunks so that the distance matrix never
    holds more than chunk_size rows at once. On a large test set this is
    the difference between a few megabytes and several gigabytes.

    Args:
        X_train: 2D training features.
        y_train: 1D training labels, one per training row.
        X_test: 2D test features, same number of columns as X_train.
        k: Number of neighbours to vote. Must be positive and no larger
            than the number of training rows.
        chunk_size: Rows of X_test to process per batch.

    Returns:
        (predictions, mean_distance). predictions has one label per test
        row. mean_distance is the mean distance to the k neighbours for
        each test row, useful for spotting points the model is unsure about.

    Raises:
        EmptyInputError: if X_train or X_test is empty.
        InvalidInputError: if shapes disagree, k is out of range, or
            chunk_size is not positive.
    """
    if k < 1:
        raise InvalidInputError(f"k must be at least 1, got {k}")

    if chunk_size < 1:
        raise InvalidInputError(f"chunk_size must be at least 1, got {chunk_size}")

    Xtr = _as_2d_float("X_train", X_train)
    Xte = _as_2d_float("X_test", X_test)
    ytr = np.asarray(y_train)

    if ytr.ndim != 1:
        raise InvalidInputError(f"y_train must be 1D, got {ytr.ndim}D instead.")

    if Xtr.shape[0] != ytr.shape[0]:
        raise InvalidInputError(
            f"length mismatch: X_train has {Xtr.shape[0]} rows, " f"y_train has {ytr.shape[0]}"
        )

    if Xtr.shape[1] != Xte.shape[1]:
        raise InvalidInputError(
            f"column mismatch: X_train has {Xtr.shape[1]} columns, " f"X_test has {Xte.shape[1]}"
        )

    if k > Xtr.shape[0]:
        raise InvalidInputError(f"k={k} is larger than the {Xtr.shape[0]} training rows.")

    predictions = np.empty(Xte.shape[0], dtype=np.int_)
    mean_distance = np.empty(Xte.shape[0], dtype=np.float64)

    offset = 0

    for batch in chunked(Xte, chunk_size):
        dist = _squared_distances(np.asarray(batch), Xtr)

        # k smallest per row, unsorted, then sorted so ties break by
        # distance rather than by column order.
        nearest = np.argsort(dist, axis=1, kind="stable")[:, :k]

        for row, neighbours in enumerate(nearest):
            votes = Counter(ytr[neighbours].tolist())
            best = max(votes.values())
            # Decision 1: among tied classes, the lowest label wins.
            winner = min(label for label, count in votes.items() if count == best)

            predictions[offset + row] = winner
            mean_distance[offset + row] = float(np.sqrt(dist[row, neighbours]).mean())

        offset += len(batch)

    return predictions, mean_distance


def kmeans(
    X: ArrayLike,
    *,
    k: int = 3,
    max_iter: int = 100,
    seed: int | None = None,
) -> tuple[IntArray, FloatArray, float]:
    """Cluster X into k groups by minimising within-cluster squared distance.

    Centroids start as k distinct rows chosen at random from X (decision 3).
    This is the textbook initialisation; k-means++ is what production code
    uses, because it spreads the starting centroids out and converges to a
    better local minimum more often.

    Args:
        X: 2D data, one row per point.
        k: Number of clusters. Must be between 1 and the number of rows.
        max_iter: Maximum Lloyd iterations before giving up on convergence.
        seed: Random seed for choosing the initial centroids.

    Returns:
        (labels, centroids, inertia). labels[i] is the cluster of row i.
        centroids has shape (k, n_columns). inertia is the sum of squared
        distances from each point to its centroid (decision 2).

    Raises:
        EmptyInputError: if X is empty.
        InvalidInputError: if X is not 2D, k is out of range, or
            max_iter is not positive.
    """
    if max_iter < 1:
        raise InvalidInputError(f"max_iter must be at least 1, got {max_iter}")

    Xa = _as_2d_float("X", X)
    n = Xa.shape[0]

    if k < 1 or k > n:
        raise InvalidInputError(f"k must be between 1 and {n}, got {k}")

    rng = np.random.default_rng(seed)
    start = rng.choice(n, size=k, replace=False)
    centroids = Xa[start].copy()

    # Start at -1 so the first comparison can never match and at least
    # one centroid update always runs. Without this, k=1 exits on the
    # first pass and returns the seed point as the centroid.
    labels = np.full(n, -1, dtype=np.int_)

    for _ in range(max_iter):
        dist = _squared_distances(Xa, centroids)
        new_labels = np.argmin(dist, axis=1).astype(np.int_)

        if np.array_equal(new_labels, labels):
            labels = new_labels
            break

        labels = new_labels

        for cluster in range(k):
            members = Xa[labels == cluster]

            if len(members) > 0:
                centroids[cluster] = members.mean(axis=0)
            # An empty cluster keeps its previous centroid. Re-seeding it
            # is what k-means++ does better; see the docstring.

    final_dist = _squared_distances(Xa, centroids)
    inertia = float(np.min(final_dist, axis=1).sum())

    return labels, centroids, inertia
