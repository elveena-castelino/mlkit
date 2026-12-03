"""Tests for mlkit.model."""

from __future__ import annotations

import numpy as np
import pytest

from mlkit.exceptions import EmptyInputError, InvalidInputError
from mlkit.model import (
    _as_2d_float,
    _squared_distances,
    kmeans,
    knn_predict,
)


class TestAs2dFloat:
    def test_returns_float64_2d(self):
        out = _as_2d_float("X", [[1, 2], [3, 4]])
        assert out.dtype == np.float64
        assert out.shape == (2, 2)

    def test_empty_raises(self):
        with pytest.raises(EmptyInputError, match="X is empty"):
            _as_2d_float("X", [])

    def test_1d_raises(self):
        with pytest.raises(InvalidInputError, match="must be 2D, got 1D"):
            _as_2d_float("X", [1, 2, 3])

    def test_zero_columns_raises(self):
        with pytest.raises(InvalidInputError, match="at least one column"):
            _as_2d_float("X", [[], []])


class TestSquaredDistances:
    def test_known_values(self):
        a = np.array([[0.0], [3.0]])
        b = np.array([[0.0], [4.0]])

        d = _squared_distances(a, b)

        # [[0-0]^2, [0-4]^2] = [[0, 16]]
        # [[3-0]^2, [3-4]^2] = [[9, 1]]
        assert d.tolist() == [[0.0, 16.0], [9.0, 1.0]]

    def test_identical_points_give_zero(self):
        a = np.array([[1.0, 2.0]])
        b = np.array([[1.0, 2.0]])

        d = _squared_distances(a, b)

        assert d[0, 0] == pytest.approx(0.0, abs=1e-12)

    def test_shape_is_rows_by_rows(self):
        a = np.zeros((3, 2))
        b = np.zeros((5, 2))

        assert _squared_distances(a, b).shape == (3, 5)


class TestKnnPredict:
    def test_exact_match(self):
        X_train = [[0.0], [1.0], [2.0], [3.0]]
        y_train = [0, 0, 1, 1]
        X_test = [[0.1], [2.9]]

        preds, _ = knn_predict(X_train, y_train, X_test, k=1)

        assert preds.tolist() == [0, 1]

    def test_k_equals_one_is_nearest(self):
        X_train = [[0.0], [10.0]]
        y_train = [5, 9]
        X_test = [[4.0]]

        preds, _ = knn_predict(X_train, y_train, X_test, k=1)

        assert preds.tolist() == [5]

    def test_majority_vote(self):
        X_train = [[0.0], [0.1], [0.2], [10.0]]
        y_train = [1, 1, 1, 2]
        X_test = [[0.15]]

        preds, _ = knn_predict(X_train, y_train, X_test, k=3)

        assert preds.tolist() == [1]

    def test_tie_goes_to_lowest_label(self):
        # Two neighbours, one of each class, at equal distance.
        X_train = [[0.0], [2.0]]
        y_train = [7, 3]
        X_test = [[1.0]]

        preds, _ = knn_predict(X_train, y_train, X_test, k=2)

        assert preds.tolist() == [3]

    def test_tie_ignores_label_order_in_training(self):
        # Same tie, labels swapped in the training arrays. The winner
        # must still be the lower label, not the first one seen.
        X_train = [[0.0], [2.0]]
        y_train = [3, 7]
        X_test = [[1.0]]

        preds, _ = knn_predict(X_train, y_train, X_test, k=2)

        assert preds.tolist() == [3]

    def test_chunk_size_does_not_change_results(self):
        X_train = [[float(i)] for i in range(10)]
        y_train = [i % 2 for i in range(10)]
        X_test = [[float(i) + 0.5] for i in range(10)]

        a, _ = knn_predict(X_train, y_train, X_test, k=3, chunk_size=1)
        b, _ = knn_predict(X_train, y_train, X_test, k=3, chunk_size=100)

        assert np.array_equal(a, b)

    def test_chunking_covers_every_test_row(self):
        X_train = [[float(i)] for i in range(5)]
        y_train = [0, 0, 0, 1, 1]
        X_test = [[float(i)] for i in range(7)]

        preds, dists = knn_predict(X_train, y_train, X_test, k=1, chunk_size=3)

        assert preds.shape == (7,)
        assert dists.shape == (7,)

    def test_mean_distance_is_zero_for_training_points(self):
        X_train = [[0.0], [10.0]]
        y_train = [0, 1]
        X_test = [[0.0], [10.0]]

        _, dists = knn_predict(X_train, y_train, X_test, k=1)

        assert dists.tolist() == pytest.approx([0.0, 0.0], abs=1e-9)

    def test_mean_distance_is_euclidean(self):
        X_train = [[0.0]]
        y_train = [0]
        X_test = [[3.0]]

        _, dists = knn_predict(X_train, y_train, X_test, k=1)

        assert dists[0] == pytest.approx(3.0)

    def test_k_zero_raises(self):
        with pytest.raises(InvalidInputError, match="k must be at least 1"):
            knn_predict([[0.0]], [0], [[0.0]], k=0)

    def test_chunk_size_zero_raises(self):
        with pytest.raises(InvalidInputError, match="chunk_size must be at least 1"):
            knn_predict([[0.0]], [0], [[0.0]], chunk_size=0)

    def test_y_not_1d_raises(self):
        with pytest.raises(InvalidInputError, match="y_train must be 1D"):
            knn_predict([[0.0], [1.0]], [[0], [1]], [[0.0]])

    def test_length_mismatch_raises(self):
        with pytest.raises(InvalidInputError, match="length mismatch"):
            knn_predict([[0.0], [1.0]], [0], [[0.0]])

    def test_column_mismatch_raises(self):
        with pytest.raises(InvalidInputError, match="column mismatch"):
            knn_predict([[0.0, 1.0]], [0], [[0.0]])

    def test_k_larger_than_training_raises(self):
        with pytest.raises(InvalidInputError, match="larger than the 2 training rows"):
            knn_predict([[0.0], [1.0]], [0, 1], [[0.0]], k=3)


class TestKmeans:
    def test_two_well_separated_clusters(self):
        X = [[0.0], [0.1], [0.2], [10.0], [10.1], [10.2]]

        labels, centroids, _inertia = kmeans(X, k=2, seed=0)

        assert labels[:3].tolist() == [labels[0]] * 3
        assert labels[3:].tolist() == [labels[3]] * 3
        assert labels[0] != labels[3]
        assert centroids.shape == (2, 1)

    def test_inertia_matches_hand_calculation(self):
        # Cluster A: 0.0, 0.1, 0.2 -> mean 0.1 -> squared distances 0.01, 0, 0.01
        # Cluster B: 10.0, 10.1, 10.2 -> mean 10.1 -> same, 0.02
        X = [[0.0], [0.1], [0.2], [10.0], [10.1], [10.2]]

        _, _, inertia = kmeans(X, k=2, seed=0)

        assert inertia == pytest.approx(0.04, abs=1e-9)

    def test_centroids_are_cluster_means(self):
        X = [[0.0], [0.2], [10.0], [10.2]]

        labels, centroids, _ = kmeans(X, k=2, seed=0)

        a = centroids[labels[0]]
        b = centroids[labels[2]]

        assert a[0] == pytest.approx(0.1)
        assert b[0] == pytest.approx(10.1)

    def test_same_seed_same_labels(self):
        X = [[float(i)] for i in range(10)]

        a, ca, ia = kmeans(X, k=3, seed=42)
        b, cb, ib = kmeans(X, k=3, seed=42)

        assert np.array_equal(a, b)
        assert np.array_equal(ca, cb)
        assert ia == pytest.approx(ib)

    def test_k_equals_one_puts_everything_together(self):
        X = [[0.0], [1.0], [2.0]]

        labels, centroids, inertia = kmeans(X, k=1, seed=0)

        assert labels.tolist() == [0, 0, 0]
        assert centroids[0, 0] == pytest.approx(1.0)
        # (0-1)^2 + (1-1)^2 + (2-1)^2 = 2
        assert inertia == pytest.approx(2.0)

    def test_k_equals_n_gives_zero_inertia(self):
        X = [[0.0], [1.0], [2.0]]

        labels, _, inertia = kmeans(X, k=3, seed=0)

        assert sorted(labels.tolist()) == [0, 1, 2]
        assert inertia == pytest.approx(0.0, abs=1e-9)

    def test_separates_well_spread_data(self):
        X = [[0.0], [0.1], [10.0], [10.1]]

        labels, _, inertia = kmeans(X, k=2, seed=0)

        assert labels[0] == labels[1]
        assert labels[2] == labels[3]
        assert labels[0] != labels[2]
        # (0-0.05)^2 + (0.1-0.05)^2 + (10-10.05)^2 + (10.1-10.05)^2
        # = 0.0025 * 4 = 0.01
        assert inertia == pytest.approx(0.01, abs=1e-9)

    def test_two_columns(self):
        X = [[0.0, 0.0], [0.1, 0.1], [10.0, 10.0], [10.1, 10.1]]

        labels, centroids, _ = kmeans(X, k=2, seed=0)

        assert centroids.shape == (2, 2)
        assert labels[0] == labels[1]
        assert labels[2] == labels[3]
        assert labels[0] != labels[2]

    def test_max_iter_zero_raises(self):
        with pytest.raises(InvalidInputError, match="max_iter must be at least 1"):
            kmeans([[0.0]], k=1, max_iter=0)

    def test_k_zero_raises(self):
        with pytest.raises(InvalidInputError, match="k must be between 1 and 3"):
            kmeans([[0.0], [1.0], [2.0]], k=0)

    def test_k_larger_than_rows_raises(self):
        with pytest.raises(InvalidInputError, match="k must be between 1 and 2"):
            kmeans([[0.0], [1.0]], k=3)

    def test_empty_raises(self):
        with pytest.raises(EmptyInputError, match="X is empty"):
            kmeans([], k=1)
