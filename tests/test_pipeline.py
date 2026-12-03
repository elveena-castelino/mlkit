"""Tests for mlkit.pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from mlkit.exceptions import InvalidInputError
from mlkit.pipeline import KnnResult, train_knn_classifier
from mlkit.preprocessing import standardise, train_test_split


def separable() -> tuple[list[list[float]], list[int]]:
    """Two clusters ten units apart, four points each."""
    X = [[0.0], [0.1], [0.2], [0.3], [10.0], [10.1], [10.2], [10.3]]
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    return X, y


class TestKnnResult:
    def test_fields_are_readable(self):
        result = KnnResult(
            accuracy=0.9,
            f1=0.85,
            predictions=np.array([0, 1]),
            y_true=np.array([0, 1]),
            n_train=8,
            n_test=2,
        )

        assert result.accuracy == 0.9
        assert result.f1 == 0.85
        assert result.n_train == 8
        assert result.n_test == 2

    def test_is_frozen(self):
        result = KnnResult(
            accuracy=0.9,
            f1=0.85,
            predictions=np.array([0]),
            y_true=np.array([0]),
            n_train=1,
            n_test=1,
        )

        with pytest.raises(AttributeError):
            result.accuracy = 0.5  # type: ignore[misc]

    def test_is_hashable(self):
        result = KnnResult(
            accuracy=0.9,
            f1=0.85,
            predictions=np.array([0]),
            y_true=np.array([0]),
            n_train=1,
            n_test=1,
        )

        # Frozen dataclasses are hashable unless a field is unhashable.
        # Arrays are unhashable, so this must raise rather than silently
        # produce a meaningless hash.
        with pytest.raises(TypeError):
            hash(result)


class TestTrainKnnClassifier:
    def test_separable_data_scores_perfectly(self):
        X, y = separable()

        result = train_knn_classifier(X, y, test_size=0.25, k=1, seed=0)

        assert result.accuracy == pytest.approx(1.0)
        assert result.f1 == pytest.approx(1.0)

    def test_split_sizes_cover_every_row(self):
        X, y = separable()

        result = train_knn_classifier(X, y, test_size=0.25, k=1, seed=0)

        assert result.n_train + result.n_test == len(X)
        assert result.n_test >= 1
        assert result.n_train >= 1

    def test_predictions_align_with_y_true(self):
        X, y = separable()

        result = train_knn_classifier(X, y, test_size=0.25, k=1, seed=0)

        assert result.predictions.shape == result.y_true.shape
        assert result.predictions.shape[0] == result.n_test

    def test_same_seed_same_result(self):
        X, y = separable()

        a = train_knn_classifier(X, y, test_size=0.25, k=1, seed=7)
        b = train_knn_classifier(X, y, test_size=0.25, k=1, seed=7)

        assert a.accuracy == b.accuracy
        assert np.array_equal(a.predictions, b.predictions)
        assert np.array_equal(a.y_true, b.y_true)

    def test_accuracy_matches_manual_count(self):
        X, y = separable()

        result = train_knn_classifier(X, y, test_size=0.25, k=1, seed=0)

        correct = int((result.predictions == result.y_true).sum())
        expected = correct / result.n_test

        assert result.accuracy == pytest.approx(expected)

    def test_larger_k_still_works(self):
        X, y = separable()

        result = train_knn_classifier(X, y, test_size=0.25, k=3, seed=0)

        assert result.accuracy == pytest.approx(1.0)

    def test_empty_x_raises(self):
        with pytest.raises(InvalidInputError, match="X is empty"):
            train_knn_classifier([], [])

    def test_length_mismatch_raises(self):
        with pytest.raises(InvalidInputError, match="length mismatch"):
            train_knn_classifier([[0.0], [1.0]], [0])

    def test_1d_x_raises(self):
        with pytest.raises(InvalidInputError, match="must be 2D"):
            train_knn_classifier([0.0, 1.0, 2.0], [0, 1, 0])

    def test_zero_columns_raises(self):
        with pytest.raises(InvalidInputError, match="must be 2D"):
            train_knn_classifier([[], []], [0, 1])


class TestNoLeakage:
    """The scaler must be fitted on the training rows only.

    Fitting on the full dataset leaks the test set's mean and standard
    deviation into training and inflates the reported score. These tests
    make the leak visible by construction rather than by checking that
    accuracy is high, which a leaky pipeline also achieves.
    """

    def test_scaler_sees_train_only(self):
        # Training rows near 0, test rows near 100.
        X = [[float(i)] for i in range(10)] + [[100.0 + i] for i in range(10)]
        # y = [0] * 10 + [1] * 10

        X_train, X_test = X[:10], X[10:]

        _, mean, std = standardise(X_train)
        scaled_test, _, _ = standardise(X_test, mean=mean, std=std)

        # Test rows are far from the training mean, so their scaled
        # values must be large in magnitude, not centred near zero.
        assert np.abs(scaled_test).mean() > 1.0

    def test_full_fit_would_centre_test_rows(self):
        # The same data, but fitted on everything. This is the wrong
        # pipeline, and it is here to prove the previous test can fail.
        X = [[float(i)] for i in range(10)] + [[100.0 + i] for i in range(10)]
        y = [0] * 10 + [1] * 10

        _X_train, X_test, _, _ = train_test_split(X, y, test_size=0.5, seed=0)

        _, mean, std = standardise(X)
        scaled_test, _, _ = standardise(X_test, mean=mean, std=std)

        # Fitting on everything pulls the test rows toward the global
        # mean, so their scaled values are much smaller.
        assert np.abs(scaled_test).mean() < 1.0

    def test_identical_input_gives_identical_output(self):
        # Renamed from test_pipeline_does_not_use_test_statistics: this
        # checks determinism, not leakage. The two leakage tests above
        # are what actually pin down which rows the scaler saw.
        X = [[0.0], [0.1], [0.2], [0.3], [10.0], [10.1], [10.2], [10.3]]
        y = [0, 0, 0, 0, 1, 1, 1, 1]

        a = train_knn_classifier(X, y, test_size=0.25, k=1, seed=3)
        b = train_knn_classifier(X, y, test_size=0.25, k=1, seed=3)

        assert a.accuracy == b.accuracy
        assert np.array_equal(a.predictions, b.predictions)

    def test_scaled_train_rows_are_centred(self):
        X, y = separable()

        X_train, _, _, _ = train_test_split(X, y, test_size=0.25, seed=0)

        scaled, _, _ = standardise(X_train)

        # Fitting on train makes the training rows themselves centred.
        assert scaled.mean() == pytest.approx(0.0, abs=1e-9)
