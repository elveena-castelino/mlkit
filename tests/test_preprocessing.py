"""Tests for mlkit.preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from mlkit.exceptions import EmptyInputError, InvalidInputError
from mlkit.preprocessing import (
    _as_2d_float,
    min_max_scale,
    one_hot_encode,
    standardise,
    train_test_split,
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


class TestTrainTestSplit:
    def test_split_sizes(self):
        X = [[float(i), float(i)] for i in range(10)]
        y = list(range(10))

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, seed=0)

        assert X_tr.shape == (7, 2)
        assert X_te.shape == (3, 2)
        assert y_tr.shape == (7,)
        assert y_te.shape == (3,)

    def test_rows_and_labels_stay_paired(self):
        X = [[float(i), float(i * 10)] for i in range(20)]
        y = list(range(20))

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, seed=7)

        assert np.array_equal(X_tr[:, 0], y_tr.astype(float))
        assert np.array_equal(X_te[:, 0], y_te.astype(float))

    def test_no_overlap_and_full_coverage(self):
        X = [[float(i)] for i in range(10)]
        y = list(range(10))

        _, _, y_tr, y_te = train_test_split(X, y, test_size=0.4, seed=3)

        assert set(y_tr.tolist()).isdisjoint(set(y_te.tolist()))
        assert set(y_tr.tolist()) | set(y_te.tolist()) == set(range(10))

    def test_same_seed_same_split(self):
        X = [[float(i)] for i in range(10)]
        y = list(range(10))

        a = train_test_split(X, y, test_size=0.3, seed=42)
        b = train_test_split(X, y, test_size=0.3, seed=42)

        assert np.array_equal(a[2], b[2])
        assert np.array_equal(a[3], b[3])

    def test_different_seed_different_split(self):
        X = [[float(i)] for i in range(20)]
        y = list(range(20))

        a = train_test_split(X, y, test_size=0.5, seed=1)
        b = train_test_split(X, y, test_size=0.5, seed=2)

        assert not np.array_equal(a[3], b[3])

    def test_test_size_zero_raises(self):
        with pytest.raises(InvalidInputError, match="must be in"):
            train_test_split([[1.0]], [0], test_size=0.0)

    def test_test_size_one_raises(self):
        with pytest.raises(InvalidInputError, match="must be in"):
            train_test_split([[1.0]], [0], test_size=1.0)

    def test_length_mismatch_raises(self):
        with pytest.raises(InvalidInputError, match="length mismatch"):
            train_test_split([[1.0], [2.0]], [0])

    def test_y_not_1d_raises(self):
        with pytest.raises(InvalidInputError, match="y must be 1D"):
            train_test_split([[1.0], [2.0]], [[0], [1]])

    def test_empty_split_raises(self):
        with pytest.raises(InvalidInputError, match="empty split"):
            train_test_split([[1.0], [2.0]], [0, 1], test_size=0.2)


class TestStandardise:
    def test_fit_mode_returns_zero_mean_unit_std(self):
        X = [[1.0], [2.0], [3.0], [4.0], [5.0]]

        scaled, m, s = standardise(X)

        assert scaled.mean() == pytest.approx(0.0)
        assert scaled.std() == pytest.approx(1.0)
        assert m[0] == pytest.approx(3.0)
        assert s[0] == pytest.approx(np.std([1, 2, 3, 4, 5]))

    def test_fit_mode_per_column(self):
        X = [[1.0, 10.0], [3.0, 30.0]]

        _, m, s = standardise(X)

        assert m.tolist() == pytest.approx([2.0, 20.0])
        assert s.tolist() == pytest.approx([1.0, 10.0])

    def test_transform_mode_uses_given_params(self):
        scaled, m, s = standardise([[5.0]], mean=np.array([3.0]), std=np.array([2.0]))

        assert scaled[0, 0] == pytest.approx(1.0)
        assert m[0] == pytest.approx(3.0)
        assert s[0] == pytest.approx(2.0)

    def test_does_not_leak_test_data(self):
        train = [[0.0], [2.0]]
        test = [[100.0]]

        _, m, s = standardise(train)
        scaled_test, _, _ = standardise(test, mean=m, std=s)

        assert m[0] == pytest.approx(1.0)
        assert s[0] == pytest.approx(1.0)
        assert scaled_test[0, 0] == pytest.approx(99.0)

    def test_zero_std_raises(self):
        with pytest.raises(InvalidInputError, match="column 1 has zero standard deviation"):
            standardise([[1.0, 5.0], [2.0, 5.0]])

    def test_half_fitted_raises(self):
        with pytest.raises(InvalidInputError, match="must be given together"):
            standardise([[1.0]], mean=np.array([1.0]))

    def test_wrong_param_shape_raises(self):
        with pytest.raises(InvalidInputError, match="must each have 2 values"):
            standardise([[1.0, 2.0]], mean=np.array([1.0]), std=np.array([1.0]))

    def test_zero_std_in_params_raises(self):
        with pytest.raises(InvalidInputError, match="std contains a zero"):
            standardise([[1.0]], mean=np.array([0.0]), std=np.array([0.0]))


class TestMinMaxScale:
    def test_fit_mode_scales_to_unit_range(self):
        X = [[0.0], [5.0], [10.0]]

        scaled, lo, hi = min_max_scale(X)

        assert scaled.min() == pytest.approx(0.0)
        assert scaled.max() == pytest.approx(1.0)
        assert lo[0] == pytest.approx(0.0)
        assert hi[0] == pytest.approx(10.0)

    def test_fit_mode_per_column(self):
        X = [[1.0, 100.0], [3.0, 200.0]]

        _, lo, hi = min_max_scale(X)

        assert lo.tolist() == pytest.approx([1.0, 100.0])
        assert hi.tolist() == pytest.approx([3.0, 200.0])

    def test_transform_mode_can_exceed_unit_range(self):
        scaled, _, _ = min_max_scale([[20.0]], min_=np.array([0.0]), max_=np.array([10.0]))

        assert scaled[0, 0] == pytest.approx(2.0)

    def test_zero_range_raises(self):
        with pytest.raises(InvalidInputError, match="column 1 has zero range"):
            min_max_scale([[1.0, 5.0], [2.0, 5.0]])

    def test_half_fitted_raises(self):
        with pytest.raises(InvalidInputError, match="must be given together"):
            min_max_scale([[1.0]], min_=np.array([0.0]))

    def test_wrong_param_shape_raises(self):
        with pytest.raises(InvalidInputError, match="must each have 2 values"):
            min_max_scale([[1.0, 2.0]], min_=np.array([0.0]), max_=np.array([1.0]))

    def test_equal_params_raise(self):
        with pytest.raises(InvalidInputError, match="max_ equals min_"):
            min_max_scale([[1.0]], min_=np.array([3.0]), max_=np.array([3.0]))


class TestOneHotEncode:
    def test_fit_mode_basic(self):
        matrix, cats = one_hot_encode(["b", "a", "b"])

        assert cats == ["a", "b"]
        assert matrix.tolist() == [[0, 1], [1, 0], [0, 1]]

    def test_fit_mode_sorts_categories(self):
        _, cats = one_hot_encode(["z", "m", "a"])

        assert cats == ["a", "m", "z"]

    def test_transform_mode_uses_given_categories(self):
        matrix, cats = one_hot_encode(["a", "c"], categories=["a", "b", "c"])

        assert cats == ["a", "b", "c"]
        assert matrix.tolist() == [[1, 0, 0], [0, 0, 1]]

    def test_unseen_value_raises(self):
        with pytest.raises(InvalidInputError, match="is not in categories"):
            one_hot_encode(["d"], categories=["a", "b"])

    def test_empty_values_raise(self):
        with pytest.raises(EmptyInputError, match="values is empty"):
            one_hot_encode([])

    def test_2d_values_raise(self):
        with pytest.raises(InvalidInputError, match="values must be 1D"):
            one_hot_encode([["a"], ["b"]])

    def test_empty_categories_raise(self):
        with pytest.raises(InvalidInputError, match="categories is empty"):
            one_hot_encode(["a"], categories=[])
