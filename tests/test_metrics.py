"""Tests for mlkit.metrics"""

import pytest

from mlkit.exceptions import EmptyInputError, InvalidInputError
from mlkit.metrics import accuracy, f1, precision, recall


class TestAccuracy:
    def test_perfect(self):
        assert accuracy([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0

    def test_all_wrong(self):
        assert accuracy([1, 0, 1, 0], [0, 1, 0, 1]) == 0.0

    def test_half(self):
        assert accuracy([1, 1, 0, 0], [1, 0, 1, 0]) == 0.5

    def test_empty_raises(self):
        with pytest.raises(EmptyInputError):
            accuracy([], [])

    def test_dtype_mismatch_raises(self):
        with pytest.raises(InvalidInputError):
            accuracy([1.0, 0.0], [1, 0])


class TestPrecision:
    def test_perfect(self):
        assert precision([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0

    def test_false_positives_lower_it(self):
        # predicted positive 3 times, only 2 were truly positive
        assert precision([1, 1, 0, 0], [1, 1, 1, 0]) == pytest.approx(2 / 3)

    def test_no_predicted_positives_returns_zero(self):
        assert precision([1, 0, 1], [0, 0, 0]) == 0.0

    def test_custom_label(self):
        assert precision([2, 2, 0], [2, 0, 0], positive_label=2) == 1.0


class TestRecall:
    def test_perfect(self):
        assert recall([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0

    def test_false_negatives_lower_it(self):
        # 3 actual positives, only 2 caught
        assert recall([1, 1, 1, 0], [1, 1, 0, 0]) == pytest.approx(2 / 3)

    def test_no_actual_positives_returns_zero(self):
        assert recall([0, 0, 0], [1, 0, 0]) == 0.0


class TestF1:
    def test_perfect(self):
        assert f1([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0

    def test_balanced(self):
        # precision = 2/3, recall = 2/3 -> f1 = 2/3
        assert f1([1, 1, 1, 0], [1, 1, 0, 1]) == pytest.approx(2 / 3)

    def test_zero_when_both_zero(self):
        assert f1([1, 0], [0, 1]) == 0.0


class TestInputValidation:
    """Direct tests for the shared _as_int_array guards."""

    def test_2d_input_raises(self):
        with pytest.raises(InvalidInputError, match="must be 1D"):
            accuracy([[1, 0], [1, 0]], [1, 0])

    def test_2d_input_raises_on_y_pred(self):
        with pytest.raises(InvalidInputError, match="must be 1D"):
            accuracy([1, 0], [[1, 0], [1, 0]])

    def test_float_dtype_raises_on_y_pred(self):
        with pytest.raises(InvalidInputError, match="must contain integers"):
            accuracy([1, 0], [1.0, 0.0])

    def test_length_mismatch_raises(self):
        with pytest.raises(InvalidInputError, match="length mismatch"):
            accuracy([1, 0, 1], [1, 0])
