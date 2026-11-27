"""Tests for mlkit.utils"""

import pytest

from mlkit.exceptions import EmptyInputError, InvalidInputError
from mlkit.utils import chunked, normalise


def test_normalise_basic():
    assert normalise([1.0, 2.0, 3.0]) == [0.0, 0.5, 1.0]


def test_normalise_negative():
    assert normalise([-10.0, 0.0, 10.0]) == [0.0, 0.5, 1.0]


def test_normalise_empty():
    with pytest.raises(EmptyInputError):
        normalise([])


def test_normalise_all_equal():
    with pytest.raises(InvalidInputError):
        normalise([5.0, 5.0, 5.0])


def test_chunked_even_split():
    assert chunked([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]


def test_chunked_bad_size_raises():
    with pytest.raises(InvalidInputError):
        chunked([1, 2, 3], 0)


def test_chunked_empty_raises():
    with pytest.raises(EmptyInputError):
        chunked([], 2)
