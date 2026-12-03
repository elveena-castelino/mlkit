"""Tests for mlkit.utils."""

import pytest

from mlkit.exceptions import EmptyInputError, InvalidInputError
from mlkit.utils import chunked, normalise, normalize


# normalise / normalize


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


def test_normalize_is_alias():
    assert normalize is normalise
    assert normalize([0.0, 10.0]) == [0.0, 1.0]


# chunked


def test_chunked_even_split():
    assert list(chunked([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]


def test_chunked_uneven_last_chunk():
    assert list(chunked([1, 2, 3, 4], 3)) == [[1, 2, 3], [4]]


def test_chunked_exact_multiple():
    assert list(chunked([1, 2, 3, 4], 2)) == [[1, 2], [3, 4]]


def test_chunked_empty_yields_nothing():
    assert list(chunked([], 2)) == []


def test_chunked_bad_size_raises():
    with pytest.raises(InvalidInputError):
        chunked([1, 2, 3], 0)


def test_chunked_negative_size_raises():
    with pytest.raises(InvalidInputError):
        chunked([1, 2, 3], -1)


def test_chunked_rejects_bool_size():
    with pytest.raises(InvalidInputError):
        chunked([1, 2, 3], True)


def test_chunked_rejects_float_size():
    with pytest.raises(InvalidInputError):
        chunked([1, 2, 3], 2.0)  # type: ignore[arg-type]


def test_chunked_accepts_generator():
    def source():
        yield from (1, 2, 3, 4, 5)

    assert list(chunked(source(), 2)) == [[1, 2], [3, 4], [5]]


def test_chunked_is_lazy():
    def infinite():
        n = 0
        while True:
            yield n
            n += 1

    gen = chunked(infinite(), 3)
    assert next(gen) == [0, 1, 2]
    assert next(gen) == [3, 4, 5]
