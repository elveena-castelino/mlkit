"""Small, dependency-free utilities."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import TypeVar

from mlkit.exceptions import EmptyInputError, InvalidInputError

T = TypeVar("T")


def normalise(values: Sequence[float]) -> list[float]:
    """Scale values to the range [0, 1].

    Raises:
        EmptyInputError: if values is empty.
        InvalidInputError: if all values are equal (cannot scale).
    """
    if len(values) == 0:
        raise EmptyInputError("normalise() received an empty sequence.")

    lo = min(values)
    hi = max(values)

    if lo == hi:
        raise InvalidInputError(f"normalise() needs at least two distinct values, got all {lo}.")

    span = hi - lo
    return [(v - lo) / span for v in values]


# Spec spelling (preprocessing.py / downstream capstones) — same function object.
normalize = normalise


def _batches[T](items: Iterable[T], size: int) -> Iterator[list[T]]:
    """Inner generator: yield consecutive chunks of length size."""
    batch: list[T] = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []

    if batch:
        yield batch


def chunked[T](items: Iterable[T], size: int) -> Iterator[list[T]]:
    """Yield consecutive chunks of length size. The final chunk may be shorter.

    Validates size eagerly (at call time), then streams items lazily.
    Yields nothing if items is empty.

    Raises:
        InvalidInputError: if size is not a positive int (bool is rejected).
    """
    if isinstance(size, bool) or not isinstance(size, int):
        raise InvalidInputError(f"size must be an int, not {type(size).__name__}")
    if size <= 0:
        raise InvalidInputError(f"size must be positive, got {size}.")

    return _batches(items, size)
