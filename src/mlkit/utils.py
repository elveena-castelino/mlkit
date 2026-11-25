"""Small, dependency-free utilities"""


from __future__ import annotations

from collections.abc import Sequence

from mlkit.exceptions import EmptyInputError, InvalidInputError


def normalise(values: Sequence[float]) -> list[float]:
    """Scale values to the range [0, 1].
    Raises:
        EmptyInputError and InvalidInputError (all values are equal, cannot scale)"""
    
    if len(values) == 0:
        raise EmptyInputError("normalise() received an empty sequence.")
    
    lo = min(values)
    hi = max(values)
    
    if lo == hi:
        raise InvalidInputError(f"normalise() needs at least two distinct values, got all {lo}.")
    
    span = hi - lo
    return [(v-lo)/span for v in values]


def chunked(items: Sequence[float], size: int) -> list[list[float]]:
    """Split {items} into consecutive chunks of length {size}. The final chunk may be shorter.
    Raises:
        InvalidInputError: if size is not a positive integer.
        EmptyInputError: if items are empty."""
    
    if not isinstance(size, int) or isinstance(size, bool):
        raise InvalidInputError(f"size must be an int or bool, got {type(size).__name__}")
    if size <=0:
        raise InvalidInputError(f"size must be positive, got {size}.")
    if len(items) == 0:
        raise EmptyInputError("chunked() received an empty sequence.")
    
    return [list(items[i: i+size]) for i in range(0, len(items), size)]