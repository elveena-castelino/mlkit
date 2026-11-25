"""Tests for mlkit.exceptions"""

import pytest

from mlkit.exceptions import ConfigError, EmptyInputError, InvalidInputError, MLKitError


def test_all_errors_share_base():
    assert issubclass(InvalidInputError, MLKitError)
    assert issubclass(EmptyInputError, MLKitError)
    assert issubclass(ConfigError, MLKitError)
    
    
def test_empty():
    assert issubclass(EmptyInputError, InvalidInputError)
    
    
def test_can_catch_specific():
    with pytest.raises(EmptyInputError):
        raise EmptyInputError("boom")
    
    
def test_can_catch_base_error():
    with pytest.raises(MLKitError):
        raise EmptyInputError("boom")