"""Custom exception types for mlkit."""


class MLKitError(Exception):
    """Base class for all mlkit errors."""


class InvalidInputError(MLKitError):
    """Raised when an input fails validation."""


class EmptyInputError(InvalidInputError):
    """Raised when an input is empty."""


class ConfigError(MLKitError):
    """Raised when a config file is missing or malformed."""
