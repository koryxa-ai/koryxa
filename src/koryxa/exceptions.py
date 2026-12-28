"""KORYXA domain-specific exception hierarchy.

Every KORYXA exception inherits from both ``KoryxaError`` and the appropriate
built-in exception (``ValueError``, ``TypeError``, or ``RuntimeError``) so
callers can catch either KORYXA-specific errors or standard Python exceptions.
"""

from __future__ import annotations


class KoryxaError(Exception):
    """Base exception for all KORYXA errors."""


class ValidationError(KoryxaError, ValueError):
    """Raised when an input parameter violates its mathematical or business domain."""


class DataTypeError(KoryxaError, TypeError):
    """Raised when an unsupported container or object type is passed to an engine."""


class InsufficientDataError(KoryxaError, ValueError):
    """Raised when sample size or group count is too small for a statistical estimator."""


class DegenerateStatisticError(KoryxaError, ValueError):
    """Raised when a statistical test or fit is mathematically undefined (e.g. zero variance)."""


class ExportError(KoryxaError, RuntimeError):
    """Raised when report export (such as headless PDF generation) fails."""


__all__ = [
    "DataTypeError",
    "DegenerateStatisticError",
    "ExportError",
    "InsufficientDataError",
    "KoryxaError",
    "ValidationError",
]
