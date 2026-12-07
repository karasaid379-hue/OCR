"""Structured exception hierarchy for MIRAS OCR Phase P02 image preprocessing."""

from __future__ import annotations


class PreprocessingError(Exception):
    """Base exception for all Phase P02 image preprocessing errors."""


class InvalidImageError(PreprocessingError):
    """Raised when an input image array is invalid, empty, or has unsupported dtype/shape."""


class IncompatibleImageModeError(PreprocessingError):
    """Raised when an operation cannot accept the provided ImageMode (COLOR/GRAY/BINARY)."""


class InvalidParameterError(PreprocessingError):
    """Raised when an algorithm or pipeline parameter fails explicit validation."""


class InvalidPipelineOrderError(PreprocessingError):
    """Raised when preprocessing steps violate mathematical ImageMode transitions."""


class OutputOverwriteError(PreprocessingError):
    """Raised when saving derived data would overwrite a source scan, raw dir, or existing file."""
