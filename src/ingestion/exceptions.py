"""Structured exception hierarchy for MIRAS OCR Phase P01 ingestion."""

from __future__ import annotations


class IngestionError(Exception):
    """Base exception for all document and image ingestion errors."""


class SourceFileNotFoundError(IngestionError):
    """Raised when the target input path does not exist or is not a regular file."""


class EmptyFileError(IngestionError):
    """Raised when the input file has zero bytes."""


class UnsupportedFormatError(IngestionError):
    """Raised when a file extension or underlying format header is not supported."""


class CorruptDocumentError(IngestionError):
    """Raised when a file cannot be parsed or decoded cleanly."""


class EncryptedDocumentError(IngestionError):
    """Raised when an input PDF requires a password or decryption."""


class InvalidDimensionsError(IngestionError):
    """Raised when a page or image reports zero or negative pixel dimensions."""


class UnsupportedColorModeError(IngestionError):
    """Raised when an image or raster request uses an unsupported color mode."""


class InvalidPageIndexError(IngestionError):
    """Raised when a requested page index is invalid or out of range."""


class InvalidConfigurationError(IngestionError):
    """Raised when ingestion configuration or resource limits are invalid."""


class ResourceLimitExceededError(IngestionError):
    """Raised when a file, page count, dimension, or pixel cap is exceeded."""
