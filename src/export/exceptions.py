"""Typed exceptions for MIRAS OCR Phase P12 structured export layer."""

from __future__ import annotations


class ExportError(Exception):
    """Base exception for MIRAS OCR Phase P12 export failures."""


class ExportSchemaValidationError(ExportError):
    """Raised when an exported or loaded P12 JSON payload violates its JSON schema."""
