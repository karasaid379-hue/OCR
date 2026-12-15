"""Typed exceptions for MIRAS OCR Phase P12 search, indexing, and normalization."""

from __future__ import annotations


class SearchError(Exception):
    """Base exception for MIRAS OCR Phase P12 search and indexing errors."""


class SearchGovernanceError(SearchError):
    """Raised when license, profile lock, or privacy governance blocks indexing or export."""


class SearchSchemaError(SearchError):
    """Raised when an input bundle, record, or SQLite index schema is malformed."""


class SearchQueryError(SearchError):
    """Raised when a search query, tier, match mode, or filter specification is invalid."""
