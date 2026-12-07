"""Public API for MIRAS OCR Phase P01 (image and PDF ingestion)."""

from __future__ import annotations

from src.ingestion.exceptions import (
    CorruptDocumentError,
    EmptyFileError,
    EncryptedDocumentError,
    IngestionError,
    InvalidConfigurationError,
    InvalidDimensionsError,
    InvalidPageIndexError,
    ResourceLimitExceededError,
    SourceFileNotFoundError,
    UnsupportedColorModeError,
    UnsupportedFormatError,
)
from src.ingestion.models import (
    AlphaPolicy,
    ColorMode,
    DocumentMetadata,
    DpiInfo,
    IngestedDocument,
    IngestedPage,
    IngestionConfig,
    IngestionLimits,
    OrientationInfo,
    OrientationPolicy,
    PdfColorSpace,
    SourceFormat,
)
from src.ingestion.service import (
    inspect_document,
    iter_document_pages,
    load_document,
    load_page,
)

__all__ = [
    "AlphaPolicy",
    "ColorMode",
    "CorruptDocumentError",
    "DocumentMetadata",
    "DpiInfo",
    "EmptyFileError",
    "EncryptedDocumentError",
    "IngestedDocument",
    "IngestedPage",
    "IngestionConfig",
    "IngestionError",
    "IngestionLimits",
    "InvalidConfigurationError",
    "InvalidDimensionsError",
    "InvalidPageIndexError",
    "OrientationInfo",
    "OrientationPolicy",
    "PdfColorSpace",
    "ResourceLimitExceededError",
    "SourceFileNotFoundError",
    "SourceFormat",
    "UnsupportedColorModeError",
    "UnsupportedFormatError",
    "inspect_document",
    "iter_document_pages",
    "load_document",
    "load_page",
]
