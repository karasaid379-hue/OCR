"""Structured exception hierarchy for MIRAS OCR Phase P03 layout and line segmentation."""

from __future__ import annotations


class LayoutSegmentationError(Exception):
    """Base exception for all Phase P03 document layout and line-segmentation errors."""


class InvalidLayoutConfigError(LayoutSegmentationError):
    """Raised when a LayoutConfig parameter fails explicit type or range validation."""


class InvalidLayoutInputError(LayoutSegmentationError):
    """Raised when an input page/image/mask is invalid or incompatible with segmentation."""


class CoordinateTransformError(LayoutSegmentationError):
    """Raised when a bounding box, polygon, or coordinate-frame transform is invalid."""


class LayoutExportOverwriteError(LayoutSegmentationError):
    """Raised when exporting layout artifacts would overwrite source files, raw data, or existing files."""


class SchemaValidationError(LayoutSegmentationError):
    """Raised when a serialized layout record or line manifest fails JSON schema validation."""
