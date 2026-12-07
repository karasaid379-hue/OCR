"""Structured exception hierarchy for MIRAS OCR Phase P04 data governance and datasets."""

from __future__ import annotations


class DatasetGovernanceError(Exception):
    """Base exception for dataset profile, licensing, splitting, and augmentation errors."""


class ProfileValidationError(DatasetGovernanceError):
    """Raised when a recognition profile ID or profile metadata axis is invalid."""


class SourceRegistryValidationError(DatasetGovernanceError):
    """Raised when a source registry CSV/JSON row fails schema or governance validation."""


class LicenseGovernanceError(DatasetGovernanceError):
    """Raised when an unapproved, restricted, or specialist-locked source is used for training."""


class DatasetSchemaValidationError(DatasetGovernanceError):
    """Raised when a dataset governance or split manifest JSON fails schema validation."""


class DatasetLeakageError(DatasetGovernanceError):
    """Raised when post-split leakage verification detects overlapping docs, writers, or near-duplicates."""


class InsufficientSplitClustersError(DatasetGovernanceError):
    """Raised when too few independent document/writer clusters exist for the requested splits."""


class AugmentationPolicyError(DatasetGovernanceError):
    """Raised when an unsafe augmentation (e.g., horizontal flip or val/test augmentation) is requested."""
