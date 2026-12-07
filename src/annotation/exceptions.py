"""Structured exception hierarchy for MIRAS OCR Phase P04 annotation workflow."""

from __future__ import annotations


class AnnotationError(Exception):
    """Base exception for annotation policy, schema, review workflow, and storage errors."""


class AnnotationValidationError(AnnotationError):
    """Raised when page/line annotation fields, coordinates, or metadata are invalid."""


class TranscriptionPolicyError(AnnotationError):
    """Raised when a transcription violates empty-line, special-token, or Unicode policy rules."""


class AnnotationSchemaError(AnnotationError):
    """Raised when an annotation JSON document fails ``p04_page_annotations_v1`` validation."""


class ReviewWorkflowError(AnnotationError):
    """Raised when a second-reviewer transition violates separation-of-duties or state rules."""


class AnnotationStorageError(AnnotationError):
    """Raised when saving or loading annotations violates raw-data immutability or checksum checks."""


class SourceAccessBlockedError(AnnotationError):
    """Raised when a restricted or unregistered source is blocked from the annotation workspace."""
