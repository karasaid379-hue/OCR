"""Public API for MIRAS OCR Phase P04 annotation workflow, policy, and local server."""

from __future__ import annotations

from src.annotation.exceptions import (
    AnnotationError,
    AnnotationSchemaError,
    AnnotationStorageError,
    AnnotationValidationError,
    ReviewWorkflowError,
    SourceAccessBlockedError,
    TranscriptionPolicyError,
)
from src.annotation.models import (
    ActorRole,
    AuditAction,
    AuditEvent,
    LineAnnotationRecord,
    PageAnnotationDocument,
    build_derived_texts_for_line,
)
from src.annotation.policy import (
    SPECIAL_TOKENS_V1,
    AnnotationType,
    DiacriticsStatus,
    ReviewStatus,
    derive_normalized_and_search_text,
    turkish_lower,
    validate_raw_transcription,
)
from src.annotation.schemas import (
    load_annotation_schema,
    validate_page_annotations_payload,
)
from src.annotation.server import create_annotation_http_server
from src.annotation.storage import (
    assert_not_in_raw_data,
    load_page_annotations,
    save_page_annotations,
    slice_line_crop_png_bytes,
)
from src.annotation.workspace import AnnotationWorkspaceService

__all__ = [
    "ActorRole",
    "AnnotationError",
    "AnnotationSchemaError",
    "AnnotationStorageError",
    "AnnotationType",
    "AnnotationValidationError",
    "AnnotationWorkspaceService",
    "AuditAction",
    "AuditEvent",
    "DiacriticsStatus",
    "LineAnnotationRecord",
    "PageAnnotationDocument",
    "ReviewStatus",
    "ReviewWorkflowError",
    "SPECIAL_TOKENS_V1",
    "SourceAccessBlockedError",
    "TranscriptionPolicyError",
    "assert_not_in_raw_data",
    "build_derived_texts_for_line",
    "create_annotation_http_server",
    "derive_normalized_and_search_text",
    "load_annotation_schema",
    "load_page_annotations",
    "save_page_annotations",
    "slice_line_crop_png_bytes",
    "turkish_lower",
    "validate_page_annotations_payload",
    "validate_raw_transcription",
]
