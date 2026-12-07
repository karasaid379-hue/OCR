"""Validated immutable data models and audit-trail records for Phase P04 annotations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from src.annotation.exceptions import AnnotationValidationError, ReviewWorkflowError
from src.annotation.policy import (
    AnnotationType,
    DiacriticsStatus,
    ReviewStatus,
    derive_normalized_and_search_text,
    validate_raw_transcription,
)
from src.layout_analysis.models import BoundingBox, CoordinateFrame, Polygon, StreamKind


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def new_event_id() -> str:
    """Generate a short unique audit event identifier."""
    return f"evt_{uuid4().hex[:12]}"


class AuditAction(str, Enum):
    """Actions recorded in a line's append-only audit trail."""

    CREATED = "created"
    UPDATED = "updated"
    BOX_ADJUSTED = "box_adjusted"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    CORRECTED = "corrected"


class ActorRole(str, Enum):
    """Role of the human acting on a line annotation."""

    ANNOTATOR = "annotator"
    REVIEWER = "reviewer"


def _require_non_empty_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise AnnotationValidationError(f"Field '{name}' must be a non-empty string; got {val!r}.")
    return val.strip()


def _bbox_from_dict(raw: dict[str, Any]) -> BoundingBox:
    if not isinstance(raw, dict):
        raise AnnotationValidationError(f"bbox must be a dict; got {type(raw).__name__}.")
    frame_raw = raw.get("coordinate_frame", CoordinateFrame.ORIGINAL_PAGE.value)
    if frame_raw != CoordinateFrame.ORIGINAL_PAGE.value:
        raise AnnotationValidationError(
            f"Annotations must use coordinate_frame='original_page'; got {frame_raw!r}."
        )
    for k in ("x_min", "y_min", "x_max", "y_max"):
        v = raw.get(k)
        if isinstance(v, bool) or not isinstance(v, int):
            raise AnnotationValidationError(f"bbox.{k} must be an integer; got {v!r}.")
    return BoundingBox(
        x_min=raw["x_min"],
        y_min=raw["y_min"],
        x_max=raw["x_max"],
        y_max=raw["y_max"],
        coordinate_frame=CoordinateFrame.ORIGINAL_PAGE,
    )


def _polygon_from_dict(raw: dict[str, Any] | None) -> Polygon | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise AnnotationValidationError(f"polygon must be a dict or None; got {type(raw).__name__}.")
    frame_raw = raw.get("coordinate_frame", CoordinateFrame.ORIGINAL_PAGE.value)
    if frame_raw != CoordinateFrame.ORIGINAL_PAGE.value:
        raise AnnotationValidationError(
            f"Annotation polygon must use coordinate_frame='original_page'; got {frame_raw!r}."
        )
    pts_raw = raw.get("points")
    if not isinstance(pts_raw, list) or len(pts_raw) < 3:
        raise AnnotationValidationError("polygon.points must be a list of >= 3 [x, y] pairs.")
    pts = tuple((float(p[0]), float(p[1])) for p in pts_raw)
    return Polygon(points=pts, coordinate_frame=CoordinateFrame.ORIGINAL_PAGE)


@dataclass(frozen=True)
class AuditEvent:
    """Single immutable audit-trail record for an annotation create/edit/review event."""

    event_id: str
    timestamp_utc: str
    actor_id: str
    actor_role: ActorRole
    action: AuditAction
    previous_text_raw: str | None
    new_text_raw: str | None
    previous_bbox: BoundingBox | None
    new_bbox: BoundingBox | None
    previous_review_status: ReviewStatus | None
    new_review_status: ReviewStatus
    comment: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_str(self.event_id, "event_id")
        _require_non_empty_str(self.timestamp_utc, "timestamp_utc")
        _require_non_empty_str(self.actor_id, "actor_id")
        if not isinstance(self.actor_role, ActorRole):
            raise AnnotationValidationError(f"Invalid actor_role: {self.actor_role!r}.")
        if not isinstance(self.action, AuditAction):
            raise AnnotationValidationError(f"Invalid action: {self.action!r}.")
        if not isinstance(self.new_review_status, ReviewStatus):
            raise AnnotationValidationError(f"Invalid new_review_status: {self.new_review_status!r}.")
        if not isinstance(self.comment, str):
            raise AnnotationValidationError("AuditEvent.comment must be a string.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON dictionary."""
        return {
            "event_id": self.event_id,
            "timestamp_utc": self.timestamp_utc,
            "actor_id": self.actor_id,
            "actor_role": self.actor_role.value,
            "action": self.action.value,
            "previous_text_raw": self.previous_text_raw,
            "new_text_raw": self.new_text_raw,
            "previous_bbox": self.previous_bbox.to_dict() if self.previous_bbox is not None else None,
            "new_bbox": self.new_bbox.to_dict() if self.new_bbox is not None else None,
            "previous_review_status": (
                self.previous_review_status.value if self.previous_review_status is not None else None
            ),
            "new_review_status": self.new_review_status.value,
            "comment": self.comment,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AuditEvent:
        """Deserialize and validate an ``AuditEvent`` from a JSON dictionary."""
        prev_status_raw = payload.get("previous_review_status")
        return cls(
            event_id=str(payload["event_id"]),
            timestamp_utc=str(payload["timestamp_utc"]),
            actor_id=str(payload["actor_id"]),
            actor_role=ActorRole(str(payload["actor_role"])),
            action=AuditAction(str(payload["action"])),
            previous_text_raw=payload.get("previous_text_raw"),
            new_text_raw=payload.get("new_text_raw"),
            previous_bbox=(
                _bbox_from_dict(payload["previous_bbox"]) if payload.get("previous_bbox") is not None else None
            ),
            new_bbox=_bbox_from_dict(payload["new_bbox"]) if payload.get("new_bbox") is not None else None,
            previous_review_status=(
                ReviewStatus(str(prev_status_raw)) if prev_status_raw is not None else None
            ),
            new_review_status=ReviewStatus(str(payload["new_review_status"])),
            comment=str(payload.get("comment", "")),
        )


@dataclass(frozen=True)
class LineAnnotationRecord:
    """Validated line-level ground-truth record preserving verbatim ``text_raw`` and audit trail."""

    line_id: str
    order_index: int
    stream: StreamKind
    region_id: str | None
    annotation_type: AnnotationType
    bbox: BoundingBox
    polygon: Polygon | None
    crop_rel_path: str | None
    crop_sha256: str | None
    text_raw: str
    text_normalized: str
    text_search: str
    diacritics_status: DiacriticsStatus
    special_tokens_used: tuple[str, ...]
    has_uncertainty: bool
    uncertainty_notes: str
    annotator_id: str
    annotated_at_utc: str
    review_status: ReviewStatus
    reviewer_id: str | None
    reviewed_at_utc: str | None
    audit_trail: tuple[AuditEvent, ...]

    def __post_init__(self) -> None:
        _require_non_empty_str(self.line_id, "line_id")
        if isinstance(self.order_index, bool) or not isinstance(self.order_index, int) or self.order_index < 0:
            raise AnnotationValidationError(f"order_index must be >= 0; got {self.order_index!r}.")
        if not isinstance(self.stream, StreamKind):
            raise AnnotationValidationError(f"Invalid stream: {self.stream!r}.")
        if self.bbox.coordinate_frame != CoordinateFrame.ORIGINAL_PAGE:
            raise AnnotationValidationError("Line bbox must use coordinate_frame='original_page'.")
        if self.polygon is not None and self.polygon.coordinate_frame != CoordinateFrame.ORIGINAL_PAGE:
            raise AnnotationValidationError("Line polygon must use coordinate_frame='original_page'.")

        tokens, has_unc_tok = validate_raw_transcription(self.text_raw, self.annotation_type)
        if not isinstance(self.diacritics_status, DiacriticsStatus):
            raise AnnotationValidationError(f"Invalid diacritics_status: {self.diacritics_status!r}.")
        _require_non_empty_str(self.annotator_id, "annotator_id")
        _require_non_empty_str(self.annotated_at_utc, "annotated_at_utc")

        if not self.audit_trail:
            raise AnnotationValidationError(f"Line '{self.line_id}' must contain at least one audit_trail event.")

        if self.review_status in (ReviewStatus.ACCEPTED, ReviewStatus.REJECTED, ReviewStatus.CORRECTED):
            if not self.reviewer_id or not self.reviewer_id.strip():
                raise ReviewWorkflowError(
                    f"Line '{self.line_id}' has review_status={self.review_status.value!r} without reviewer_id."
                )
            if not self.reviewed_at_utc or not self.reviewed_at_utc.strip():
                raise ReviewWorkflowError(
                    f"Line '{self.line_id}' has review_status={self.review_status.value!r} without reviewed_at_utc."
                )
            if self.reviewer_id.strip() == self.annotator_id.strip():
                raise ReviewWorkflowError(
                    f"Second review requires reviewer_id != annotator_id (both were {self.annotator_id!r})."
                )

        # Keep metadata consistent with tokens actually found inside text_raw.
        if tuple(self.special_tokens_used) != tokens:
            object.__setattr__(self, "special_tokens_used", tokens)
        if has_unc_tok and not self.has_uncertainty:
            object.__setattr__(self, "has_uncertainty", True)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON dictionary."""
        return {
            "line_id": self.line_id,
            "order_index": self.order_index,
            "stream": self.stream.value,
            "region_id": self.region_id,
            "annotation_type": self.annotation_type.value,
            "bbox": self.bbox.to_dict(),
            "polygon": self.polygon.to_dict() if self.polygon is not None else None,
            "crop_rel_path": self.crop_rel_path,
            "crop_sha256": self.crop_sha256,
            "text_raw": self.text_raw,
            "text_normalized": self.text_normalized,
            "text_search": self.text_search,
            "diacritics_status": self.diacritics_status.value,
            "special_tokens_used": list(self.special_tokens_used),
            "has_uncertainty": self.has_uncertainty,
            "uncertainty_notes": self.uncertainty_notes,
            "annotator_id": self.annotator_id,
            "annotated_at_utc": self.annotated_at_utc,
            "review_status": self.review_status.value,
            "reviewer_id": self.reviewer_id,
            "reviewed_at_utc": self.reviewed_at_utc,
            "audit_trail": [ev.to_dict() for ev in self.audit_trail],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LineAnnotationRecord:
        """Deserialize and validate a ``LineAnnotationRecord`` from JSON."""
        return cls(
            line_id=str(payload["line_id"]),
            order_index=int(payload["order_index"]),
            stream=StreamKind(str(payload["stream"])),
            region_id=payload.get("region_id"),
            annotation_type=AnnotationType(str(payload["annotation_type"])),
            bbox=_bbox_from_dict(payload["bbox"]),
            polygon=_polygon_from_dict(payload.get("polygon")),
            crop_rel_path=payload.get("crop_rel_path"),
            crop_sha256=payload.get("crop_sha256"),
            text_raw=str(payload["text_raw"]),
            text_normalized=str(payload["text_normalized"]),
            text_search=str(payload["text_search"]),
            diacritics_status=DiacriticsStatus(str(payload["diacritics_status"])),
            special_tokens_used=tuple(str(t) for t in payload.get("special_tokens_used", [])),
            has_uncertainty=bool(payload["has_uncertainty"]),
            uncertainty_notes=str(payload.get("uncertainty_notes", "")),
            annotator_id=str(payload["annotator_id"]),
            annotated_at_utc=str(payload["annotated_at_utc"]),
            review_status=ReviewStatus(str(payload["review_status"])),
            reviewer_id=payload.get("reviewer_id"),
            reviewed_at_utc=payload.get("reviewed_at_utc"),
            audit_trail=tuple(AuditEvent.from_dict(ev) for ev in payload["audit_trail"]),
        )


@dataclass(frozen=True)
class PageAnnotationDocument:
    """Versioned ``p04_page_annotations_v1`` container for one annotated page."""

    schema_version: str
    saved_at_utc: str
    source_id: str
    document_id: str
    page_id: str
    page_index: int
    page_image_rel_path: str
    page_image_sha256: str
    page_width: int
    page_height: int
    profile_id: str
    language_code: str
    script_code: str
    reading_direction: str
    text_modality: str
    handwriting_style: str | None
    writer_id: str | None
    normalization_policy_id: str
    lines: tuple[LineAnnotationRecord, ...]

    def __post_init__(self) -> None:
        if self.schema_version != "p04_page_annotations_v1":
            raise AnnotationValidationError(
                f"schema_version must be 'p04_page_annotations_v1'; got {self.schema_version!r}."
            )
        for name, val in (
            ("saved_at_utc", self.saved_at_utc),
            ("source_id", self.source_id),
            ("document_id", self.document_id),
            ("page_id", self.page_id),
            ("page_image_rel_path", self.page_image_rel_path),
            ("page_image_sha256", self.page_image_sha256),
            ("normalization_policy_id", self.normalization_policy_id),
        ):
            _require_non_empty_str(val, name)

        if self.page_width <= 0 or self.page_height <= 0:
            raise AnnotationValidationError(
                f"Invalid page dimensions: {self.page_width}x{self.page_height}."
            )
        if self.page_index < 0:
            raise AnnotationValidationError(f"page_index must be >= 0; got {self.page_index}.")

        from src.datasets.profiles import ProfileRegistry

        reg = ProfileRegistry.from_yaml_file()
        try:
            reg.validate_profile_metadata(
                self.profile_id,
                language_code=self.language_code,
                script_code=self.script_code,
                reading_direction=self.reading_direction,
                text_modality=self.text_modality,
                handwriting_style=self.handwriting_style,
                allow_aliases=False,
            )
        except Exception as exc:
            raise AnnotationValidationError(f"Profile metadata mismatch on page '{self.page_id}': {exc}") from exc

        seen_ids: set[str] = set()
        for ln in self.lines:
            if ln.line_id in seen_ids:
                raise AnnotationValidationError(f"Duplicate line_id {ln.line_id!r} on page '{self.page_id}'.")
            seen_ids.add(ln.line_id)
            if ln.bbox.x_max > self.page_width or ln.bbox.y_max > self.page_height:
                raise AnnotationValidationError(
                    f"Line '{ln.line_id}' bbox [{ln.bbox.x_min}, {ln.bbox.y_min}, {ln.bbox.x_max}, {ln.bbox.y_max}] "
                    f"exceeds page bounds {self.page_width}x{self.page_height}."
                )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a ``p04_page_annotations_v1`` dictionary."""
        return {
            "schema_version": self.schema_version,
            "saved_at_utc": self.saved_at_utc,
            "source_id": self.source_id,
            "document_id": self.document_id,
            "page_id": self.page_id,
            "page_index": self.page_index,
            "page_image_rel_path": self.page_image_rel_path,
            "page_image_sha256": self.page_image_sha256,
            "page_width": self.page_width,
            "page_height": self.page_height,
            "profile_id": self.profile_id,
            "language_code": self.language_code,
            "script_code": self.script_code,
            "reading_direction": self.reading_direction,
            "text_modality": self.text_modality,
            "handwriting_style": self.handwriting_style,
            "writer_id": self.writer_id,
            "normalization_policy_id": self.normalization_policy_id,
            "lines": [ln.to_dict() for ln in self.lines],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PageAnnotationDocument:
        """Deserialize and validate a ``PageAnnotationDocument`` from a dictionary."""
        return cls(
            schema_version=str(payload["schema_version"]),
            saved_at_utc=str(payload["saved_at_utc"]),
            source_id=str(payload["source_id"]),
            document_id=str(payload["document_id"]),
            page_id=str(payload["page_id"]),
            page_index=int(payload["page_index"]),
            page_image_rel_path=str(payload["page_image_rel_path"]),
            page_image_sha256=str(payload["page_image_sha256"]),
            page_width=int(payload["page_width"]),
            page_height=int(payload["page_height"]),
            profile_id=str(payload["profile_id"]),
            language_code=str(payload["language_code"]),
            script_code=str(payload["script_code"]),
            reading_direction=str(payload["reading_direction"]),
            text_modality=str(payload["text_modality"]),
            handwriting_style=payload.get("handwriting_style"),
            writer_id=payload.get("writer_id"),
            normalization_policy_id=str(payload["normalization_policy_id"]),
            lines=tuple(LineAnnotationRecord.from_dict(ln) for ln in payload["lines"]),
        )


def build_derived_texts_for_line(
    text_raw: str,
    profile_id: str,
    normalization_policy_id: str,
    annotation_type: AnnotationType,
) -> tuple[str, str, tuple[str, ...], bool]:
    """Validate ``text_raw`` and compute ``(text_normalized, text_search, tokens, has_uncertainty)``."""
    tokens, has_uncertainty = validate_raw_transcription(text_raw, annotation_type)
    norm_text, search_text = derive_normalized_and_search_text(
        text_raw,
        profile_id=profile_id,
        normalization_policy_id=normalization_policy_id,
    )
    return norm_text, search_text, tokens, has_uncertainty
