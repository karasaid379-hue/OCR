"""Immutable Phase P12 data contracts for document bundles, provenance, and search results."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

from src.search.exceptions import SearchSchemaError
from src.search.normalization import MappedSpan, MatchMode, SearchTier

BUNDLED_STREAM_ORDER: tuple[str, ...] = ("primary", "footnote", "marginalia", "non_text")
STREAM_SORT_RANK: dict[str, int] = {
    "primary": 0,
    "footnote": 1,
    "marginalia": 2,
    "non_text": 3,
}


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


@dataclass(frozen=True)
class DocumentBibliographicMetadata:
    """Optional bibliographic metadata for Phase P12/P13 document organization (never guessed)."""

    title: str | None = None
    author: str | None = None
    date_or_period: str | None = None
    archive_or_publisher: str | None = None
    catalog_id: str | None = None
    work_type: str | None = None
    volume_or_issue: str | None = None
    edition: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> DocumentBibliographicMetadata:
        """Construct bibliographic metadata from an optional dictionary."""
        if not raw:
            return cls()
        return cls(
            title=_opt_str(raw.get("title") or raw.get("title_or_work")),
            author=_opt_str(raw.get("author")),
            date_or_period=_opt_str(raw.get("date_or_period") or raw.get("printing_period") or raw.get("period")),
            archive_or_publisher=_opt_str(raw.get("archive_or_publisher") or raw.get("publisher_or_archive")),
            catalog_id=_opt_str(raw.get("catalog_id") or raw.get("scan_or_page_identifiers")),
            work_type=_opt_str(raw.get("work_type") or raw.get("document_type") or raw.get("manuscript_type")),
            volume_or_issue=_opt_str(raw.get("volume_or_issue") or raw.get("volume")),
            edition=_opt_str(raw.get("edition")),
        )


@dataclass(frozen=True)
class SourceProvenanceSnapshot:
    """Validated source-registry provenance attached to an indexed or exported document."""

    source_id: str
    title_or_work: str
    author: str
    publisher_or_archive: str
    date_or_period: str
    license_status: str
    license_name_or_terms: str
    access_control_policy: str
    contains_personal_or_private_data: bool
    attribution_requirements: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize source provenance snapshot."""
        return {
            "source_id": self.source_id,
            "title_or_work": self.title_or_work,
            "author": self.author,
            "publisher_or_archive": self.publisher_or_archive,
            "date_or_period": self.date_or_period,
            "license_status": self.license_status,
            "license_name_or_terms": self.license_name_or_terms,
            "access_control_policy": self.access_control_policy,
            "contains_personal_or_private_data": self.contains_personal_or_private_data,
            "attribution_requirements": self.attribution_requirements,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SourceProvenanceSnapshot:
        """Construct from a validated JSON dictionary."""
        return cls(
            source_id=str(raw["source_id"]),
            title_or_work=str(raw["title_or_work"]),
            author=str(raw["author"]),
            publisher_or_archive=str(raw["publisher_or_archive"]),
            date_or_period=str(raw["date_or_period"]),
            license_status=str(raw["license_status"]),
            license_name_or_terms=str(raw["license_name_or_terms"]),
            access_control_policy=str(raw["access_control_policy"]),
            contains_personal_or_private_data=bool(raw["contains_personal_or_private_data"]),
            attribution_requirements=str(raw["attribution_requirements"]),
        )


@dataclass(frozen=True)
class RecognitionProvenanceMetadata:
    """Model, charset, normalization, and layout provenance for recognized text."""

    model_version: str | None
    charset_version: str | None
    transcription_policy_id: str
    normalization_policy_id: str
    search_policy_id: str
    preprocessing_recipe: str | None = None
    layout_config_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize recognition provenance."""
        return {
            "model_version": self.model_version,
            "charset_version": self.charset_version,
            "transcription_policy_id": self.transcription_policy_id,
            "normalization_policy_id": self.normalization_policy_id,
            "search_policy_id": self.search_policy_id,
            "preprocessing_recipe": self.preprocessing_recipe,
            "layout_config_name": self.layout_config_name,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RecognitionProvenanceMetadata:
        """Construct from a JSON dictionary."""
        return cls(
            model_version=_opt_str(raw.get("model_version")),
            charset_version=_opt_str(raw.get("charset_version")),
            transcription_policy_id=str(raw["transcription_policy_id"]),
            normalization_policy_id=str(raw["normalization_policy_id"]),
            search_policy_id=str(raw["search_policy_id"]),
            preprocessing_recipe=_opt_str(raw.get("preprocessing_recipe")),
            layout_config_name=_opt_str(raw.get("layout_config_name")),
        )


@dataclass(frozen=True)
class BundleDocumentInfo:
    """Document-level profile, style, writer, and bibliographic metadata."""

    document_id: str
    profile_id: str
    language_code: str
    script_code: str
    reading_direction: str
    recognition_task: str
    text_modality: str
    writing_style: str | None = None
    style_verified: bool = False
    writer_id: str | None = None
    title: str | None = None
    author: str | None = None
    date_or_period: str | None = None
    archive_or_publisher: str | None = None
    catalog_id: str | None = None
    work_type: str | None = None
    volume_or_issue: str | None = None
    edition: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize document info."""
        return {
            "document_id": self.document_id,
            "profile_id": self.profile_id,
            "language_code": self.language_code,
            "script_code": self.script_code,
            "reading_direction": self.reading_direction,
            "recognition_task": self.recognition_task,
            "text_modality": self.text_modality,
            "writing_style": self.writing_style,
            "style_verified": self.style_verified,
            "writer_id": self.writer_id,
            "title": self.title,
            "author": self.author,
            "date_or_period": self.date_or_period,
            "archive_or_publisher": self.archive_or_publisher,
            "catalog_id": self.catalog_id,
            "work_type": self.work_type,
            "volume_or_issue": self.volume_or_issue,
            "edition": self.edition,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BundleDocumentInfo:
        """Construct from a JSON dictionary."""
        return cls(
            document_id=str(raw["document_id"]),
            profile_id=str(raw["profile_id"]),
            language_code=str(raw["language_code"]),
            script_code=str(raw["script_code"]),
            reading_direction=str(raw["reading_direction"]),
            recognition_task=str(raw["recognition_task"]),
            text_modality=str(raw["text_modality"]),
            writing_style=_opt_str(raw.get("writing_style")),
            style_verified=bool(raw.get("style_verified", False)),
            writer_id=_opt_str(raw.get("writer_id")),
            title=_opt_str(raw.get("title")),
            author=_opt_str(raw.get("author")),
            date_or_period=_opt_str(raw.get("date_or_period")),
            archive_or_publisher=_opt_str(raw.get("archive_or_publisher")),
            catalog_id=_opt_str(raw.get("catalog_id")),
            work_type=_opt_str(raw.get("work_type")),
            volume_or_issue=_opt_str(raw.get("volume_or_issue")),
            edition=_opt_str(raw.get("edition")),
        )


def _normalize_bbox_dict(raw_bbox: Any) -> dict[str, Any] | None:
    if raw_bbox is None:
        return None
    if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
        return {
            "x_min": int(raw_bbox[0]),
            "y_min": int(raw_bbox[1]),
            "x_max": int(raw_bbox[2]),
            "y_max": int(raw_bbox[3]),
            "coordinate_frame": "original_page",
        }
    if isinstance(raw_bbox, dict):
        return {
            "x_min": int(raw_bbox["x_min"]),
            "y_min": int(raw_bbox["y_min"]),
            "x_max": int(raw_bbox["x_max"]),
            "y_max": int(raw_bbox["y_max"]),
            "coordinate_frame": str(raw_bbox.get("coordinate_frame", "original_page")),
        }
    raise SearchSchemaError(f"Unsupported bbox payload: {raw_bbox!r}.")


def _normalize_polygon_dict(raw_poly: Any) -> dict[str, Any] | None:
    if raw_poly is None:
        return None
    if isinstance(raw_poly, dict):
        return {
            "points": [[float(pt[0]), float(pt[1])] for pt in raw_poly["points"]],
            "coordinate_frame": str(raw_poly.get("coordinate_frame", "original_page")),
        }
    raise SearchSchemaError(f"Unsupported polygon payload: {raw_poly!r}.")


@dataclass(frozen=True)
class BundleLineRecord:
    """Line-level recognition & provenance record with 4 separated text representations."""

    line_id: str
    reading_order: int
    stream: str
    region_id: str | None
    region_class: str | None
    anchor_line_id: str | None
    bbox: dict[str, Any] | None
    polygon: dict[str, Any] | None
    crop_rel_path: str | None
    confidence: float | None
    review_status: str
    has_uncertainty: bool
    special_tokens_used: tuple[str, ...]
    initial_ocr_text_raw: str | None
    text_raw: str
    text_normalized: str
    text_search_strict: str
    text_search_broad: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize line record to JSON-compatible dictionary."""
        return {
            "line_id": self.line_id,
            "reading_order": self.reading_order,
            "stream": self.stream,
            "region_id": self.region_id,
            "region_class": self.region_class,
            "anchor_line_id": self.anchor_line_id,
            "bbox": dict(self.bbox) if self.bbox is not None else None,
            "polygon": (
                {
                    "points": [list(pt) for pt in self.polygon["points"]],
                    "coordinate_frame": self.polygon["coordinate_frame"],
                }
                if self.polygon is not None
                else None
            ),
            "crop_rel_path": self.crop_rel_path,
            "confidence": round(float(self.confidence), 6) if self.confidence is not None else None,
            "review_status": self.review_status,
            "has_uncertainty": self.has_uncertainty,
            "special_tokens_used": list(self.special_tokens_used),
            "initial_ocr_text_raw": self.initial_ocr_text_raw,
            "text_raw": self.text_raw,
            "text_normalized": self.text_normalized,
            "text_search_strict": self.text_search_strict,
            "text_search_broad": self.text_search_broad,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BundleLineRecord:
        """Construct from a JSON dictionary."""
        conf_raw = raw.get("confidence")
        conf = float(conf_raw) if conf_raw is not None else None
        init_raw = raw.get("initial_ocr_text_raw")
        return cls(
            line_id=str(raw["line_id"]),
            reading_order=int(raw["reading_order"]),
            stream=str(raw.get("stream", "primary")),
            region_id=_opt_str(raw.get("region_id")),
            region_class=_opt_str(raw.get("region_class")),
            anchor_line_id=_opt_str(raw.get("anchor_line_id")),
            bbox=_normalize_bbox_dict(raw.get("bbox")),
            polygon=_normalize_polygon_dict(raw.get("polygon")),
            crop_rel_path=_opt_str(raw.get("crop_rel_path")),
            confidence=conf,
            review_status=str(raw.get("review_status", "unreviewed")),
            has_uncertainty=bool(raw.get("has_uncertainty", False)),
            special_tokens_used=tuple(str(t) for t in raw.get("special_tokens_used", ())),
            initial_ocr_text_raw=str(init_raw) if init_raw is not None else None,
            text_raw=str(raw["text_raw"]),
            text_normalized=str(raw["text_normalized"]),
            text_search_strict=str(raw["text_search_strict"]),
            text_search_broad=str(raw["text_search_broad"]),
        )


def compute_page_streams_map(lines: tuple[BundleLineRecord, ...]) -> dict[str, list[str]]:
    """Group line IDs by reading stream while preserving each stream's reading order."""
    streams: dict[str, list[str]] = {k: [] for k in BUNDLED_STREAM_ORDER}
    ordered = sorted(lines, key=lambda ln: (STREAM_SORT_RANK.get(ln.stream, 99), ln.reading_order, ln.line_id))
    for ln in ordered:
        bucket = ln.stream if ln.stream in streams else "primary"
        streams[bucket].append(ln.line_id)
    return streams


@dataclass(frozen=True)
class BundlePageRecord:
    """Page-level OCR/HTR record containing separated streams and ordered lines."""

    page_id: str
    page_index: int
    source_mode: str
    page_image_path: str | None
    page_image_sha256: str | None
    width: int | None
    height: int | None
    warnings: tuple[str, ...]
    lines: tuple[BundleLineRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize page record."""
        return {
            "page_id": self.page_id,
            "page_index": self.page_index,
            "source_mode": self.source_mode,
            "page_image_path": self.page_image_path,
            "page_image_sha256": self.page_image_sha256,
            "width": self.width,
            "height": self.height,
            "warnings": list(self.warnings),
            "streams": compute_page_streams_map(self.lines),
            "lines": [ln.to_dict() for ln in self.lines],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BundlePageRecord:
        """Construct from a JSON dictionary."""
        return cls(
            page_id=str(raw["page_id"]),
            page_index=int(raw["page_index"]),
            source_mode=str(raw.get("source_mode", "scanned_image")),
            page_image_path=_opt_str(raw.get("page_image_path")),
            page_image_sha256=_opt_str(raw.get("page_image_sha256")),
            width=int(raw["width"]) if raw.get("width") is not None else None,
            height=int(raw["height"]) if raw.get("height") is not None else None,
            warnings=tuple(str(w) for w in raw.get("warnings", ())),
            lines=tuple(BundleLineRecord.from_dict(item) for item in raw.get("lines", ())),
        )


@dataclass(frozen=True)
class DocumentOCRBundle:
    """Versioned ``p12_document_ocr_bundle_v1`` container for indexing and export."""

    document: BundleDocumentInfo
    provenance: SourceProvenanceSnapshot
    recognition_metadata: RecognitionProvenanceMetadata
    pages: tuple[BundlePageRecord, ...]
    exported_at_utc: str = field(default_factory=utc_now_iso)
    redacted_for_privacy: bool = False
    banners: tuple[str, ...] = ()
    schema_version: str = "p12_document_ocr_bundle_v1"

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete bundle to a schema-compliant dictionary."""
        return {
            "schema_version": self.schema_version,
            "exported_at_utc": self.exported_at_utc,
            "redacted_for_privacy": self.redacted_for_privacy,
            "banners": list(self.banners),
            "document": self.document.to_dict(),
            "provenance": self.provenance.to_dict(),
            "recognition_metadata": self.recognition_metadata.to_dict(),
            "pages": [pg.to_dict() for pg in self.pages],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DocumentOCRBundle:
        """Construct a ``DocumentOCRBundle`` from a ``p12_document_ocr_bundle_v1`` dict."""
        if raw.get("schema_version") != "p12_document_ocr_bundle_v1":
            raise SearchSchemaError(
                f"Expected schema_version='p12_document_ocr_bundle_v1'; got {raw.get('schema_version')!r}."
            )
        return cls(
            schema_version="p12_document_ocr_bundle_v1",
            exported_at_utc=str(raw["exported_at_utc"]),
            redacted_for_privacy=bool(raw.get("redacted_for_privacy", False)),
            banners=tuple(str(b) for b in raw.get("banners", ())),
            document=BundleDocumentInfo.from_dict(raw["document"]),
            provenance=SourceProvenanceSnapshot.from_dict(raw["provenance"]),
            recognition_metadata=RecognitionProvenanceMetadata.from_dict(raw["recognition_metadata"]),
            pages=tuple(BundlePageRecord.from_dict(p) for p in raw["pages"]),
        )


@dataclass(frozen=True)
class SearchFilters:
    """Deterministic metadata, stream, and confidence filters for search queries."""

    profile_ids: tuple[str, ...] = ()
    language_codes: tuple[str, ...] = ()
    script_codes: tuple[str, ...] = ()
    text_modalities: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    document_ids: tuple[str, ...] = ()
    page_ids: tuple[str, ...] = ()
    include_streams: tuple[str, ...] = ()
    exclude_streams: tuple[str, ...] = ()
    min_confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize filters to JSON-compatible dictionary."""
        return {
            "profile_ids": list(self.profile_ids),
            "language_codes": list(self.language_codes),
            "script_codes": list(self.script_codes),
            "text_modalities": list(self.text_modalities),
            "source_ids": list(self.source_ids),
            "document_ids": list(self.document_ids),
            "page_ids": list(self.page_ids),
            "include_streams": list(self.include_streams),
            "exclude_streams": list(self.exclude_streams),
            "min_confidence": round(float(self.min_confidence), 6) if self.min_confidence is not None else None,
        }


@dataclass(frozen=True)
class SearchHit:
    """Traceable line-level search hit with coordinates, text tiers, and logical match spans."""

    line_uid: str
    document_id: str
    source_id: str
    page_id: str
    page_index: int
    line_id: str
    profile_id: str
    language_code: str
    script_code: str
    reading_direction: str
    text_modality: str
    writing_style: str | None
    stream: str
    region_id: str | None
    region_class: str | None
    reading_order: int
    bbox: dict[str, Any] | None
    polygon: dict[str, Any] | None
    confidence: float | None
    review_status: str
    access_control_policy: str
    redacted_for_privacy: bool
    title: str | None
    author: str | None
    date_or_period: str | None
    archive_or_publisher: str | None
    catalog_id: str | None
    work_type: str | None
    initial_ocr_text_raw: str | None
    text_raw: str
    text_normalized: str
    text_search_strict: str
    text_search_broad: str
    matched_field: str
    match_spans_tier: tuple[MappedSpan, ...]
    match_spans_raw: tuple[MappedSpan, ...]
    highlighted_text_raw: str

    def with_redaction(self, placeholder: str) -> SearchHit:
        """Return a redacted copy of this hit replacing sensitive texts and spans."""
        return replace(
            self,
            redacted_for_privacy=True,
            initial_ocr_text_raw=placeholder if self.initial_ocr_text_raw is not None else None,
            text_raw=placeholder,
            text_normalized=placeholder,
            text_search_strict=placeholder,
            text_search_broad=placeholder,
            match_spans_tier=(),
            match_spans_raw=(),
            highlighted_text_raw=placeholder,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize search hit to JSON-compatible dictionary."""
        return {
            "line_uid": self.line_uid,
            "document_id": self.document_id,
            "source_id": self.source_id,
            "page_id": self.page_id,
            "page_index": self.page_index,
            "line_id": self.line_id,
            "profile_id": self.profile_id,
            "language_code": self.language_code,
            "script_code": self.script_code,
            "reading_direction": self.reading_direction,
            "text_modality": self.text_modality,
            "writing_style": self.writing_style,
            "stream": self.stream,
            "region_id": self.region_id,
            "region_class": self.region_class,
            "reading_order": self.reading_order,
            "bbox": dict(self.bbox) if self.bbox is not None else None,
            "polygon": (
                {
                    "points": [list(pt) for pt in self.polygon["points"]],
                    "coordinate_frame": self.polygon["coordinate_frame"],
                }
                if self.polygon is not None
                else None
            ),
            "confidence": round(float(self.confidence), 6) if self.confidence is not None else None,
            "review_status": self.review_status,
            "access_control_policy": self.access_control_policy,
            "redacted_for_privacy": self.redacted_for_privacy,
            "title": self.title,
            "author": self.author,
            "date_or_period": self.date_or_period,
            "archive_or_publisher": self.archive_or_publisher,
            "catalog_id": self.catalog_id,
            "work_type": self.work_type,
            "initial_ocr_text_raw": self.initial_ocr_text_raw,
            "text_raw": self.text_raw,
            "text_normalized": self.text_normalized,
            "text_search_strict": self.text_search_strict,
            "text_search_broad": self.text_search_broad,
            "matched_field": self.matched_field,
            "match_spans_tier": [sp.to_dict() for sp in self.match_spans_tier],
            "match_spans_raw": [sp.to_dict() for sp in self.match_spans_raw],
            "highlighted_text_raw": self.highlighted_text_raw,
        }


@dataclass(frozen=True)
class SearchResponse:
    """Versioned ``p12_search_results_v1`` container returned by ``search_index``."""

    query: str
    search_tier: SearchTier
    match_mode: MatchMode
    filters: SearchFilters
    normalized_queries_by_profile: dict[str, str]
    hits: tuple[SearchHit, ...]
    redacted_hit_count: int = 0
    banners: tuple[str, ...] = ()
    schema_version: str = "p12_search_results_v1"

    @property
    def total_hits(self) -> int:
        """Total number of returned hits."""
        return len(self.hits)

    def to_dict(self) -> dict[str, Any]:
        """Serialize search response to a schema-compliant dictionary."""
        return {
            "schema_version": self.schema_version,
            "query": self.query,
            "search_tier": self.search_tier,
            "match_mode": self.match_mode,
            "filters": self.filters.to_dict(),
            "normalized_queries_by_profile": dict(sorted(self.normalized_queries_by_profile.items())),
            "total_hits": len(self.hits),
            "redacted_hit_count": self.redacted_hit_count,
            "banners": list(self.banners),
            "hits": [hit.to_dict() for hit in self.hits],
        }
