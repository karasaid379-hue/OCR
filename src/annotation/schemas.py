"""Pure-Python Draft 2020-12 JSON Schema validator for ``p04_page_annotations_v1``."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from src.annotation.exceptions import AnnotationSchemaError
from src.annotation.policy import (
    AnnotationType,
    DiacriticsStatus,
    ReviewStatus,
    validate_raw_transcription,
)

_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "schemas" / "annotation_page.schema.json"
)

_VALID_PROFILE_IDS = frozenset(
    {
        "tr_latin_print",
        "ottoman_print",
        "ottoman_handwritten",
        "ar_modern_print",
        "ar_historical_print",
        "ar_handwritten",
        "quran_mushaf_future",
    }
)
_VALID_LANGUAGES = frozenset({"tr", "ota", "ar"})
_VALID_SCRIPTS = frozenset({"Latn", "Arab"})
_VALID_DIRECTIONS = frozenset({"ltr", "rtl"})
_VALID_MODALITIES = frozenset({"printed", "handwritten"})
_VALID_STREAMS = frozenset({"primary", "footnote", "marginalia", "non_text"})
_VALID_ANNOTATION_TYPES = {a.value for a in AnnotationType}
_VALID_DIACRITICS = {d.value for d in DiacriticsStatus}
_VALID_REVIEW_STATUSES = {r.value for r in ReviewStatus}
_VALID_ACTOR_ROLES = frozenset({"annotator", "reviewer"})
_VALID_AUDIT_ACTIONS = frozenset(
    {"created", "updated", "box_adjusted", "accepted", "rejected", "corrected"}
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def load_annotation_schema() -> dict[str, Any]:
    """Load ``configs/schemas/annotation_page.schema.json``."""
    if not _SCHEMA_PATH.exists():
        raise AnnotationSchemaError(f"Annotation schema file not found: '{_SCHEMA_PATH}'.")
    try:
        data = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnnotationSchemaError(f"Failed to parse annotation schema: {exc}") from exc
    if not isinstance(data, dict):
        raise AnnotationSchemaError("Annotation schema must be a JSON object.")
    return data


def _req_str(val: Any, ctx: str, *, non_empty: bool = False) -> str:
    if not isinstance(val, str):
        raise AnnotationSchemaError(f"{ctx} must be a string; got {val!r}.")
    if non_empty and not val:
        raise AnnotationSchemaError(f"{ctx} must be non-empty.")
    return val


def _req_int(val: Any, ctx: str, *, min_value: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise AnnotationSchemaError(f"{ctx} must be an integer; got {val!r}.")
    if val < min_value:
        raise AnnotationSchemaError(f"{ctx} must be >= {min_value}; got {val}.")
    return val


def _req_bool(val: Any, ctx: str) -> bool:
    if not isinstance(val, bool):
        raise AnnotationSchemaError(f"{ctx} must be a boolean; got {val!r}.")
    return val


def _validate_bbox(obj: Any, ctx: str, *, max_w: int, max_h: int) -> None:
    if not isinstance(obj, dict):
        raise AnnotationSchemaError(f"{ctx} must be an object.")
    req = {"x_min", "y_min", "x_max", "y_max", "coordinate_frame"}
    if set(obj.keys()) != req:
        raise AnnotationSchemaError(f"{ctx} keys must be {sorted(req)}; got {sorted(obj.keys())}.")
    x0 = _req_int(obj["x_min"], f"{ctx}.x_min", min_value=0)
    y0 = _req_int(obj["y_min"], f"{ctx}.y_min", min_value=0)
    x1 = _req_int(obj["x_max"], f"{ctx}.x_max", min_value=1)
    y1 = _req_int(obj["y_max"], f"{ctx}.y_max", min_value=1)
    if obj["coordinate_frame"] != "original_page":
        raise AnnotationSchemaError(
            f"{ctx}.coordinate_frame must be 'original_page'; got {obj['coordinate_frame']!r}."
        )
    if x0 >= x1 or y0 >= y1:
        raise AnnotationSchemaError(f"{ctx} invalid bounds [{x0}, {y0}, {x1}, {y1}].")
    if x1 > max_w or y1 > max_h:
        raise AnnotationSchemaError(f"{ctx} exceeds page bounds {max_w}x{max_h}.")


def validate_page_annotations_payload(payload: dict[str, Any]) -> None:
    """Validate a serialized ``p04_page_annotations_v1`` dictionary against the schema contract."""
    if not isinstance(payload, dict):
        raise AnnotationSchemaError("Page annotation payload must be a dict.")
    schema = load_annotation_schema()
    required = set(schema["required"])
    allowed = set(schema["properties"].keys())
    missing = sorted(required - set(payload.keys()))
    if missing:
        raise AnnotationSchemaError(f"Annotation document missing required keys: {missing}.")
    extra = sorted(set(payload.keys()) - allowed)
    if extra:
        raise AnnotationSchemaError(f"Annotation document contains unexpected keys: {extra}.")

    if payload["schema_version"] != "p04_page_annotations_v1":
        raise AnnotationSchemaError(f"Invalid schema_version: {payload['schema_version']!r}.")
    for key in (
        "saved_at_utc",
        "source_id",
        "document_id",
        "page_id",
        "page_image_rel_path",
        "normalization_policy_id",
    ):
        _req_str(payload[key], key, non_empty=True)

    sha = _req_str(payload["page_image_sha256"], "page_image_sha256", non_empty=True)
    if not _HEX64_RE.match(sha):
        raise AnnotationSchemaError("page_image_sha256 must be 64 lowercase hex characters.")

    _req_int(payload["page_index"], "page_index", min_value=0)
    page_w = _req_int(payload["page_width"], "page_width", min_value=1)
    page_h = _req_int(payload["page_height"], "page_height", min_value=1)

    if payload["profile_id"] not in _VALID_PROFILE_IDS:
        raise AnnotationSchemaError(f"Invalid profile_id: {payload['profile_id']!r}.")
    if payload["language_code"] not in _VALID_LANGUAGES:
        raise AnnotationSchemaError(f"Invalid language_code: {payload['language_code']!r}.")
    if payload["script_code"] not in _VALID_SCRIPTS:
        raise AnnotationSchemaError(f"Invalid script_code: {payload['script_code']!r}.")
    if payload["reading_direction"] not in _VALID_DIRECTIONS:
        raise AnnotationSchemaError(f"Invalid reading_direction: {payload['reading_direction']!r}.")
    if payload["text_modality"] not in _VALID_MODALITIES:
        raise AnnotationSchemaError(f"Invalid text_modality: {payload['text_modality']!r}.")

    lines = payload["lines"]
    if not isinstance(lines, list):
        raise AnnotationSchemaError("lines must be a list.")

    line_req = set(schema["properties"]["lines"]["items"]["required"])
    line_allowed = set(schema["properties"]["lines"]["items"]["properties"].keys())
    audit_req = set(schema["$defs"]["audit_event"]["required"])
    audit_allowed = set(schema["$defs"]["audit_event"]["properties"].keys())

    for idx, ln in enumerate(lines):
        ctx = f"lines[{idx}]"
        if not isinstance(ln, dict):
            raise AnnotationSchemaError(f"{ctx} must be an object.")
        miss_l = sorted(line_req - set(ln.keys()))
        if miss_l:
            raise AnnotationSchemaError(f"{ctx} missing required keys: {miss_l}.")
        extra_l = sorted(set(ln.keys()) - line_allowed)
        if extra_l:
            raise AnnotationSchemaError(f"{ctx} unexpected keys: {extra_l}.")

        _req_str(ln["line_id"], f"{ctx}.line_id", non_empty=True)
        _req_int(ln["order_index"], f"{ctx}.order_index", min_value=0)
        if ln["stream"] not in _VALID_STREAMS:
            raise AnnotationSchemaError(f"{ctx}.stream invalid: {ln['stream']!r}.")
        if ln["annotation_type"] not in _VALID_ANNOTATION_TYPES:
            raise AnnotationSchemaError(f"{ctx}.annotation_type invalid: {ln['annotation_type']!r}.")
        _validate_bbox(ln["bbox"], f"{ctx}.bbox", max_w=page_w, max_h=page_h)

        if ln["crop_sha256"] is not None:
            csha = _req_str(ln["crop_sha256"], f"{ctx}.crop_sha256", non_empty=True)
            if not _HEX64_RE.match(csha):
                raise AnnotationSchemaError(f"{ctx}.crop_sha256 must be 64 lowercase hex characters.")

        text_raw = _req_str(ln["text_raw"], f"{ctx}.text_raw")
        _req_str(ln["text_normalized"], f"{ctx}.text_normalized")
        _req_str(ln["text_search"], f"{ctx}.text_search")
        validate_raw_transcription(text_raw, AnnotationType(ln["annotation_type"]))

        if ln["diacritics_status"] not in _VALID_DIACRITICS:
            raise AnnotationSchemaError(f"{ctx}.diacritics_status invalid: {ln['diacritics_status']!r}.")
        if not isinstance(ln["special_tokens_used"], list):
            raise AnnotationSchemaError(f"{ctx}.special_tokens_used must be a list.")
        _req_bool(ln["has_uncertainty"], f"{ctx}.has_uncertainty")
        _req_str(ln["uncertainty_notes"], f"{ctx}.uncertainty_notes")
        _req_str(ln["annotator_id"], f"{ctx}.annotator_id", non_empty=True)
        _req_str(ln["annotated_at_utc"], f"{ctx}.annotated_at_utc", non_empty=True)

        r_status = ln["review_status"]
        if r_status not in _VALID_REVIEW_STATUSES:
            raise AnnotationSchemaError(f"{ctx}.review_status invalid: {r_status!r}.")
        if r_status in ("accepted", "rejected", "corrected"):
            rev_id = _req_str(ln["reviewer_id"], f"{ctx}.reviewer_id", non_empty=True)
            _req_str(ln["reviewed_at_utc"], f"{ctx}.reviewed_at_utc", non_empty=True)
            if rev_id.strip() == ln["annotator_id"].strip():
                raise AnnotationSchemaError(
                    f"{ctx} reviewer_id cannot equal annotator_id ({rev_id!r})."
                )

        trail = ln["audit_trail"]
        if not isinstance(trail, list) or not trail:
            raise AnnotationSchemaError(f"{ctx}.audit_trail must be a non-empty list.")
        for e_idx, ev in enumerate(trail):
            ectx = f"{ctx}.audit_trail[{e_idx}]"
            if not isinstance(ev, dict):
                raise AnnotationSchemaError(f"{ectx} must be an object.")
            if set(ev.keys()) != audit_allowed or (audit_req - set(ev.keys())):
                raise AnnotationSchemaError(f"{ectx} keys do not match schema.")
            _req_str(ev["event_id"], f"{ectx}.event_id", non_empty=True)
            _req_str(ev["timestamp_utc"], f"{ectx}.timestamp_utc", non_empty=True)
            _req_str(ev["actor_id"], f"{ectx}.actor_id", non_empty=True)
            if ev["actor_role"] not in _VALID_ACTOR_ROLES:
                raise AnnotationSchemaError(f"{ectx}.actor_role invalid: {ev['actor_role']!r}.")
            if ev["action"] not in _VALID_AUDIT_ACTIONS:
                raise AnnotationSchemaError(f"{ectx}.action invalid: {ev['action']!r}.")
            if ev["new_review_status"] not in _VALID_REVIEW_STATUSES:
                raise AnnotationSchemaError(
                    f"{ectx}.new_review_status invalid: {ev['new_review_status']!r}."
                )
