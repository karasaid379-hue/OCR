"""Pure-Python Draft 2020-12 schema validators for Phase P12 export payloads."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

from src.export.exceptions import ExportSchemaValidationError

_SCHEMA_DIR = Path(__file__).resolve().parents[2] / "configs" / "schemas"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

_VALID_ACTIVE_PROFILES = frozenset(
    {
        "tr_latin_print",
        "ottoman_print",
        "ottoman_handwritten",
        "ar_modern_print",
        "ar_historical_print",
        "ar_handwritten",
    }
)
_VALID_LANGUAGES = frozenset({"tr", "ota", "ar"})
_VALID_SCRIPTS = frozenset({"Latn", "Arab"})
_VALID_DIRECTIONS = frozenset({"ltr", "rtl"})
_VALID_TASKS = frozenset({"OCR", "HTR"})
_VALID_MODALITIES = frozenset({"printed", "handwritten"})
_VALID_LICENSE_STATUSES = frozenset({"approved", "review_required", "restricted"})
_VALID_ACL = frozenset({"public_open", "local_research_only", "private_access_controlled"})
_VALID_SOURCE_MODES = frozenset({"scanned_image", "native_text", "mixed"})
_VALID_STREAMS = frozenset({"primary", "footnote", "marginalia", "non_text"})
_VALID_SEARCH_TIERS = frozenset({"raw", "normalized", "strict", "broad"})
_VALID_MATCH_MODES = frozenset({"substring", "token", "phrase"})
_VALID_MATCHED_FIELDS = frozenset(
    {"text_raw", "text_normalized", "text_search_strict", "text_search_broad"}
)


def load_p12_schema(schema_name: str) -> dict[str, Any]:
    """Load a Phase P12 JSON schema from ``configs/schemas/``."""
    path = (_SCHEMA_DIR / schema_name).resolve()
    if not path.exists():
        raise ExportSchemaValidationError(f"Schema file not found: '{schema_name}'.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportSchemaValidationError(f"Failed to parse schema '{schema_name}': {exc}") from exc
    if not isinstance(data, dict):
        raise ExportSchemaValidationError(f"Schema '{schema_name}' must be a JSON object.")
    return data


def _req_str(val: Any, ctx: str, *, non_empty: bool = False) -> str:
    if not isinstance(val, str):
        raise ExportSchemaValidationError(f"{ctx} must be a string; got {val!r}.")
    if non_empty and not val:
        raise ExportSchemaValidationError(f"{ctx} must be non-empty.")
    return val


def _opt_str(val: Any, ctx: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise ExportSchemaValidationError(f"{ctx} must be string or null; got {val!r}.")
    return val


def _req_bool(val: Any, ctx: str) -> bool:
    if not isinstance(val, bool):
        raise ExportSchemaValidationError(f"{ctx} must be boolean; got {val!r}.")
    return val


def _req_int(val: Any, ctx: str, *, min_value: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ExportSchemaValidationError(f"{ctx} must be integer; got {val!r}.")
    if min_value is not None and val < min_value:
        raise ExportSchemaValidationError(f"{ctx} must be >= {min_value}; got {val}.")
    return val


def _check_keys(obj: Any, required: set[str], allowed: set[str], ctx: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ExportSchemaValidationError(f"{ctx} must be an object.")
    missing = sorted(required - set(obj.keys()))
    if missing:
        raise ExportSchemaValidationError(f"{ctx} missing required keys: {missing}.")
    extra = sorted(set(obj.keys()) - allowed)
    if extra:
        raise ExportSchemaValidationError(f"{ctx} contains unexpected keys: {extra}.")
    return obj


def _validate_bbox(bbox: Any, ctx: str) -> None:
    if bbox is None:
        return
    obj = _check_keys(
        bbox,
        {"x_min", "y_min", "x_max", "y_max", "coordinate_frame"},
        {"x_min", "y_min", "x_max", "y_max", "coordinate_frame"},
        ctx,
    )
    x0 = _req_int(obj["x_min"], f"{ctx}.x_min", min_value=0)
    y0 = _req_int(obj["y_min"], f"{ctx}.y_min", min_value=0)
    x1 = _req_int(obj["x_max"], f"{ctx}.x_max", min_value=1)
    y1 = _req_int(obj["y_max"], f"{ctx}.y_max", min_value=1)
    if x0 >= x1 or y0 >= y1:
        raise ExportSchemaValidationError(f"{ctx} invalid bounds [{x0}, {y0}, {x1}, {y1}].")
    if obj["coordinate_frame"] != "original_page":
        raise ExportSchemaValidationError(
            f"{ctx}.coordinate_frame must be 'original_page'; got {obj['coordinate_frame']!r}."
        )


def _validate_polygon(poly: Any, ctx: str) -> None:
    if poly is None:
        return
    obj = _check_keys(poly, {"points", "coordinate_frame"}, {"points", "coordinate_frame"}, ctx)
    if obj["coordinate_frame"] != "original_page":
        raise ExportSchemaValidationError(f"{ctx}.coordinate_frame must be 'original_page'.")
    pts = obj["points"]
    if not isinstance(pts, list) or len(pts) < 3:
        raise ExportSchemaValidationError(f"{ctx}.points must contain >= 3 points.")
    for idx, pt in enumerate(pts):
        if not isinstance(pt, list) or len(pt) != 2:
            raise ExportSchemaValidationError(f"{ctx}.points[{idx}] must be [x, y].")
        for coord in pt:
            if isinstance(coord, bool) or not isinstance(coord, (int, float)) or not math.isfinite(float(coord)):
                raise ExportSchemaValidationError(f"{ctx}.points[{idx}] has invalid coordinate {coord!r}.")


def validate_document_ocr_bundle(payload: dict[str, Any]) -> None:
    """Validate a serialized ``p12_document_ocr_bundle_v1`` payload against its JSON schema."""
    schema = load_p12_schema("p12_document_ocr_bundle.schema.json")
    _check_keys(payload, set(schema["required"]), set(schema["properties"].keys()), "document_ocr_bundle")
    if payload["schema_version"] != "p12_document_ocr_bundle_v1":
        raise ExportSchemaValidationError(
            f"Invalid schema_version: {payload['schema_version']!r}."
        )
    _req_str(payload["exported_at_utc"], "exported_at_utc", non_empty=True)
    _req_bool(payload["redacted_for_privacy"], "redacted_for_privacy")
    if not isinstance(payload["banners"], list) or not all(isinstance(b, str) for b in payload["banners"]):
        raise ExportSchemaValidationError("banners must be a list of strings.")

    defs = schema["$defs"]
    doc = _check_keys(
        payload["document"],
        set(defs["document_info"]["required"]),
        set(defs["document_info"]["properties"].keys()),
        "document",
    )
    _req_str(doc["document_id"], "document.document_id", non_empty=True)
    if doc["profile_id"] not in _VALID_ACTIVE_PROFILES:
        raise ExportSchemaValidationError(f"Invalid document.profile_id: {doc['profile_id']!r}.")
    if doc["language_code"] not in _VALID_LANGUAGES:
        raise ExportSchemaValidationError(f"Invalid document.language_code: {doc['language_code']!r}.")
    if doc["script_code"] not in _VALID_SCRIPTS:
        raise ExportSchemaValidationError(f"Invalid document.script_code: {doc['script_code']!r}.")
    if doc["reading_direction"] not in _VALID_DIRECTIONS:
        raise ExportSchemaValidationError(f"Invalid document.reading_direction: {doc['reading_direction']!r}.")
    if doc["recognition_task"] not in _VALID_TASKS:
        raise ExportSchemaValidationError(f"Invalid document.recognition_task: {doc['recognition_task']!r}.")
    if doc["text_modality"] not in _VALID_MODALITIES:
        raise ExportSchemaValidationError(f"Invalid document.text_modality: {doc['text_modality']!r}.")
    _req_bool(doc["style_verified"], "document.style_verified")
    for opt_k in (
        "writing_style",
        "writer_id",
        "title",
        "author",
        "date_or_period",
        "archive_or_publisher",
        "catalog_id",
        "work_type",
        "volume_or_issue",
        "edition",
    ):
        _opt_str(doc[opt_k], f"document.{opt_k}")

    prov = _check_keys(
        payload["provenance"],
        set(defs["provenance_info"]["required"]),
        set(defs["provenance_info"]["properties"].keys()),
        "provenance",
    )
    _req_str(prov["source_id"], "provenance.source_id", non_empty=True)
    if prov["license_status"] not in _VALID_LICENSE_STATUSES:
        raise ExportSchemaValidationError(f"Invalid provenance.license_status: {prov['license_status']!r}.")
    if prov["access_control_policy"] not in _VALID_ACL:
        raise ExportSchemaValidationError(f"Invalid provenance.access_control_policy: {prov['access_control_policy']!r}.")
    _req_bool(prov["contains_personal_or_private_data"], "provenance.contains_personal_or_private_data")

    rmeta = _check_keys(
        payload["recognition_metadata"],
        set(defs["recognition_metadata"]["required"]),
        set(defs["recognition_metadata"]["properties"].keys()),
        "recognition_metadata",
    )
    for req_k in ("transcription_policy_id", "normalization_policy_id", "search_policy_id"):
        _req_str(rmeta[req_k], f"recognition_metadata.{req_k}", non_empty=True)

    pages = payload["pages"]
    if not isinstance(pages, list) or not pages:
        raise ExportSchemaValidationError("pages must be a non-empty list.")

    page_req = set(defs["page_record"]["required"])
    page_all = set(defs["page_record"]["properties"].keys())
    line_req = set(defs["line_record"]["required"])
    line_all = set(defs["line_record"]["properties"].keys())

    for p_idx, page in enumerate(pages):
        p_ctx = f"pages[{p_idx}]"
        p_obj = _check_keys(page, page_req, page_all, p_ctx)
        _req_str(p_obj["page_id"], f"{p_ctx}.page_id", non_empty=True)
        _req_int(p_obj["page_index"], f"{p_ctx}.page_index", min_value=0)
        if p_obj["source_mode"] not in _VALID_SOURCE_MODES:
            raise ExportSchemaValidationError(f"{p_ctx}.source_mode invalid: {p_obj['source_mode']!r}.")
        sha = _opt_str(p_obj["page_image_sha256"], f"{p_ctx}.page_image_sha256")
        if sha is not None and not _HEX64_RE.match(sha):
            raise ExportSchemaValidationError(f"{p_ctx}.page_image_sha256 must be 64 hex chars.")
        if p_obj["width"] is not None:
            _req_int(p_obj["width"], f"{p_ctx}.width", min_value=1)
        if p_obj["height"] is not None:
            _req_int(p_obj["height"], f"{p_ctx}.height", min_value=1)
        streams = _check_keys(
            p_obj["streams"],
            set(_VALID_STREAMS),
            set(_VALID_STREAMS),
            f"{p_ctx}.streams",
        )
        for st_k, st_vals in streams.items():
            if not isinstance(st_vals, list) or not all(isinstance(v, str) for v in st_vals):
                raise ExportSchemaValidationError(f"{p_ctx}.streams.{st_k} must be a list of strings.")

        lines = p_obj["lines"]
        if not isinstance(lines, list):
            raise ExportSchemaValidationError(f"{p_ctx}.lines must be a list.")
        for l_idx, ln in enumerate(lines):
            l_ctx = f"{p_ctx}.lines[{l_idx}]"
            l_obj = _check_keys(ln, line_req, line_all, l_ctx)
            _req_str(l_obj["line_id"], f"{l_ctx}.line_id", non_empty=True)
            _req_int(l_obj["reading_order"], f"{l_ctx}.reading_order", min_value=0)
            if l_obj["stream"] not in _VALID_STREAMS:
                raise ExportSchemaValidationError(f"{l_ctx}.stream invalid: {l_obj['stream']!r}.")
            _opt_str(l_obj["region_id"], f"{l_ctx}.region_id")
            _opt_str(l_obj["region_class"], f"{l_ctx}.region_class")
            _opt_str(l_obj["anchor_line_id"], f"{l_ctx}.anchor_line_id")
            _validate_bbox(l_obj["bbox"], f"{l_ctx}.bbox")
            _validate_polygon(l_obj["polygon"], f"{l_ctx}.polygon")
            _opt_str(l_obj["crop_rel_path"], f"{l_ctx}.crop_rel_path")
            conf = l_obj["confidence"]
            if conf is not None:
                if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
                    raise ExportSchemaValidationError(f"{l_ctx}.confidence must be in [0, 1] or null; got {conf!r}.")
            _req_str(l_obj["review_status"], f"{l_ctx}.review_status", non_empty=True)
            _req_bool(l_obj["has_uncertainty"], f"{l_ctx}.has_uncertainty")
            _opt_str(l_obj["initial_ocr_text_raw"], f"{l_ctx}.initial_ocr_text_raw")
            for tf in ("text_raw", "text_normalized", "text_search_strict", "text_search_broad"):
                _req_str(l_obj[tf], f"{l_ctx}.{tf}")


def validate_search_results(payload: dict[str, Any]) -> None:
    """Validate a serialized ``p12_search_results_v1`` payload against its JSON schema."""
    schema = load_p12_schema("p12_search_results.schema.json")
    _check_keys(payload, set(schema["required"]), set(schema["properties"].keys()), "search_results")
    if payload["schema_version"] != "p12_search_results_v1":
        raise ExportSchemaValidationError(
            f"Invalid schema_version: {payload['schema_version']!r}."
        )
    _req_str(payload["query"], "query", non_empty=True)
    if payload["search_tier"] not in _VALID_SEARCH_TIERS:
        raise ExportSchemaValidationError(f"Invalid search_tier: {payload['search_tier']!r}.")
    if payload["match_mode"] not in _VALID_MATCH_MODES:
        raise ExportSchemaValidationError(f"Invalid match_mode: {payload['match_mode']!r}.")
    _req_int(payload["total_hits"], "total_hits", min_value=0)
    _req_int(payload["redacted_hit_count"], "redacted_hit_count", min_value=0)

    defs = schema["$defs"]
    _check_keys(
        payload["filters"],
        set(defs["search_filters"]["required"]),
        set(defs["search_filters"]["properties"].keys()),
        "filters",
    )
    if not isinstance(payload["hits"], list):
        raise ExportSchemaValidationError("hits must be a list.")

    hit_req = set(defs["search_hit"]["required"])
    hit_all = set(defs["search_hit"]["properties"].keys())
    span_req = set(defs["match_span"]["required"])
    span_all = set(defs["match_span"]["properties"].keys())

    for idx, hit in enumerate(payload["hits"]):
        ctx = f"hits[{idx}]"
        h_obj = _check_keys(hit, hit_req, hit_all, ctx)
        _req_str(h_obj["line_uid"], f"{ctx}.line_uid", non_empty=True)
        if h_obj["language_code"] not in _VALID_LANGUAGES:
            raise ExportSchemaValidationError(f"{ctx}.language_code invalid: {h_obj['language_code']!r}.")
        if h_obj["script_code"] not in _VALID_SCRIPTS:
            raise ExportSchemaValidationError(f"{ctx}.script_code invalid: {h_obj['script_code']!r}.")
        if h_obj["reading_direction"] not in _VALID_DIRECTIONS:
            raise ExportSchemaValidationError(f"{ctx}.reading_direction invalid: {h_obj['reading_direction']!r}.")
        if h_obj["stream"] not in _VALID_STREAMS:
            raise ExportSchemaValidationError(f"{ctx}.stream invalid: {h_obj['stream']!r}.")
        if h_obj["access_control_policy"] not in _VALID_ACL:
            raise ExportSchemaValidationError(f"{ctx}.access_control_policy invalid.")
        if h_obj["matched_field"] not in _VALID_MATCHED_FIELDS:
            raise ExportSchemaValidationError(f"{ctx}.matched_field invalid: {h_obj['matched_field']!r}.")
        _req_bool(h_obj["redacted_for_privacy"], f"{ctx}.redacted_for_privacy")
        _validate_bbox(h_obj["bbox"], f"{ctx}.bbox")
        _validate_polygon(h_obj["polygon"], f"{ctx}.polygon")
        for span_key in ("match_spans_tier", "match_spans_raw"):
            spans = h_obj[span_key]
            if not isinstance(spans, list):
                raise ExportSchemaValidationError(f"{ctx}.{span_key} must be a list.")
            for s_idx, sp in enumerate(spans):
                sp_obj = _check_keys(sp, span_req, span_all, f"{ctx}.{span_key}[{s_idx}]")
                _req_int(sp_obj["start"], f"{ctx}.{span_key}[{s_idx}].start", min_value=0)
                _req_int(sp_obj["end"], f"{ctx}.{span_key}[{s_idx}].end", min_value=0)
                _req_str(sp_obj["matched_text"], f"{ctx}.{span_key}[{s_idx}].matched_text")
