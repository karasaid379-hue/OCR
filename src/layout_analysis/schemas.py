"""JSON Schema loading and deterministic pure-Python record validators for Phase P03."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from src.layout_analysis.exceptions import SchemaValidationError
from src.layout_analysis.models import CoordinateFrame, ReadingDirection, RegionClass, StreamKind

_SCHEMA_DIR = Path(__file__).resolve().parents[2] / "configs" / "schemas"

_VALID_DIRECTIONS = {d.value for d in ReadingDirection}
_VALID_FRAMES = {f.value for f in CoordinateFrame}
_VALID_REGION_CLASSES = {r.value for r in RegionClass}
_VALID_STREAMS = {s.value for s in StreamKind}
_VALID_POLICIES = {"provided_binary", "internal_otsu", "internal_adaptive", "internal_global"}
_VALID_EDGE_TYPES = {
    "next_in_flow",
    "column_transition",
    "footnote_supplement",
    "marginal_anchor_candidate",
}


def load_json_schema(schema_name: str) -> dict[str, Any]:
    """Load a Draft 2020-12 JSON schema file from ``configs/schemas/``."""
    path = (_SCHEMA_DIR / schema_name).resolve()
    if not path.exists():
        raise SchemaValidationError(f"Schema file not found: '{schema_name}'.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SchemaValidationError(f"Failed to parse schema '{schema_name}': {exc}") from exc
    if not isinstance(data, dict):
        raise SchemaValidationError(f"Schema '{schema_name}' must be a JSON object.")
    return data


def _require_non_bool_int(val: Any, ctx: str, *, min_value: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise SchemaValidationError(f"{ctx} must be an integer; got {val!r}.")
    if min_value is not None and val < min_value:
        raise SchemaValidationError(f"{ctx} must be >= {min_value}; got {val}.")
    return val


def _require_finite_number(
    val: Any, ctx: str, *, min_value: float | None = None, max_value: float | None = None
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SchemaValidationError(f"{ctx} must be a number; got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise SchemaValidationError(f"{ctx} must be finite; got {val!r}.")
    if min_value is not None and fval < min_value:
        raise SchemaValidationError(f"{ctx} must be >= {min_value}; got {fval}.")
    if max_value is not None and fval > max_value:
        raise SchemaValidationError(f"{ctx} must be <= {max_value}; got {fval}.")
    return fval


def _require_str(val: Any, ctx: str, *, non_empty: bool = False) -> str:
    if not isinstance(val, str):
        raise SchemaValidationError(f"{ctx} must be a string; got {val!r}.")
    if non_empty and not val:
        raise SchemaValidationError(f"{ctx} must be a non-empty string.")
    return val


def _require_bool(val: Any, ctx: str) -> bool:
    if not isinstance(val, bool):
        raise SchemaValidationError(f"{ctx} must be a boolean; got {val!r}.")
    return val


def _validate_bbox_dict(obj: Any, ctx: str) -> None:
    if not isinstance(obj, dict):
        raise SchemaValidationError(f"{ctx} must be an object.")
    for k in ("x_min", "y_min", "x_max", "y_max", "coordinate_frame"):
        if k not in obj:
            raise SchemaValidationError(f"{ctx} missing required key '{k}'.")
    x0 = _require_non_bool_int(obj["x_min"], f"{ctx}.x_min", min_value=0)
    y0 = _require_non_bool_int(obj["y_min"], f"{ctx}.y_min", min_value=0)
    x1 = _require_non_bool_int(obj["x_max"], f"{ctx}.x_max", min_value=1)
    y1 = _require_non_bool_int(obj["y_max"], f"{ctx}.y_max", min_value=1)
    if x0 >= x1 or y0 >= y1:
        raise SchemaValidationError(f"{ctx} invalid bounds [{x0}, {y0}, {x1}, {y1}].")
    frame = _require_str(obj["coordinate_frame"], f"{ctx}.coordinate_frame")
    if frame not in _VALID_FRAMES:
        raise SchemaValidationError(f"{ctx}.coordinate_frame invalid: {frame!r}.")


def _validate_polygon_dict(obj: Any, ctx: str) -> None:
    if not isinstance(obj, dict):
        raise SchemaValidationError(f"{ctx} must be an object.")
    if "points" not in obj or "coordinate_frame" not in obj:
        raise SchemaValidationError(f"{ctx} missing 'points' or 'coordinate_frame'.")
    pts = obj["points"]
    if not isinstance(pts, list) or len(pts) < 3:
        raise SchemaValidationError(f"{ctx}.points must be a list of >= 3 [x, y] pairs.")
    for idx, pt in enumerate(pts):
        if not isinstance(pt, list) or len(pt) != 2:
            raise SchemaValidationError(f"{ctx}.points[{idx}] must have 2 coordinates.")
        _require_finite_number(pt[0], f"{ctx}.points[{idx}][0]")
        _require_finite_number(pt[1], f"{ctx}.points[{idx}][1]")
    frame = _require_str(obj["coordinate_frame"], f"{ctx}.coordinate_frame")
    if frame not in _VALID_FRAMES:
        raise SchemaValidationError(f"{ctx}.coordinate_frame invalid: {frame!r}.")


def _validate_quality_dict(obj: Any, ctx: str) -> None:
    if not isinstance(obj, dict):
        raise SchemaValidationError(f"{ctx} must be an object.")
    req = (
        "confidence",
        "ink_ratio",
        "component_count",
        "diacritic_component_count",
        "touches_page_border",
        "has_neighbor_intrusion",
        "possibly_merged",
        "requires_manual_review",
        "warnings",
    )
    for k in req:
        if k not in obj:
            raise SchemaValidationError(f"{ctx} missing required key '{k}'.")
    _require_finite_number(obj["confidence"], f"{ctx}.confidence", min_value=0.0, max_value=1.0)
    _require_finite_number(obj["ink_ratio"], f"{ctx}.ink_ratio", min_value=0.0, max_value=1.0)
    _require_non_bool_int(obj["component_count"], f"{ctx}.component_count", min_value=0)
    _require_non_bool_int(obj["diacritic_component_count"], f"{ctx}.diacritic_component_count", min_value=0)
    for flag in ("touches_page_border", "has_neighbor_intrusion", "possibly_merged", "requires_manual_review"):
        _require_bool(obj[flag], f"{ctx}.{flag}")
    if not isinstance(obj["warnings"], list) or not all(isinstance(w, str) for w in obj["warnings"]):
        raise SchemaValidationError(f"{ctx}.warnings must be a list of strings.")


def validate_page_layout_record(payload: dict[str, Any]) -> None:
    """Validate a serialized ``p03_page_layout_v1`` dictionary against the schema contract."""
    if not isinstance(payload, dict):
        raise SchemaValidationError("Page layout record must be a dict.")
    schema = load_json_schema("page_layout_record.schema.json")
    required = set(schema["required"])
    allowed = set(schema["properties"].keys())

    missing = sorted(required - set(payload.keys()))
    if missing:
        raise SchemaValidationError(f"Page layout record missing required keys: {missing}.")
    extra = sorted(set(payload.keys()) - allowed)
    if extra:
        raise SchemaValidationError(f"Page layout record contains unexpected keys: {extra}.")

    if payload["schema_version"] != "p03_page_layout_v1":
        raise SchemaValidationError(
            f"schema_version must be 'p03_page_layout_v1'; got {payload['schema_version']!r}."
        )
    _require_str(payload["created_at_utc"], "created_at_utc", non_empty=True)
    _require_str(payload["page_id"], "page_id", non_empty=True)
    _require_non_bool_int(payload["page_index"], "page_index", min_value=0)
    _require_str(payload["config_name"], "config_name", non_empty=True)
    if payload["reading_direction"] not in _VALID_DIRECTIONS:
        raise SchemaValidationError(f"Invalid reading_direction: {payload['reading_direction']!r}.")

    for dim_key in ("original_dimensions", "working_dimensions"):
        dim = payload[dim_key]
        if not isinstance(dim, dict):
            raise SchemaValidationError(f"{dim_key} must be an object.")
        _require_non_bool_int(dim.get("width"), f"{dim_key}.width", min_value=1)
        _require_non_bool_int(dim.get("height"), f"{dim_key}.height", min_value=1)

    bp = payload["binarization_provenance"]
    if not isinstance(bp, dict) or bp.get("policy_used") not in _VALID_POLICIES:
        raise SchemaValidationError("binarization_provenance invalid or missing valid policy_used.")
    _require_finite_number(bp.get("ink_ratio"), "binarization_provenance.ink_ratio", min_value=0.0, max_value=1.0)

    ct = payload["coordinate_transform"]
    if not isinstance(ct, dict) or ct.get("working_frame") not in _VALID_FRAMES:
        raise SchemaValidationError("coordinate_transform invalid or missing working_frame.")
    _require_bool(ct.get("is_identity"), "coordinate_transform.is_identity")

    cs = payload["component_summary"]
    if not isinstance(cs, dict) or cs.get("connectivity") not in (4, 8):
        raise SchemaValidationError("component_summary invalid or unsupported connectivity.")

    if not isinstance(payload["regions"], list):
        raise SchemaValidationError("regions must be a list.")
    for idx, reg in enumerate(payload["regions"]):
        ctx = f"regions[{idx}]"
        if not isinstance(reg, dict):
            raise SchemaValidationError(f"{ctx} must be an object.")
        _require_str(reg.get("region_id"), f"{ctx}.region_id", non_empty=True)
        _require_non_bool_int(reg.get("page_index"), f"{ctx}.page_index", min_value=0)
        if reg.get("region_class") not in _VALID_REGION_CLASSES:
            raise SchemaValidationError(f"{ctx}.region_class invalid: {reg.get('region_class')!r}.")
        if reg.get("stream") not in _VALID_STREAMS:
            raise SchemaValidationError(f"{ctx}.stream invalid: {reg.get('stream')!r}.")
        if reg.get("direction") not in _VALID_DIRECTIONS:
            raise SchemaValidationError(f"{ctx}.direction invalid: {reg.get('direction')!r}.")
        if reg.get("order_index") is not None:
            _require_non_bool_int(reg["order_index"], f"{ctx}.order_index", min_value=0)
        _validate_bbox_dict(reg.get("original_bbox"), f"{ctx}.original_bbox")
        _validate_polygon_dict(reg.get("original_polygon"), f"{ctx}.original_polygon")
        _validate_bbox_dict(reg.get("working_bbox"), f"{ctx}.working_bbox")
        _validate_quality_dict(reg.get("quality"), f"{ctx}.quality")

    if not isinstance(payload["lines"], list):
        raise SchemaValidationError("lines must be a list.")
    for idx, ln in enumerate(payload["lines"]):
        ctx = f"lines[{idx}]"
        if not isinstance(ln, dict):
            raise SchemaValidationError(f"{ctx} must be an object.")
        _require_str(ln.get("line_id"), f"{ctx}.line_id", non_empty=True)
        _require_non_bool_int(ln.get("page_index"), f"{ctx}.page_index", min_value=0)
        _require_str(ln.get("region_id"), f"{ctx}.region_id", non_empty=True)
        if ln.get("stream") not in _VALID_STREAMS:
            raise SchemaValidationError(f"{ctx}.stream invalid: {ln.get('stream')!r}.")
        _require_non_bool_int(ln.get("order_index"), f"{ctx}.order_index", min_value=0)
        if ln.get("direction") not in _VALID_DIRECTIONS:
            raise SchemaValidationError(f"{ctx}.direction invalid: {ln.get('direction')!r}.")
        _validate_bbox_dict(ln.get("original_bbox"), f"{ctx}.original_bbox")
        _validate_polygon_dict(ln.get("original_polygon"), f"{ctx}.original_polygon")
        _validate_bbox_dict(ln.get("working_bbox"), f"{ctx}.working_bbox")
        _validate_bbox_dict(ln.get("core_ink_bbox"), f"{ctx}.core_ink_bbox")
        _require_finite_number(ln.get("baseline_y"), f"{ctx}.baseline_y")
        _require_non_bool_int(ln.get("crop_width"), f"{ctx}.crop_width", min_value=1)
        _require_non_bool_int(ln.get("crop_height"), f"{ctx}.crop_height", min_value=1)
        _validate_quality_dict(ln.get("quality"), f"{ctx}.quality")

    rog = payload["reading_order_graph"]
    if not isinstance(rog, dict) or rog.get("reading_direction") not in _VALID_DIRECTIONS:
        raise SchemaValidationError("reading_order_graph invalid.")
    _require_finite_number(rog.get("ordering_confidence"), "reading_order_graph.ordering_confidence", min_value=0.0, max_value=1.0)
    _require_bool(rog.get("is_ambiguous"), "reading_order_graph.is_ambiguous")
    edges = rog.get("edges")
    if not isinstance(edges, list):
        raise SchemaValidationError("reading_order_graph.edges must be a list.")
    for idx, edge in enumerate(edges):
        if not isinstance(edge, dict) or edge.get("edge_type") not in _VALID_EDGE_TYPES:
            raise SchemaValidationError(f"reading_order_graph.edges[{idx}] invalid.")

    _require_bool(payload["requires_manual_review"], "requires_manual_review")


def validate_line_crops_manifest(payload: dict[str, Any]) -> None:
    """Validate a serialized ``p03_line_crops_manifest_v1`` dictionary against the schema contract."""
    if not isinstance(payload, dict):
        raise SchemaValidationError("Line crops manifest must be a dict.")
    schema = load_json_schema("line_crops_manifest.schema.json")
    required = set(schema["required"])
    allowed = set(schema["properties"].keys())

    missing = sorted(required - set(payload.keys()))
    if missing:
        raise SchemaValidationError(f"Line crops manifest missing required keys: {missing}.")
    extra = sorted(set(payload.keys()) - allowed)
    if extra:
        raise SchemaValidationError(f"Line crops manifest contains unexpected keys: {extra}.")
    if payload["schema_version"] != "p03_line_crops_manifest_v1":
        raise SchemaValidationError(
            f"schema_version must be 'p03_line_crops_manifest_v1'; got {payload['schema_version']!r}."
        )
    if payload["reading_direction"] not in _VALID_DIRECTIONS:
        raise SchemaValidationError(f"Invalid reading_direction: {payload['reading_direction']!r}.")
    line_count = _require_non_bool_int(payload["line_count"], "line_count", min_value=0)
    lines = payload["lines"]
    if not isinstance(lines, list) or len(lines) != line_count:
        raise SchemaValidationError("line_count must equal len(lines).")

    for idx, entry in enumerate(lines):
        ctx = f"lines[{idx}]"
        if not isinstance(entry, dict):
            raise SchemaValidationError(f"{ctx} must be an object.")
        for k in (
            "line_id",
            "page_id",
            "page_index",
            "profile_id",
            "region_id",
            "direction",
            "order_index",
            "stream",
            "crop_path",
            "crop_sha256",
            "crop_width",
            "crop_height",
            "original_bbox",
            "original_polygon",
            "working_bbox",
            "warnings",
        ):
            if k not in entry:
                raise SchemaValidationError(f"{ctx} missing required key '{k}'.")
        _require_str(entry["line_id"], f"{ctx}.line_id", non_empty=True)
        _require_str(entry["crop_path"], f"{ctx}.crop_path", non_empty=True)
        sha = _require_str(entry["crop_sha256"], f"{ctx}.crop_sha256", non_empty=True)
        if len(sha) < 64:
            raise SchemaValidationError(f"{ctx}.crop_sha256 must be a 64-char hex digest.")
        _require_non_bool_int(entry["order_index"], f"{ctx}.order_index", min_value=0)
        _require_non_bool_int(entry["crop_width"], f"{ctx}.crop_width", min_value=1)
        _require_non_bool_int(entry["crop_height"], f"{ctx}.crop_height", min_value=1)
        _validate_bbox_dict(entry["original_bbox"], f"{ctx}.original_bbox")
        _validate_polygon_dict(entry["original_polygon"], f"{ctx}.original_polygon")
        _validate_bbox_dict(entry["working_bbox"], f"{ctx}.working_bbox")
