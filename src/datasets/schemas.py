"""Pure-Python Draft 2020-12 JSON Schema validators for Phase P04 dataset artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

from src.datasets.exceptions import DatasetSchemaValidationError

_SCHEMA_DIR = Path(__file__).resolve().parents[2] / "configs" / "schemas"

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
_VALID_TRAINABLE_PROFILE_IDS = _VALID_PROFILE_IDS - {"quran_mushaf_future"}
_VALID_LANGUAGES = frozenset({"tr", "ota", "ar"})
_VALID_SCRIPTS = frozenset({"Latn", "Arab"})
_VALID_MODALITIES = frozenset({"printed", "handwritten"})
_VALID_DIRECTIONS = frozenset({"ltr", "rtl"})
_VALID_LICENSE_STATUSES = frozenset({"approved", "review_required", "restricted"})
_VALID_ACL = frozenset({"public_open", "local_research_only", "private_access_controlled"})
_VALID_PERMITTED_USES = frozenset(
    {
        "local_inspection",
        "annotation",
        "non_commercial_research_training",
        "general_training",
        "evaluation_only",
        "redistribution_allowed",
        "none",
    }
)
_VALID_DIACRITICS = frozenset({"present", "absent", "partial", "not_applicable"})
_VALID_SPLIT_REVIEW_STATUSES = frozenset({"pending_review", "accepted", "corrected"})
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def load_dataset_schema(schema_name: str) -> dict[str, Any]:
    """Load a Phase P04 JSON schema from ``configs/schemas/``."""
    path = (_SCHEMA_DIR / schema_name).resolve()
    if not path.exists():
        raise DatasetSchemaValidationError(f"Schema file not found: '{schema_name}'.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetSchemaValidationError(f"Failed to parse schema '{schema_name}': {exc}") from exc
    if not isinstance(data, dict):
        raise DatasetSchemaValidationError(f"Schema '{schema_name}' must be a JSON object.")
    return data


def _req_str(val: Any, ctx: str, *, non_empty: bool = False) -> str:
    if not isinstance(val, str):
        raise DatasetSchemaValidationError(f"{ctx} must be a string; got {val!r}.")
    if non_empty and not val:
        raise DatasetSchemaValidationError(f"{ctx} must be non-empty.")
    return val


def _req_bool(val: Any, ctx: str) -> bool:
    if not isinstance(val, bool):
        raise DatasetSchemaValidationError(f"{ctx} must be a boolean; got {val!r}.")
    return val


def _req_int(val: Any, ctx: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise DatasetSchemaValidationError(f"{ctx} must be an integer; got {val!r}.")
    if min_value is not None and val < min_value:
        raise DatasetSchemaValidationError(f"{ctx} must be >= {min_value}; got {val}.")
    if max_value is not None and val > max_value:
        raise DatasetSchemaValidationError(f"{ctx} must be <= {max_value}; got {val}.")
    return val


def _req_float(val: Any, ctx: str, *, min_value: float = 0.0, max_value: float = 1.0) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise DatasetSchemaValidationError(f"{ctx} must be a number; got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval) or fval < min_value or fval > max_value:
        raise DatasetSchemaValidationError(
            f"{ctx} must be finite within [{min_value}, {max_value}]; got {val!r}."
        )
    return fval


def _validate_keys(payload: dict[str, Any], schema_name: str, ctx: str) -> None:
    schema = load_dataset_schema(schema_name)
    required = set(schema["required"])
    allowed = set(schema["properties"].keys())
    missing = sorted(required - set(payload.keys()))
    if missing:
        raise DatasetSchemaValidationError(f"{ctx} missing required keys: {missing}.")
    extra = sorted(set(payload.keys()) - allowed)
    if extra:
        raise DatasetSchemaValidationError(f"{ctx} contains unexpected keys: {extra}.")


def validate_source_record(payload: dict[str, Any]) -> None:
    """Validate a serialized ``p04_source_record_v1`` dictionary."""
    if not isinstance(payload, dict):
        raise DatasetSchemaValidationError("Source record must be a dict.")
    _validate_keys(payload, "source_record.schema.json", "source_record")
    if payload["schema_version"] != "p04_source_record_v1":
        raise DatasetSchemaValidationError(f"Invalid schema_version: {payload['schema_version']!r}.")
    _req_str(payload["source_id"], "source_id", non_empty=True)
    if payload["profile_id"] not in _VALID_PROFILE_IDS:
        raise DatasetSchemaValidationError(f"Invalid profile_id: {payload['profile_id']!r}.")
    if payload["language_code"] not in _VALID_LANGUAGES:
        raise DatasetSchemaValidationError(f"Invalid language_code: {payload['language_code']!r}.")
    if payload["script_code"] not in _VALID_SCRIPTS:
        raise DatasetSchemaValidationError(f"Invalid script_code: {payload['script_code']!r}.")
    if payload["text_modality"] not in _VALID_MODALITIES:
        raise DatasetSchemaValidationError(f"Invalid text_modality: {payload['text_modality']!r}.")
    _req_bool(payload["style_verified"], "style_verified")
    access_date = _req_str(payload["access_date"], "access_date", non_empty=True)
    if not _DATE_RE.match(access_date):
        raise DatasetSchemaValidationError(f"access_date must match YYYY-MM-DD; got {access_date!r}.")
    if payload["license_status"] not in _VALID_LICENSE_STATUSES:
        raise DatasetSchemaValidationError(f"Invalid license_status: {payload['license_status']!r}.")
    uses = payload["permitted_uses"]
    if not isinstance(uses, list) or not uses or not all(u in _VALID_PERMITTED_USES for u in uses):
        raise DatasetSchemaValidationError(f"Invalid permitted_uses: {uses!r}.")
    _req_bool(payload["contains_personal_or_private_data"], "contains_personal_or_private_data")
    if payload["access_control_policy"] not in _VALID_ACL:
        raise DatasetSchemaValidationError(
            f"Invalid access_control_policy: {payload['access_control_policy']!r}."
        )
    if payload["review_date"] is not None:
        rdate = _req_str(payload["review_date"], "review_date", non_empty=True)
        if not _DATE_RE.match(rdate):
            raise DatasetSchemaValidationError(f"review_date must match YYYY-MM-DD; got {rdate!r}.")


def validate_document_record(payload: dict[str, Any]) -> None:
    """Validate a serialized ``p04_document_record_v1`` dictionary."""
    if not isinstance(payload, dict):
        raise DatasetSchemaValidationError("Document record must be a dict.")
    _validate_keys(payload, "document_record.schema.json", "document_record")
    if payload["schema_version"] != "p04_document_record_v1":
        raise DatasetSchemaValidationError(f"Invalid schema_version: {payload['schema_version']!r}.")
    _req_str(payload["document_id"], "document_id", non_empty=True)
    _req_str(payload["source_id"], "source_id", non_empty=True)
    _req_str(payload["work_group_id"], "work_group_id", non_empty=True)
    if payload["profile_id"] not in _VALID_PROFILE_IDS:
        raise DatasetSchemaValidationError(f"Invalid profile_id: {payload['profile_id']!r}.")
    if payload["language_code"] not in _VALID_LANGUAGES:
        raise DatasetSchemaValidationError(f"Invalid language_code: {payload['language_code']!r}.")
    if payload["script_code"] not in _VALID_SCRIPTS:
        raise DatasetSchemaValidationError(f"Invalid script_code: {payload['script_code']!r}.")
    if payload["reading_direction"] not in _VALID_DIRECTIONS:
        raise DatasetSchemaValidationError(f"Invalid reading_direction: {payload['reading_direction']!r}.")
    if payload["text_modality"] not in _VALID_MODALITIES:
        raise DatasetSchemaValidationError(f"Invalid text_modality: {payload['text_modality']!r}.")
    pages = payload["pages"]
    if not isinstance(pages, list) or not pages:
        raise DatasetSchemaValidationError("document_record.pages must be a non-empty list.")
    for idx, pg in enumerate(pages):
        ctx = f"pages[{idx}]"
        if not isinstance(pg, dict):
            raise DatasetSchemaValidationError(f"{ctx} must be an object.")
        for key in ("page_id", "page_index", "image_rel_path", "image_sha256", "dhash_hex", "width", "height"):
            if key not in pg:
                raise DatasetSchemaValidationError(f"{ctx} missing required key '{key}'.")
        _req_str(pg["page_id"], f"{ctx}.page_id", non_empty=True)
        _req_int(pg["page_index"], f"{ctx}.page_index", min_value=0)
        _req_str(pg["image_rel_path"], f"{ctx}.image_rel_path", non_empty=True)
        sha = _req_str(pg["image_sha256"], f"{ctx}.image_sha256", non_empty=True)
        if not _HEX64_RE.match(sha):
            raise DatasetSchemaValidationError(f"{ctx}.image_sha256 must be 64 lowercase hex chars.")
        dh = _req_str(pg["dhash_hex"], f"{ctx}.dhash_hex", non_empty=True)
        if not _HEX16_RE.match(dh):
            raise DatasetSchemaValidationError(f"{ctx}.dhash_hex must be 16 lowercase hex chars.")
        _req_int(pg["width"], f"{ctx}.width", min_value=1)
        _req_int(pg["height"], f"{ctx}.height", min_value=1)


def validate_dataset_split_manifest(payload: dict[str, Any]) -> None:
    """Validate a serialized ``p04_dataset_split_manifest_v1`` dictionary."""
    if not isinstance(payload, dict):
        raise DatasetSchemaValidationError("Dataset split manifest must be a dict.")
    _validate_keys(payload, "dataset_split_manifest.schema.json", "dataset_split_manifest")
    if payload["schema_version"] != "p04_dataset_split_manifest_v1":
        raise DatasetSchemaValidationError(f"Invalid schema_version: {payload['schema_version']!r}.")
    _req_str(payload["dataset_version"], "dataset_version", non_empty=True)
    _req_str(payload["created_at_utc"], "created_at_utc", non_empty=True)
    if payload["profile_id"] not in _VALID_TRAINABLE_PROFILE_IDS:
        raise DatasetSchemaValidationError(
            f"profile_id {payload['profile_id']!r} is not eligible for trainable split manifests."
        )
    if payload["split_granularity"] not in ("document_or_writer", "page_prototype_only"):
        raise DatasetSchemaValidationError(f"Invalid split_granularity: {payload['split_granularity']!r}.")
    _req_int(payload["random_seed"], "random_seed")
    _req_int(payload["near_duplicate_hamming_threshold"], "near_duplicate_hamming_threshold", min_value=0, max_value=64)
    _req_bool(payload["require_second_review"], "require_second_review")

    for sha_key in ("source_registry_sha256", "manifest_content_sha256"):
        sha = _req_str(payload[sha_key], sha_key, non_empty=True)
        if not _HEX64_RE.match(sha):
            raise DatasetSchemaValidationError(f"{sha_key} must be 64 lowercase hex chars.")

    ratios = payload["ratios"]
    if not isinstance(ratios, dict) or set(ratios.keys()) != {"train", "val", "test"}:
        raise DatasetSchemaValidationError("ratios must contain exactly train, val, test.")
    total_ratio = sum(_req_float(ratios[k], f"ratios.{k}") for k in ("train", "val", "test"))
    if abs(total_ratio - 1.0) > 1e-6:
        raise DatasetSchemaValidationError(f"ratios must sum to 1.0; got {total_ratio}.")

    splits = payload["splits"]
    if not isinstance(splits, dict) or set(splits.keys()) != {"train", "val", "test"}:
        raise DatasetSchemaValidationError("splits must contain exactly train, val, test.")

    for split_name in ("train", "val", "test"):
        entries = splits[split_name]
        if not isinstance(entries, list):
            raise DatasetSchemaValidationError(f"splits.{split_name} must be a list.")
        for idx, entry in enumerate(entries):
            ctx = f"splits.{split_name}[{idx}]"
            if not isinstance(entry, dict):
                raise DatasetSchemaValidationError(f"{ctx} must be an object.")
            if entry.get("license_status") != "approved":
                raise DatasetSchemaValidationError(
                    f"{ctx} has non-approved license_status {entry.get('license_status')!r}."
                )
            if entry.get("profile_id") != payload["profile_id"]:
                raise DatasetSchemaValidationError(
                    f"{ctx} profile_id {entry.get('profile_id')!r} mismatches manifest profile {payload['profile_id']!r}."
                )
            if entry.get("review_status") not in _VALID_SPLIT_REVIEW_STATUSES:
                raise DatasetSchemaValidationError(
                    f"{ctx} invalid review_status: {entry.get('review_status')!r}."
                )
            if entry.get("diacritics_status") not in _VALID_DIACRITICS:
                raise DatasetSchemaValidationError(
                    f"{ctx} invalid diacritics_status: {entry.get('diacritics_status')!r}."
                )
            bbox = entry.get("bbox")
            if not isinstance(bbox, dict) or bbox.get("coordinate_frame") != "original_page":
                raise DatasetSchemaValidationError(f"{ctx}.bbox must use coordinate_frame='original_page'.")
            x0 = _req_int(bbox.get("x_min"), f"{ctx}.bbox.x_min", min_value=0)
            y0 = _req_int(bbox.get("y_min"), f"{ctx}.bbox.y_min", min_value=0)
            x1 = _req_int(bbox.get("x_max"), f"{ctx}.bbox.x_max", min_value=1)
            y1 = _req_int(bbox.get("y_max"), f"{ctx}.bbox.y_max", min_value=1)
            if x0 >= x1 or y0 >= y1:
                raise DatasetSchemaValidationError(f"{ctx}.bbox invalid bounds [{x0}, {y0}, {x1}, {y1}].")
