"""Deterministic schema-validated JSON exporters and round-trip loaders (Phase P12)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.export.exceptions import ExportSchemaValidationError
from src.export.schemas import validate_document_ocr_bundle, validate_search_results
from src.search.governance import redact_document_bundle, redact_search_response
from src.search.models import DocumentOCRBundle, SearchResponse


def export_bundle_to_json(
    bundle: DocumentOCRBundle,
    output_path: str | Path | None = None,
    *,
    redact_non_public: bool = True,
) -> str:
    """Serialize and schema-validate a ``p12_document_ocr_bundle_v1`` JSON payload."""
    effective = redact_document_bundle(bundle) if redact_non_public else bundle
    payload = effective.to_dict()
    validate_document_ocr_bundle(payload)
    rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
    return rendered


def load_bundle_from_json(path: str | Path) -> DocumentOCRBundle:
    """Load and schema-validate a ``p12_document_ocr_bundle_v1`` JSON file."""
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise ExportSchemaValidationError(f"Bundle JSON file not found: '{resolved}'.")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportSchemaValidationError(f"Failed to parse bundle JSON '{resolved}': {exc}") from exc
    if not isinstance(payload, dict):
        raise ExportSchemaValidationError(f"Bundle JSON '{resolved}' must be a JSON object.")
    validate_document_ocr_bundle(payload)
    return DocumentOCRBundle.from_dict(payload)


def export_search_results_to_json(
    response: SearchResponse,
    output_path: str | Path | None = None,
    *,
    redact_non_public: bool = True,
) -> str:
    """Serialize and schema-validate a ``p12_search_results_v1`` JSON payload."""
    effective = redact_search_response(response) if redact_non_public else response
    payload = effective.to_dict()
    validate_search_results(payload)
    rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
    return rendered


def load_search_results_from_json(path: str | Path) -> dict[str, Any]:
    """Load and schema-validate a ``p12_search_results_v1`` JSON file."""
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise ExportSchemaValidationError(f"Search results JSON file not found: '{resolved}'.")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportSchemaValidationError(f"Failed to parse search results JSON '{resolved}': {exc}") from exc
    if not isinstance(payload, dict):
        raise ExportSchemaValidationError(f"Search results JSON '{resolved}' must be a JSON object.")
    validate_search_results(payload)
    return payload
