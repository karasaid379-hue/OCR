"""Public API for MIRAS OCR Phase P12 structured export layer."""

from __future__ import annotations

from src.export.exceptions import ExportError, ExportSchemaValidationError
from src.export.html_exporter import (
    export_bundle_to_html,
    export_search_results_to_html,
    render_highlighted_html,
)
from src.export.json_exporter import (
    export_bundle_to_json,
    export_search_results_to_json,
    load_bundle_from_json,
    load_search_results_from_json,
)
from src.export.schemas import (
    load_p12_schema,
    validate_document_ocr_bundle,
    validate_search_results,
)
from src.export.tabular_exporter import (
    BUNDLE_TABULAR_COLUMNS,
    SEARCH_TABULAR_COLUMNS,
    export_bundle_to_csv,
    export_bundle_to_jsonl,
    export_search_results_to_csv,
    export_search_results_to_jsonl,
    load_csv_rows,
    load_jsonl_rows,
)
from src.export.txt_exporter import TextExportTier, export_bundle_to_txt

__all__ = [
    "BUNDLE_TABULAR_COLUMNS",
    "ExportError",
    "ExportSchemaValidationError",
    "SEARCH_TABULAR_COLUMNS",
    "TextExportTier",
    "export_bundle_to_csv",
    "export_bundle_to_html",
    "export_bundle_to_json",
    "export_bundle_to_jsonl",
    "export_bundle_to_txt",
    "export_search_results_to_csv",
    "export_search_results_to_html",
    "export_search_results_to_json",
    "export_search_results_to_jsonl",
    "load_bundle_from_json",
    "load_csv_rows",
    "load_jsonl_rows",
    "load_p12_schema",
    "load_search_results_from_json",
    "render_highlighted_html",
    "validate_document_ocr_bundle",
    "validate_search_results",
]
