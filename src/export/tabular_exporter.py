"""Tabular CSV and JSONL line-level exporters with round-trip loaders (Phase P12)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from src.search.governance import redact_document_bundle, redact_search_response
from src.search.models import STREAM_SORT_RANK, DocumentOCRBundle, SearchResponse

BUNDLE_TABULAR_COLUMNS: tuple[str, ...] = (
    "document_id",
    "source_id",
    "page_id",
    "page_index",
    "line_id",
    "profile_id",
    "language_code",
    "script_code",
    "reading_direction",
    "text_modality",
    "writing_style",
    "title",
    "author",
    "date_or_period",
    "archive_or_publisher",
    "catalog_id",
    "work_type",
    "stream",
    "region_id",
    "region_class",
    "anchor_line_id",
    "reading_order",
    "coordinate_frame",
    "bbox_x_min",
    "bbox_y_min",
    "bbox_x_max",
    "bbox_y_max",
    "polygon_json",
    "confidence",
    "review_status",
    "has_uncertainty",
    "access_control_policy",
    "redacted_for_privacy",
    "initial_ocr_text_raw",
    "text_raw",
    "text_normalized",
    "text_search_strict",
    "text_search_broad",
)

SEARCH_TABULAR_COLUMNS: tuple[str, ...] = (
    "query",
    "search_tier",
    "match_mode",
    "line_uid",
    "document_id",
    "source_id",
    "page_id",
    "page_index",
    "line_id",
    "profile_id",
    "language_code",
    "script_code",
    "reading_direction",
    "text_modality",
    "writing_style",
    "title",
    "author",
    "date_or_period",
    "archive_or_publisher",
    "catalog_id",
    "work_type",
    "stream",
    "region_id",
    "region_class",
    "reading_order",
    "coordinate_frame",
    "bbox_x_min",
    "bbox_y_min",
    "bbox_x_max",
    "bbox_y_max",
    "polygon_json",
    "confidence",
    "review_status",
    "access_control_policy",
    "redacted_for_privacy",
    "matched_field",
    "match_spans_raw_json",
    "highlighted_text_raw",
    "initial_ocr_text_raw",
    "text_raw",
    "text_normalized",
    "text_search_strict",
    "text_search_broad",
)


def _bundle_rows(bundle: DocumentOCRBundle) -> list[dict[str, Any]]:
    doc = bundle.document
    prov = bundle.provenance
    rows: list[dict[str, Any]] = []
    for page in sorted(bundle.pages, key=lambda p: (p.page_index, p.page_id)):
        ordered_lines = sorted(
            page.lines,
            key=lambda ln: (STREAM_SORT_RANK.get(ln.stream, 99), ln.reading_order, ln.line_id),
        )
        for ln in ordered_lines:
            bbox = ln.bbox
            rows.append(
                {
                    "document_id": doc.document_id,
                    "source_id": prov.source_id,
                    "page_id": page.page_id,
                    "page_index": page.page_index,
                    "line_id": ln.line_id,
                    "profile_id": doc.profile_id,
                    "language_code": doc.language_code,
                    "script_code": doc.script_code,
                    "reading_direction": doc.reading_direction,
                    "text_modality": doc.text_modality,
                    "writing_style": doc.writing_style,
                    "title": doc.title,
                    "author": doc.author,
                    "date_or_period": doc.date_or_period,
                    "archive_or_publisher": doc.archive_or_publisher,
                    "catalog_id": doc.catalog_id,
                    "work_type": doc.work_type,
                    "stream": ln.stream,
                    "region_id": ln.region_id,
                    "region_class": ln.region_class,
                    "anchor_line_id": ln.anchor_line_id,
                    "reading_order": ln.reading_order,
                    "coordinate_frame": bbox["coordinate_frame"] if bbox else None,
                    "bbox_x_min": bbox["x_min"] if bbox else None,
                    "bbox_y_min": bbox["y_min"] if bbox else None,
                    "bbox_x_max": bbox["x_max"] if bbox else None,
                    "bbox_y_max": bbox["y_max"] if bbox else None,
                    "polygon_json": json.dumps(ln.polygon, ensure_ascii=False) if ln.polygon else None,
                    "confidence": round(float(ln.confidence), 6) if ln.confidence is not None else None,
                    "review_status": ln.review_status,
                    "has_uncertainty": ln.has_uncertainty,
                    "access_control_policy": prov.access_control_policy,
                    "redacted_for_privacy": bundle.redacted_for_privacy,
                    "initial_ocr_text_raw": ln.initial_ocr_text_raw,
                    "text_raw": ln.text_raw,
                    "text_normalized": ln.text_normalized,
                    "text_search_strict": ln.text_search_strict,
                    "text_search_broad": ln.text_search_broad,
                }
            )
    return rows


def _search_rows(response: SearchResponse) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for hit in response.hits:
        bbox = hit.bbox
        rows.append(
            {
                "query": response.query,
                "search_tier": response.search_tier,
                "match_mode": response.match_mode,
                "line_uid": hit.line_uid,
                "document_id": hit.document_id,
                "source_id": hit.source_id,
                "page_id": hit.page_id,
                "page_index": hit.page_index,
                "line_id": hit.line_id,
                "profile_id": hit.profile_id,
                "language_code": hit.language_code,
                "script_code": hit.script_code,
                "reading_direction": hit.reading_direction,
                "text_modality": hit.text_modality,
                "writing_style": hit.writing_style,
                "title": hit.title,
                "author": hit.author,
                "date_or_period": hit.date_or_period,
                "archive_or_publisher": hit.archive_or_publisher,
                "catalog_id": hit.catalog_id,
                "work_type": hit.work_type,
                "stream": hit.stream,
                "region_id": hit.region_id,
                "region_class": hit.region_class,
                "reading_order": hit.reading_order,
                "coordinate_frame": bbox["coordinate_frame"] if bbox else None,
                "bbox_x_min": bbox["x_min"] if bbox else None,
                "bbox_y_min": bbox["y_min"] if bbox else None,
                "bbox_x_max": bbox["x_max"] if bbox else None,
                "bbox_y_max": bbox["y_max"] if bbox else None,
                "polygon_json": json.dumps(hit.polygon, ensure_ascii=False) if hit.polygon else None,
                "confidence": round(float(hit.confidence), 6) if hit.confidence is not None else None,
                "review_status": hit.review_status,
                "access_control_policy": hit.access_control_policy,
                "redacted_for_privacy": hit.redacted_for_privacy,
                "matched_field": hit.matched_field,
                "match_spans_raw_json": json.dumps(
                    [sp.to_dict() for sp in hit.match_spans_raw], ensure_ascii=False
                ),
                "highlighted_text_raw": hit.highlighted_text_raw,
                "initial_ocr_text_raw": hit.initial_ocr_text_raw,
                "text_raw": hit.text_raw,
                "text_normalized": hit.text_normalized,
                "text_search_strict": hit.text_search_strict,
                "text_search_broad": hit.text_search_broad,
            }
        )
    return rows


def _render_csv(columns: tuple[str, ...], rows: list[dict[str, Any]], output_path: str | Path | None) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ("" if row[k] is None else row[k]) for k in columns})
    rendered = buf.getvalue()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
    return rendered


def _render_jsonl(rows: list[dict[str, Any]], output_path: str | Path | None) -> str:
    rendered = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
    return rendered


def export_bundle_to_csv(
    bundle: DocumentOCRBundle,
    output_path: str | Path | None = None,
    *,
    redact_non_public: bool = True,
) -> str:
    """Export line-level bundle data as UTF-8 CSV."""
    effective = redact_document_bundle(bundle) if redact_non_public else bundle
    return _render_csv(BUNDLE_TABULAR_COLUMNS, _bundle_rows(effective), output_path)


def export_bundle_to_jsonl(
    bundle: DocumentOCRBundle,
    output_path: str | Path | None = None,
    *,
    redact_non_public: bool = True,
) -> str:
    """Export line-level bundle data as UTF-8 JSONL."""
    effective = redact_document_bundle(bundle) if redact_non_public else bundle
    return _render_jsonl(_bundle_rows(effective), output_path)


def export_search_results_to_csv(
    response: SearchResponse,
    output_path: str | Path | None = None,
    *,
    redact_non_public: bool = True,
) -> str:
    """Export search hits as UTF-8 CSV."""
    effective = redact_search_response(response) if redact_non_public else response
    return _render_csv(SEARCH_TABULAR_COLUMNS, _search_rows(effective), output_path)


def export_search_results_to_jsonl(
    response: SearchResponse,
    output_path: str | Path | None = None,
    *,
    redact_non_public: bool = True,
) -> str:
    """Export search hits as UTF-8 JSONL."""
    effective = redact_search_response(response) if redact_non_public else response
    return _render_jsonl(_search_rows(effective), output_path)


def load_csv_rows(path: str | Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV export back into ordered row dictionaries."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_jsonl_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL export back into parsed dictionaries."""
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]
