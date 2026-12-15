"""Diplomatic vs. normalized plain-text exporter separating reading streams (Phase P12)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from src.export.exceptions import ExportError
from src.search.governance import redact_document_bundle
from src.search.models import BUNDLED_STREAM_ORDER, DocumentOCRBundle

TextExportTier = Literal["diplomatic", "normalized"]


def export_bundle_to_txt(
    bundle: DocumentOCRBundle,
    output_path: str | Path | None = None,
    *,
    text_tier: TextExportTier = "diplomatic",
    include_streams: tuple[str, ...] | None = None,
    exclude_streams: tuple[str, ...] | None = None,
    redact_non_public: bool = True,
) -> str:
    """Export diplomatic (``text_raw``) or normalized (``text_normalized``) UTF-8 text.

    Preserves logical Unicode LTR/RTL reading order without ever reversing RTL strings,
    and keeps ``primary``, ``footnote``, ``marginalia``, and ``non_text`` streams separated.
    """
    if text_tier not in ("diplomatic", "normalized"):
        raise ExportError(f"Invalid text_tier {text_tier!r}; expected 'diplomatic' or 'normalized'.")

    effective = redact_document_bundle(bundle) if redact_non_public else bundle
    doc = effective.document
    prov = effective.provenance

    allowed_streams = list(BUNDLED_STREAM_ORDER)
    if include_streams:
        allowed_streams = [s for s in allowed_streams if s in include_streams]
    if exclude_streams:
        allowed_streams = [s for s in allowed_streams if s not in exclude_streams]

    lines_out: list[str] = [
        f"# MIRAS OCR {text_tier.upper()} TXT EXPORT ({effective.schema_version})",
        f"# document_id: {doc.document_id} | source_id: {prov.source_id} | profile_id: {doc.profile_id}",
        f"# language: {doc.language_code} | script: {doc.script_code} | reading_direction: {doc.reading_direction} | modality: {doc.text_modality}",
        f"# title: {doc.title or '-'} | author: {doc.author or '-'} | date: {doc.date_or_period or '-'} | catalog_id: {doc.catalog_id or '-'}",
        f"# text_tier: {text_tier} ({'text_raw' if text_tier == 'diplomatic' else 'text_normalized'})",
    ]
    for banner in effective.banners:
        lines_out.append(f"# WARNING: {banner}")
    lines_out.append("")

    for page in sorted(effective.pages, key=lambda p: (p.page_index, p.page_id)):
        lines_out.append(
            f"=== PAGE {page.page_index + 1} ({page.page_id}) [dir={doc.reading_direction}, mode={page.source_mode}] ==="
        )
        for stream_name in allowed_streams:
            stream_lines = sorted(
                (ln for ln in page.lines if ln.stream == stream_name),
                key=lambda ln: (ln.reading_order, ln.line_id),
            )
            if not stream_lines:
                continue
            lines_out.append(f"[STREAM: {stream_name}]")
            for ln in stream_lines:
                text_val = ln.text_raw if text_tier == "diplomatic" else ln.text_normalized
                lines_out.append(text_val)
            lines_out.append("")
        lines_out.append("")

    rendered = "\n".join(lines_out).rstrip() + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
    return rendered
