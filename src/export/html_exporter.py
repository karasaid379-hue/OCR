"""Standalone offline HTML5 side-by-side reader and search inspector (Phase P12)."""

from __future__ import annotations

from collections.abc import Sequence
import html
import os
from pathlib import Path

from src.search.governance import redact_document_bundle, redact_search_response
from src.search.models import STREAM_SORT_RANK, BundlePageRecord, DocumentOCRBundle, SearchResponse
from src.search.normalization import MappedSpan

_STREAM_COLORS: dict[str, str] = {
    "primary": "#2563eb",
    "footnote": "#0d9488",
    "marginalia": "#d97706",
    "non_text": "#64748b",
}

# CRITICAL: HarfBuzz RTL letter shaping breaks if <mark> introduces horizontal padding, margin,
# borders, border-radius, or inline-block layout. Use ONLY background-color and color: inherit.
_COMMON_CSS: str = """
body {
  font-family: 'Segoe UI', Tahoma, Arial, sans-serif;
  margin: 24px;
  background: #f8fafc;
  color: #0f172a;
  line-height: 1.5;
}
h1, h2, h3 { margin: 0 0 10px 0; }
.meta-card, .banner, .page-card, .hit-card {
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  padding: 14px 16px;
  margin-bottom: 14px;
}
.banner {
  background: #fffbeb;
  border-color: #f59e0b;
  color: #78350f;
  font-size: 0.9rem;
}
.meta-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 8px 14px;
  font-size: 0.88rem;
}
.badge {
  display: inline-block;
  padding: 2px 7px;
  border-radius: 4px;
  font-size: 0.78rem;
  font-weight: 600;
  background: #e2e8f0;
  color: #1e293b;
  margin-right: 6px;
}
.stream-primary { background: #dbeafe; color: #1e40af; }
.stream-footnote { background: #ccfbf1; color: #115e59; }
.stream-marginalia { background: #fef3c7; color: #92400e; }
.stream-non_text { background: #f1f5f9; color: #475569; }
.split-grid {
  display: grid;
  grid-template-columns: minmax(260px, 42%) 1fr;
  gap: 16px;
  align-items: start;
}
.visual-pane {
  border: 1px solid #e2e8f0;
  border-radius: 6px;
  padding: 8px;
  background: #f1f5f9;
}
.visual-pane svg {
  width: 100%;
  height: auto;
  display: block;
  background: #ffffff;
  border: 1px solid #cbd5e1;
}
.line-card {
  border: 1px solid #e2e8f0;
  border-radius: 6px;
  padding: 10px 12px;
  margin-bottom: 10px;
  background: #ffffff;
}
.line-header {
  font-size: 0.8rem;
  color: #475569;
  margin-bottom: 6px;
  direction: ltr;
  text-align: left;
}
.tier-row {
  display: grid;
  grid-template-columns: 120px 1fr;
  gap: 8px;
  margin: 4px 0;
  align-items: baseline;
}
.tier-lbl {
  font-size: 0.78rem;
  color: #64748b;
  direction: ltr;
  text-align: left;
}
.text-rtl {
  font-family: 'Times New Roman', 'Traditional Arabic', Tahoma, Arial, sans-serif;
  font-size: 1.25rem;
  direction: rtl;
  unicode-bidi: isolate;
  text-align: right;
  display: block;
}
.text-ltr {
  font-family: 'Segoe UI', Georgia, sans-serif;
  font-size: 1.05rem;
  direction: ltr;
  unicode-bidi: isolate;
  text-align: left;
  display: block;
}
.secondary-text {
  font-size: 0.96rem;
  color: #334155;
}
mark.miras-hit {
  background-color: #fde68a;
  color: inherit;
  padding: 0;
  margin: 0;
  border: 0;
}
.notice {
  font-size: 0.82rem;
  color: #475569;
}
@media (max-width: 900px) {
  .split-grid { grid-template-columns: 1fr; }
}
"""


def render_highlighted_html(text_raw: str, spans: Sequence[MappedSpan]) -> str:
    """Wrap logical-order spans in HarfBuzz-safe ``<mark class=\"miras-hit\">`` tags."""
    if not spans:
        return html.escape(text_raw, quote=False)
    ordered = sorted(spans, key=lambda sp: (sp.start, sp.end))
    parts: list[str] = []
    cursor = 0
    for sp in ordered:
        if sp.start < cursor:
            continue
        parts.append(html.escape(text_raw[cursor : sp.start], quote=False))
        parts.append(f'<mark class="miras-hit">{html.escape(text_raw[sp.start : sp.end], quote=False)}</mark>')
        cursor = sp.end
    parts.append(html.escape(text_raw[cursor:], quote=False))
    return "".join(parts)


def _resolve_svg_image_href(page: BundlePageRecord, output_path: str | Path | None) -> str | None:
    if not page.page_image_path or page.page_image_path.startswith("[REDACTED"):
        return None
    img_path = Path(page.page_image_path)
    if not img_path.exists():
        return None
    if output_path is not None:
        try:
            rel = os.path.relpath(img_path.resolve(), Path(output_path).resolve().parent)
            return rel.replace("\\", "/")
        except ValueError:
            pass
    return img_path.resolve().as_uri()


def _infer_canvas_dims(page: BundlePageRecord) -> tuple[int, int]:
    w = page.width or 100
    h = page.height or 100
    for ln in page.lines:
        if ln.bbox:
            w = max(w, int(ln.bbox["x_max"]) + 20)
            h = max(h, int(ln.bbox["y_max"]) + 20)
    return max(w, 1), max(h, 1)


def _render_page_svg(page: BundlePageRecord, output_path: str | Path | None) -> str:
    cw, ch = _infer_canvas_dims(page)
    href = _resolve_svg_image_href(page, output_path)
    img_el = (
        f'<image href="{html.escape(href)}" x="0" y="0" width="{cw}" height="{ch}" />'
        if href
        else f'<rect x="0" y="0" width="{cw}" height="{ch}" fill="#ffffff" />'
    )
    overlays: list[str] = []
    for ln in page.lines:
        color = _STREAM_COLORS.get(ln.stream, "#2563eb")
        if ln.polygon and ln.polygon.get("points"):
            pts = " ".join(f"{pt[0]:.1f},{pt[1]:.1f}" for pt in ln.polygon["points"])
            overlays.append(
                f'<polygon points="{pts}" fill="none" stroke="{color}" stroke-width="2" />'
            )
        elif ln.bbox:
            bx0 = ln.bbox["x_min"]
            by0 = ln.bbox["y_min"]
            bw = ln.bbox["x_max"] - bx0
            bh = ln.bbox["y_max"] - by0
            overlays.append(
                f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" '
                f'fill="none" stroke="{color}" stroke-width="2" />'
            )
    return (
        f'<svg viewBox="0 0 {cw} {ch}" role="img" aria-label="Page {html.escape(page.page_id)} layout">'
        f"{img_el}{''.join(overlays)}</svg>"
    )


def export_bundle_to_html(
    bundle: DocumentOCRBundle,
    output_path: str | Path | None = None,
    *,
    redact_non_public: bool = True,
    title: str | None = None,
) -> str:
    """Export a standalone offline HTML5 side-by-side reader preserving LTR/RTL logical order."""
    effective = redact_document_bundle(bundle) if redact_non_public else bundle
    doc = effective.document
    prov = effective.provenance
    rec_meta = effective.recognition_metadata

    page_title = title or f"MIRAS OCR Reader — {doc.document_id} ({doc.profile_id})"
    dir_cls = "text-rtl" if doc.reading_direction == "rtl" else "text-ltr"
    lang_attr = html.escape(doc.language_code)

    banners_html = "".join(
        f'<div class="banner">{html.escape(b)}</div>' for b in effective.banners
    )

    pages_html: list[str] = []
    for page in sorted(effective.pages, key=lambda p: (p.page_index, p.page_id)):
        svg_html = _render_page_svg(page, output_path)
        ordered_lines = sorted(
            page.lines,
            key=lambda ln: (STREAM_SORT_RANK.get(ln.stream, 99), ln.reading_order, ln.line_id),
        )
        lines_cards: list[str] = []
        for ln in ordered_lines:
            bbox_txt = (
                f"[{ln.bbox['x_min']}, {ln.bbox['y_min']}, {ln.bbox['x_max']}, {ln.bbox['y_max']}]"
                if ln.bbox
                else "none"
            )
            conf_txt = f"{ln.confidence:.4f} (uncalibrated)" if ln.confidence is not None else "n/a"
            reg_cls_badge = (
                f'<span class="badge">{html.escape(ln.region_class)}</span>'
                if ln.region_class
                else ""
            )
            init_row = ""
            if ln.initial_ocr_text_raw is not None and ln.initial_ocr_text_raw != ln.text_raw:
                init_row = (
                    '<div class="tier-row"><span class="tier-lbl">initial_ocr:</span>'
                    f'<bdi dir="{doc.reading_direction}" lang="{lang_attr}" class="{dir_cls} secondary-text">'
                    f"{html.escape(ln.initial_ocr_text_raw)}</bdi></div>"
                )

            lines_cards.append(
                '<article class="line-card">'
                '<div class="line-header">'
                f'<span class="badge stream-{html.escape(ln.stream)}">{html.escape(ln.stream)}</span>'
                f"{reg_cls_badge}"
                f"<strong>{html.escape(ln.line_id)}</strong> | order={ln.reading_order} "
                f"| bbox={html.escape(bbox_txt)} | conf={html.escape(conf_txt)} "
                f"| status={html.escape(ln.review_status)}"
                "</div>"
                '<div class="tier-row"><span class="tier-lbl">text_raw:</span>'
                f'<bdi dir="{doc.reading_direction}" lang="{lang_attr}" class="{dir_cls}">'
                f"{html.escape(ln.text_raw)}</bdi></div>"
                f"{init_row}"
                '<div class="tier-row"><span class="tier-lbl">normalized:</span>'
                f'<bdi dir="{doc.reading_direction}" lang="{lang_attr}" class="{dir_cls} secondary-text">'
                f"{html.escape(ln.text_normalized)}</bdi></div>"
                '<div class="tier-row"><span class="tier-lbl">search_strict:</span>'
                f'<bdi dir="{doc.reading_direction}" lang="{lang_attr}" class="{dir_cls} secondary-text">'
                f"{html.escape(ln.text_search_strict)}</bdi></div>"
                '<div class="tier-row"><span class="tier-lbl">search_broad:</span>'
                f'<bdi dir="{doc.reading_direction}" lang="{lang_attr}" class="{dir_cls} secondary-text">'
                f"{html.escape(ln.text_search_broad)}</bdi></div>"
                "</article>"
            )

        pages_html.append(
            '<section class="page-card">'
            f"<h2>Page {page.page_index + 1}: {html.escape(page.page_id)} "
            f"(mode={html.escape(page.source_mode)}, dir={html.escape(doc.reading_direction)})</h2>"
            '<div class="split-grid">'
            f'<div class="visual-pane">{svg_html}</div>'
            f'<div class="text-pane" dir="{doc.reading_direction}">{"".join(lines_cards)}</div>'
            "</div></section>"
        )

    doc_html = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
        f"  <title>{html.escape(page_title)}</title>\n"
        f"  <style>{_COMMON_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        f"  <h1>{html.escape(page_title)}</h1>\n"
        f"  {banners_html}\n"
        '  <section class="meta-card"><div class="meta-grid">\n'
        f"    <div><strong>Document:</strong> {html.escape(doc.document_id)}</div>\n"
        f"    <div><strong>Source:</strong> {html.escape(prov.source_id)} ({html.escape(prov.license_status)})</div>\n"
        f"    <div><strong>Profile:</strong> {html.escape(doc.profile_id)} [{html.escape(doc.language_code)}/{html.escape(doc.script_code)}, {html.escape(doc.reading_direction)}]</div>\n"
        f"    <div><strong>Title:</strong> {html.escape(doc.title or '-')}</div>\n"
        f"    <div><strong>Author:</strong> {html.escape(doc.author or '-')}</div>\n"
        f"    <div><strong>Date/Period:</strong> {html.escape(doc.date_or_period or '-')}</div>\n"
        f"    <div><strong>Archive/Catalog:</strong> {html.escape(doc.archive_or_publisher or '-')} / {html.escape(doc.catalog_id or '-')}</div>\n"
        f"    <div><strong>Model/Charset:</strong> {html.escape(rec_meta.model_version or '-')} / {html.escape(rec_meta.charset_version or '-')}</div>\n"
        "  </div>"
        '  <p class="notice">Note: OCR/HTR outputs and uncalibrated confidence scores are assistive records; diplomatic <code>text_raw</code> is preserved verbatim.</p>'
        "  </section>\n"
        f"  {''.join(pages_html)}\n"
        "</body>\n"
        "</html>\n"
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(doc_html, encoding="utf-8")
    return doc_html


def export_search_results_to_html(
    response: SearchResponse,
    output_path: str | Path | None = None,
    *,
    redact_non_public: bool = True,
    title: str | None = None,
) -> str:
    """Export search hits as an inspectable offline UTF-8 HTML5 page with HarfBuzz-safe highlights."""
    effective = redact_search_response(response) if redact_non_public else response
    page_title = title or f"MIRAS OCR Search Results — {effective.query}"
    banners_html = "".join(f'<div class="banner">{html.escape(b)}</div>' for b in effective.banners)

    hits_html: list[str] = []
    for hit in effective.hits:
        dir_cls = "text-rtl" if hit.reading_direction == "rtl" else "text-ltr"
        lang_attr = html.escape(hit.language_code)
        bbox_txt = (
            f"[{hit.bbox['x_min']}, {hit.bbox['y_min']}, {hit.bbox['x_max']}, {hit.bbox['y_max']}]"
            if hit.bbox
            else "none"
        )
        hl_html = (
            html.escape(hit.text_raw)
            if hit.redacted_for_privacy
            else render_highlighted_html(hit.text_raw, hit.match_spans_raw)
        )
        reg_cls = (
            f'<span class="badge">{html.escape(hit.region_class)}</span>' if hit.region_class else ""
        )
        hits_html.append(
            '<article class="hit-card">'
            '<div class="line-header">'
            f'<span class="badge">{html.escape(hit.profile_id)}</span>'
            f'<span class="badge stream-{html.escape(hit.stream)}">{html.escape(hit.stream)}</span>'
            f"{reg_cls}"
            f"<strong>{html.escape(hit.document_id)}</strong> / {html.escape(hit.page_id)} / {html.escape(hit.line_id)} "
            f"| order={hit.reading_order} | bbox={html.escape(bbox_txt)} | source={html.escape(hit.source_id)}"
            "</div>"
            '<div class="tier-row"><span class="tier-lbl">matched raw:</span>'
            f'<bdi dir="{hit.reading_direction}" lang="{lang_attr}" class="{dir_cls}">{hl_html}</bdi></div>'
            '<div class="tier-row"><span class="tier-lbl">normalized:</span>'
            f'<bdi dir="{hit.reading_direction}" lang="{lang_attr}" class="{dir_cls} secondary-text">'
            f"{html.escape(hit.text_normalized)}</bdi></div>"
            '<div class="tier-row"><span class="tier-lbl">matched_field:</span>'
            f"<span><code>{html.escape(hit.matched_field)}</code> (title={html.escape(hit.title or '-')})</span></div>"
            "</article>"
        )

    body_hits = "".join(hits_html) if hits_html else "<p>No matching lines found.</p>"
    rendered = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
        f"  <title>{html.escape(page_title)}</title>\n"
        f"  <style>{_COMMON_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        f"  <h1>{html.escape(page_title)}</h1>\n"
        f"  {banners_html}\n"
        '  <section class="meta-card">'
        f"    <div><strong>Query:</strong> <code>{html.escape(effective.query)}</code> | "
        f"<strong>Tier:</strong> {html.escape(effective.search_tier)} | "
        f"<strong>Mode:</strong> {html.escape(effective.match_mode)} | "
        f"<strong>Total Hits:</strong> {effective.total_hits}</div>"
        "  </section>\n"
        f"  {body_hits}\n"
        "</body>\n"
        "</html>\n"
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
    return rendered
