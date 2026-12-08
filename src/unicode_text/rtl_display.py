"""RTL-aware Arabic HarfBuzz/UAX #9 rendering and HTML display verification tools."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import html
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf

_WINDOWS_FONTS_DIR = Path(r"C:\Windows\Fonts")
_DEFAULT_FONT_CANDIDATES: tuple[str, ...] = (
    "times.ttf",
    "arial.ttf",
    "tahoma.ttf",
    "DUBAI-REGULAR.TTF",
    "segoeui.ttf",
)


@dataclass(frozen=True)
class RenderedGlyphSpan:
    """Physical bounding box of one shaped glyph on the rendered canvas."""

    char: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    font_name: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize glyph span to a JSON-compatible dictionary."""
        return {
            "char": self.char,
            "x_min": round(self.x_min, 2),
            "y_min": round(self.y_min, 2),
            "x_max": round(self.x_max, 2),
            "y_max": round(self.y_max, 2),
            "font_name": self.font_name,
        }


@dataclass(frozen=True)
class RTLRenderInspection:
    """Upright RGB render of logical Arabic text plus physical glyph coordinate order."""

    logical_text: str
    image_rgb: np.ndarray
    font_file: str
    glyphs_visual_ltr: tuple[RenderedGlyphSpan, ...]
    glyphs_visual_rtl: tuple[RenderedGlyphSpan, ...]
    ink_bbox: tuple[int, int, int, int]


def resolve_arabic_font_path(font_file: str = "times.ttf") -> Path:
    """Locate an installed TrueType font with complete Arabic + harakat glyph coverage."""
    candidate = Path(font_file)
    if candidate.is_absolute() and candidate.exists():
        return candidate

    search_names = (font_file, *[f for f in _DEFAULT_FONT_CANDIDATES if f.lower() != font_file.lower()])
    for name in search_names:
        resolved = _WINDOWS_FONTS_DIR / name
        if resolved.exists():
            return resolved
    raise FileNotFoundError(
        f"Could not find {font_file!r} or fallback Arabic TrueType fonts in '{_WINDOWS_FONTS_DIR}'."
    )


def render_rtl_line_with_harfbuzz(
    logical_text: str,
    *,
    font_file: str = "times.ttf",
    font_size_pt: float = 22.0,
    dpi: int = 144,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
    ink_rgb: tuple[int, int, int] = (18, 18, 18),
    pad_x: int = 12,
    pad_y: int = 10,
    max_box_width_pt: float = 1100.0,
    box_height_pt: float = 96.0,
) -> RTLRenderInspection:
    """Render logical UTF-8 Arabic text via PyMuPDF's HarfBuzz + UAX #9 Bidi engine.

    Preserves upright orientation (never mirrors images) and crops tightly around
    all visible ink, including upper/lower dots and stacked harakat.
    """
    if not isinstance(logical_text, str) or not logical_text.strip():
        raise ValueError("logical_text must be a non-empty string with visible characters.")

    font_path = resolve_arabic_font_path(font_file)
    escaped = html.escape(logical_text, quote=False)
    css = (
        f"@font-face {{ font-family: arfont; src: url({font_path.name}); }} "
        f"div.rtl-line {{ font-family: arfont; font-size: {font_size_pt}pt; "
        "direction: rtl; unicode-bidi: embed; color: #000000; white-space: nowrap; "
        "margin: 0; padding: 0; }"
    )
    html_snippet = f'<div class="rtl-line" dir="rtl" lang="ar">{escaped}</div>'

    doc = pymupdf.open()
    try:
        page = doc.new_page(width=max_box_width_pt, height=box_height_pt)
        archive = pymupdf.Archive(str(font_path.parent))
        rect = pymupdf.Rect(8.0, 8.0, max_box_width_pt - 8.0, box_height_pt - 8.0)
        spare_height, scale_applied = page.insert_htmlbox(
            rect,
            html_snippet,
            css=css,
            archive=archive,
        )
        if scale_applied <= 0.0:
            raise RuntimeError(
                f"PyMuPDF insert_htmlbox failed to place Arabic text {logical_text!r} "
                f"(spare_height={spare_height}, scale={scale_applied})."
            )

        spans: list[RenderedGlyphSpan] = []
        raw_dict = page.get_text("rawdict")
        for block in raw_dict.get("blocks", []):
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    fname = str(span.get("font", font_path.name))
                    for ch_info in span.get("chars", []):
                        bx0, by0, bx1, by1 = ch_info["bbox"]
                        spans.append(
                            RenderedGlyphSpan(
                                char=str(ch_info["c"]),
                                x_min=float(bx0),
                                y_min=float(by0),
                                x_max=float(bx1),
                                y_max=float(by1),
                                font_name=fname,
                            )
                        )

        pix = page.get_pixmap(dpi=dpi, alpha=False)
        gray_mask = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )
    finally:
        doc.close()

    # Alpha-blend black-on-white rasterization cleanly onto (bg_rgb, ink_rgb) with zero halo artifacts.
    ink_alpha = np.clip((255.0 - gray_mask.mean(axis=2)) / 255.0, 0.0, 1.0)
    ink_y, ink_x = np.where(ink_alpha > 0.03)
    if ink_x.size == 0 or ink_y.size == 0:
        raise ValueError(f"Rendered image for {logical_text!r} contains no visible ink pixels.")

    x0 = max(0, int(ink_x.min()) - pad_x)
    y0 = max(0, int(ink_y.min()) - pad_y)
    x1 = min(gray_mask.shape[1], int(ink_x.max()) + 1 + pad_x)
    y1 = min(gray_mask.shape[0], int(ink_y.max()) + 1 + pad_y)

    cropped_alpha = ink_alpha[y0:y1, x0:x1, None]
    bg_arr = np.asarray(bg_rgb, dtype=np.float32).reshape(1, 1, 3)
    ink_arr = np.asarray(ink_rgb, dtype=np.float32).reshape(1, 1, 3)
    blended = np.clip(np.rint(bg_arr * (1.0 - cropped_alpha) + ink_arr * cropped_alpha), 0, 255).astype(
        np.uint8
    )

    glyphs_ltr = tuple(sorted(spans, key=lambda s: (s.x_min, s.y_min)))
    glyphs_rtl = tuple(sorted(spans, key=lambda s: (-s.x_max, s.y_min)))
    return RTLRenderInspection(
        logical_text=logical_text,
        image_rgb=np.ascontiguousarray(blended),
        font_file=font_path.name,
        glyphs_visual_ltr=glyphs_ltr,
        glyphs_visual_rtl=glyphs_rtl,
        ink_bbox=(x0, y0, x1, y1),
    )


def render_rtl_html_preview(
    records: Sequence[dict[str, Any]],
    *,
    title: str = "MIRAS OCR RTL Preview (ar_modern_print)",
) -> str:
    """Render an RTL-aware UTF-8 HTML5 inspection page preserving logical Unicode text."""
    rows_html: list[str] = []
    for idx, rec in enumerate(records, start=1):
        line_id = html.escape(str(rec.get("line_id", f"line_{idx:04d}")))
        doc_id = html.escape(str(rec.get("document_id", "")))
        ref_raw = html.escape(str(rec.get("ref_text_raw", "")))
        pred_raw = html.escape(str(rec.get("pred_text_raw", rec.get("text_raw", ""))))
        pred_norm = html.escape(str(rec.get("pred_text_normalized", rec.get("text_normalized", ""))))
        pred_search = html.escape(str(rec.get("pred_text_search", rec.get("text_search", ""))))
        crop_rel = rec.get("crop_rel_path")

        raw_for_cp = str(rec.get("pred_text_raw", rec.get("text_raw", "")))
        cp_seq = " ".join(f"U+{ord(ch):04X}" for ch in raw_for_cp)
        crop_html = (
            f'<div class="crop"><img src="{html.escape(str(crop_rel))}" alt="{line_id}" /></div>'
            if crop_rel
            else ""
        )

        ref_block = (
            f'<div class="row"><span class="lbl">REF raw:</span> '
            f'<bdi dir="rtl" class="ar">{ref_raw}</bdi></div>'
            if ref_raw
            else ""
        )
        rows_html.append(
            "<article class=\"card\">"
            f"<header><strong>{doc_id} / {line_id}</strong></header>"
            f"{crop_html}"
            f"{ref_block}"
            f'<div class="row"><span class="lbl">PRED raw:</span> <bdi dir="rtl" class="ar">{pred_raw}</bdi></div>'
            f'<div class="row"><span class="lbl">PRED norm:</span> <bdi dir="rtl" class="ar">{pred_norm}</bdi></div>'
            f'<div class="row"><span class="lbl">PRED search:</span> <bdi dir="rtl" class="ar">{pred_search}</bdi></div>'
            f'<div class="cp"><code>{html.escape(cp_seq)}</code></div>'
            "</article>"
        )

    body_content = "\n".join(rows_html) if rows_html else "<p>No records provided.</p>"
    return (
        "<!DOCTYPE html>\n"
        '<html lang="ar" dir="rtl">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
        f"  <title>{html.escape(title)}</title>\n"
        "  <style>\n"
        "    body { font-family: 'Segoe UI', Tahoma, Arial, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }\n"
        "    h1 { font-size: 1.35rem; margin-bottom: 16px; }\n"
        "    .card { background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 16px; margin-bottom: 12px; }\n"
        "    .card header { font-size: 0.85rem; color: #475569; margin-bottom: 8px; direction: ltr; text-align: left; }\n"
        "    .row { margin: 4px 0; font-size: 1.05rem; }\n"
        "    .lbl { display: inline-block; min-width: 110px; font-size: 0.85rem; color: #64748b; direction: ltr; }\n"
        "    .ar { font-family: 'Times New Roman', Arial, Tahoma, sans-serif; font-size: 1.25rem; }\n"
        "    .cp { margin-top: 6px; font-size: 0.78rem; color: #475569; direction: ltr; text-align: left; overflow-x: auto; }\n"
        "    .crop img { max-width: 100%; height: auto; border: 1px solid #e2e8f0; margin-bottom: 6px; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        f"  <h1>{html.escape(title)}</h1>\n"
        f"  {body_content}\n"
        "</body>\n"
        "</html>\n"
    )
