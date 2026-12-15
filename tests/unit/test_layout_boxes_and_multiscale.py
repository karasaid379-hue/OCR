"""Unit tests for closed boxes, dashed borders, mixed display/body scales, U-waves, and 2D QR/connectors."""

from __future__ import annotations

import numpy as np

from src.image_processing.synthetic import _draw_latin_glyph, _draw_rect
from src.layout_analysis import (
    BoundingBox,
    ComponentRole,
    CoordinateFrame,
    LayoutConfig,
    ReadingDirection,
    RegionClass,
    StreamKind,
    classify_components,
    extract_connected_components,
    segment_page_layout,
)


def _draw_synthetic_text_line(
    canvas: np.ndarray,
    *,
    x_start: int,
    y_top: int,
    num_chars: int = 8,
    glyph_scale: int = 1,
    ink: int = 15,
) -> BoundingBox:
    """Draw a clean horizontal sequence of distinct Latin-like glyphs at ``glyph_scale``."""
    x = x_start
    for idx in range(num_chars):
        if glyph_scale == 1:
            adv = _draw_latin_glyph(canvas, y_top, x, idx, ink)
        else:
            patch = np.full((18, 16), 250, dtype=np.uint8)
            adv_raw = _draw_latin_glyph(patch, 1, 1, idx, ink)
            is_ink = patch < 128
            up = np.repeat(np.repeat(is_ink, glyph_scale, axis=0), glyph_scale, axis=1)
            uh, uw = up.shape
            y1 = min(canvas.shape[0], y_top + uh)
            x1 = min(canvas.shape[1], x + uw)
            canvas[y_top:y1, x:x1] = np.where(up[: y1 - y_top, : x1 - x], ink, canvas[y_top:y1, x:x1])
            adv = adv_raw * glyph_scale
        x += adv + 2 * glyph_scale
    return BoundingBox(
        x_min=x_start,
        y_min=y_top,
        x_max=min(canvas.shape[1], x),
        y_max=min(canvas.shape[0], y_top + 16 * glyph_scale),
        coordinate_frame=CoordinateFrame.ORIGINAL_PAGE,
    )


def test_closed_solid_diagram_boxes_extract_interior_lines_ltr_and_rtl() -> None:
    w, h = 920, 420
    canvas = np.full((h, w), 250, dtype=np.uint8)
    _draw_synthetic_text_line(canvas, x_start=40, y_top=40, num_chars=16)

    box_xs = [(40, 290), (330, 580), (620, 870)]
    for bx0, bx1 in box_xs:
        by0, by1 = 160, 360
        _draw_rect(canvas, by0, bx0, by0 + 3, bx1, 20)
        _draw_rect(canvas, by1 - 3, bx0, by1, bx1, 20)
        _draw_rect(canvas, by0, bx0, by1, bx0 + 3, 20)
        _draw_rect(canvas, by0, bx1 - 3, by1, bx1, 20)
        for row_y in (190, 240, 290):
            _draw_synthetic_text_line(canvas, x_start=bx0 + 24, y_top=row_y, num_chars=9)

    res_ltr = segment_page_layout(
        canvas,
        LayoutConfig(reading_direction=ReadingDirection.LTR, enable_deskew=False),
    )
    primary_ltr = [ln for ln in res_ltr.lines if ln.stream == StreamKind.PRIMARY]
    assert len(primary_ltr) == 10  # 1 intro line + 3*3 inside boxes
    boxed_ltr = [ln for ln in primary_ltr if ln.core_ink_bbox.y_min >= 180]
    assert len(boxed_ltr) == 9
    assert [ln.core_ink_bbox.x_min for ln in boxed_ltr[:3]] == [64, 64, 64]
    assert [ln.core_ink_bbox.x_min for ln in boxed_ltr[3:6]] == [354, 354, 354]
    assert [ln.core_ink_bbox.x_min for ln in boxed_ltr[6:9]] == [644, 644, 644]

    res_rtl = segment_page_layout(
        canvas,
        LayoutConfig(reading_direction=ReadingDirection.RTL, enable_deskew=False),
    )
    boxed_rtl = [ln for ln in res_rtl.lines if ln.stream == StreamKind.PRIMARY and ln.core_ink_bbox.y_min >= 180]
    assert len(boxed_rtl) == 9
    assert [ln.core_ink_bbox.x_min for ln in boxed_rtl[:3]] == [644, 644, 644]
    assert [ln.core_ink_bbox.x_min for ln in boxed_rtl[3:6]] == [354, 354, 354]
    assert [ln.core_ink_bbox.x_min for ln in boxed_rtl[6:9]] == [64, 64, 64]


def test_dashed_box_borders_classified_as_separator_not_text_lines() -> None:
    w, h = 520, 320
    canvas = np.full((h, w), 250, dtype=np.uint8)
    _draw_synthetic_text_line(canvas, x_start=40, y_top=30, num_chars=14)

    # Dashed rounded-style box (horizontal & vertical dashes surrounding 3 interior lines)
    bx0, by0, bx1, by1 = 40, 100, 440, 270
    for x in range(bx0 + 12, bx1 - 12, 22):
        _draw_rect(canvas, by0, x, by0 + 3, x + 12, 20)
        _draw_rect(canvas, by1 - 3, x, by1, x + 12, 20)
    # Corner ticks
    _draw_rect(canvas, by0 + 1, bx0, by0 + 6, bx0 + 5, 20)
    _draw_rect(canvas, by0 + 1, bx1 - 5, by0 + 6, bx1, 20)
    for y in range(by0 + 16, by1 - 16, 22):
        _draw_rect(canvas, y, bx0, y + 12, bx0 + 3, 20)
        _draw_rect(canvas, y, bx1 - 3, y + 12, bx1, 20)

    for row_y in (128, 174, 220):
        _draw_synthetic_text_line(canvas, x_start=bx0 + 26, y_top=row_y, num_chars=12)

    fg = canvas < 150
    _, raw = extract_connected_components(fg, connectivity=8)
    cfg = LayoutConfig(enable_deskew=False)
    classified, _ = classify_components(raw, fg, fg.shape, cfg)
    sep_count = sum(1 for c in classified if c.role == ComponentRole.SEPARATOR)
    assert sep_count >= 25

    res = segment_page_layout(canvas, cfg)
    assert len(res.lines) == 4  # 1 intro + 3 interior lines; 0 dashed-border lines


def test_giant_title_dots_reattached_and_body_scale_preserved() -> None:
    w, h = 1100, 560
    canvas = np.full((h, w), 250, dtype=np.uint8)
    # Giant scaled headline (scale=8 -> ~128px height) with two 20x20 detached İ dots above glyphs
    _draw_synthetic_text_line(canvas, x_start=80, y_top=80, num_chars=8, glyph_scale=8)
    _draw_rect(canvas, 34, 240, 54, 260, 15)  # İ dot 1 above tall glyph
    _draw_rect(canvas, 34, 620, 54, 640, 15)  # İ dot 2 above tall glyph

    # Normal small/medium body paragraph below (24px scale)
    for row_y in (290, 345, 400, 455):
        _draw_synthetic_text_line(canvas, x_start=120, y_top=row_y, num_chars=24, glyph_scale=1)

    cfg = LayoutConfig(enable_deskew=False)
    res = segment_page_layout(canvas, cfg)
    assert res.component_summary.median_body_height_px < 60.0
    assert len(res.lines) == 5  # 1 giant headline line (with dots included!) + 4 body lines
    title_line = res.lines[0]
    assert title_line.core_ink_bbox.y_min <= 34  # dots merged into headline core_ink_bbox


def test_u_shaped_bottom_wave_does_not_absorb_centered_footer_lines() -> None:
    w, h = 900, 620
    canvas = np.full((h, w), 250, dtype=np.uint8)
    _draw_synthetic_text_line(canvas, x_start=180, y_top=60, num_chars=18)
    _draw_synthetic_text_line(canvas, x_start=180, y_top=120, num_chars=18)

    # U-shaped bottom decorative ribbon spanning whole width at bottom corners while open in center
    for i in range(420):
        y_top = 420 + (i * 199) // 420
        _draw_rect(canvas, y_top, i, 620, i + 2, 20)
        _draw_rect(canvas, y_top, w - 1 - i, 620, w - i, 20)
    _draw_rect(canvas, 580, 0, 620, w, 20)

    # Three centered small footer lines inside the white open valley of the U-wave
    for fy in (430, 480, 530):
        _draw_synthetic_text_line(canvas, x_start=340, y_top=fy, num_chars=10)

    res = segment_page_layout(canvas, LayoutConfig(enable_deskew=False))
    primary_lines = [ln for ln in res.lines if ln.stream == StreamKind.PRIMARY]
    assert len(primary_lines) == 5
    footer_lines = [ln for ln in primary_lines if ln.core_ink_bbox.y_min >= 420]
    assert len(footer_lines) == 3
    assert any(r.region_class == RegionClass.IMAGE for r in res.regions)


def test_qr_cluster_edge_frame_and_isolated_connector_rejected() -> None:
    w, h = 800, 480
    canvas = np.full((h, w), 250, dtype=np.uint8)
    # Two clean text lines on left
    _draw_synthetic_text_line(canvas, x_start=60, y_top=60, num_chars=16)
    _draw_synthetic_text_line(canvas, x_start=60, y_top=110, num_chars=16)

    # Left vertical edge frame bar touching x=0
    _draw_rect(canvas, 140, 0, 420, 12, 20)

    # Isolated horizontal connector arrow (`height=5 <= 0.62*16`, `aspect >= 2`) between wide spaces
    _draw_rect(canvas, 280, 380, 285, 412, 20)

    # Dense 2D QR-style matrix (touching/adjacent dark modules + corner finder ring)
    qr_x0, qr_y0 = 600, 40
    for r in range(11):
        for c in range(11):
            if (r * 7 + c * 5) % 2 == 0:
                _draw_rect(canvas, qr_y0 + r * 10, qr_x0 + c * 10, qr_y0 + r * 10 + 9, qr_x0 + c * 10 + 9, 20)

    res = segment_page_layout(canvas, LayoutConfig(enable_deskew=False))
    primary_lines = [ln for ln in res.lines if ln.stream == StreamKind.PRIMARY]
    assert len(primary_lines) == 2
    assert any(r.region_class == RegionClass.IMAGE for r in res.regions)
