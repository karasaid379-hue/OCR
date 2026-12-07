"""Deterministic seeded synthetic document-layout fixtures with ground truth for Phase P03."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.image_processing.deskew import rotate_image
from src.image_processing.models import ImageMode, InterpolationMode, PreprocessingImage
from src.image_processing.synthetic import (
    _draw_arabic_word_with_dots,
    _draw_latin_glyph,
    _draw_rect,
)
from src.layout_analysis.models import (
    BoundingBox,
    CoordinateFrame,
    Polygon,
    ReadingDirection,
    RegionClass,
    StreamKind,
)
from src.layout_analysis.transforms import PageCoordinateTransform


@dataclass(frozen=True)
class GroundTruthRegion:
    """Ground-truth structural region metadata for a synthetic layout page."""

    region_id: str
    region_class: RegionClass
    stream: StreamKind
    order_index: int | None
    bbox: BoundingBox
    polygon: Polygon


@dataclass(frozen=True)
class GroundTruthLine:
    """Ground-truth text line metadata for evaluating segmentation and reading order."""

    line_id: str
    region_id: str
    stream: StreamKind
    order_index: int
    direction: ReadingDirection
    bbox: BoundingBox
    polygon: Polygon


@dataclass(frozen=True)
class SyntheticLayoutFixture:
    """Bundled synthetic document page with ground-truth boxes, dot mask, and order expectations."""

    name: str
    description: str
    reading_direction: ReadingDirection
    page_image: PreprocessingImage
    dot_mask: np.ndarray
    ink_mask: np.ndarray
    gt_regions: tuple[GroundTruthRegion, ...]
    gt_lines: tuple[GroundTruthLine, ...]
    expect_manual_review: bool
    skew_angle_deg: float = 0.0
    metadata: dict[str, Any] | None = None


def _draw_latin_line(
    canvas: np.ndarray,
    dot_mask: np.ndarray,
    *,
    x_start: int,
    x_limit: int,
    top: int,
    ink: int,
    seed_offset: int,
    next_dot_id: int,
    include_turkish_dots: bool = True,
) -> tuple[BoundingBox, int]:
    """Draw a synthetic LTR Latin line with optional Turkish-like dots above glyphs."""
    x = x_start
    g_idx = seed_offset
    dot_id = next_dot_id
    y_min = top
    y_max = top + 16
    x_max = x_start

    while x + 13 <= x_limit:
        adv = _draw_latin_glyph(canvas, top, x, g_idx, ink)
        if include_turkish_dots and g_idx % 3 == 2:
            # 2x2 dot above glyph (like i/İ/ö/ü)
            _draw_rect(canvas, top - 4, x + 4, top - 2, x + 6, ink)
            _draw_rect(dot_mask, top - 4, x + 4, top - 2, x + 6, dot_id)
            dot_id += 1
            y_min = min(y_min, top - 4)
        x_max = x + adv - 2
        x += adv + (5 if g_idx % 4 == 3 else 1)
        g_idx += 1

    bbox = BoundingBox(
        x_min=x_start,
        y_min=y_min,
        x_max=max(x_start + 1, x_max),
        y_max=y_max,
        coordinate_frame=CoordinateFrame.ORIGINAL_PAGE,
    )
    return bbox, dot_id


def _draw_rtl_arabic_line(
    canvas: np.ndarray,
    dot_mask: np.ndarray,
    *,
    x_left_limit: int,
    x_right_start: int,
    baseline_y: int,
    ink: int,
    seed_offset: int,
    next_dot_id: int,
) -> tuple[BoundingBox, int]:
    """Draw a synthetic RTL connected Arabic/Ottoman line with nuqta and harakat marks."""
    rx = x_right_start
    w_idx = seed_offset
    dot_id = next_dot_id
    x_min = x_right_start

    while rx - 26 >= x_left_limit:
        next_rx, dot_id = _draw_arabic_word_with_dots(
            canvas,
            dot_mask,
            baseline_y,
            rx,
            w_idx,
            ink,
            dot_id,
        )
        x_min = min(x_min, rx - 24)
        rx = next_rx
        w_idx += 1

    # Compute exact ink bounds from drawn region band
    y_band0 = max(0, baseline_y - 16)
    y_band1 = min(canvas.shape[0], baseline_y + 12)
    sub_ink = canvas[y_band0:y_band1, x_min:x_right_start] < 200
    ys, xs = np.nonzero(sub_ink)
    if ys.size > 0:
        bbox = BoundingBox(
            x_min=int(x_min + xs.min()),
            y_min=int(y_band0 + ys.min()),
            x_max=int(x_min + xs.max() + 1),
            y_max=int(y_band0 + ys.max() + 1),
            coordinate_frame=CoordinateFrame.ORIGINAL_PAGE,
        )
    else:  # pragma: no cover
        bbox = BoundingBox(
            x_min=x_min,
            y_min=y_band0,
            x_max=x_right_start,
            y_max=y_band1,
            coordinate_frame=CoordinateFrame.ORIGINAL_PAGE,
        )
    return bbox, dot_id


def _build_ltr_single_column_paragraphs() -> SyntheticLayoutFixture:
    w, h = 440, 340
    canvas = np.full((h, w), 248, dtype=np.uint8)
    dot_mask = np.zeros((h, w), dtype=np.int32)
    ink = 18
    dot_id = 1

    # Asymmetric margins (left=56, right=30), 2 paragraphs with vertical gap & left indent
    line_specs = [
        (0, 76, 42),   # Para 1, line 0 (indented)
        (0, 56, 72),
        (0, 56, 102),
        (1, 78, 162),  # Para 2, line 0 (gap + indent)
        (1, 56, 192),
        (1, 56, 222),
    ]
    gt_lines: list[GroundTruthLine] = []
    para_boxes: dict[int, BoundingBox] = {}
    for idx, (p_idx, x0, top) in enumerate(line_specs):
        l_box, dot_id = _draw_latin_line(
            canvas,
            dot_mask,
            x_start=x0,
            x_limit=w - 30,
            top=top,
            ink=ink,
            seed_offset=idx * 3,
            next_dot_id=dot_id,
        )
        gt_lines.append(
            GroundTruthLine(
                line_id=f"gt_line_{idx:04d}",
                region_id=f"gt_para_{p_idx}",
                stream=StreamKind.PRIMARY,
                order_index=idx,
                direction=ReadingDirection.LTR,
                bbox=l_box,
                polygon=l_box.to_polygon(),
            )
        )
        para_boxes[p_idx] = l_box if p_idx not in para_boxes else para_boxes[p_idx].union(l_box)

    gt_regions = tuple(
        GroundTruthRegion(
            region_id=f"gt_para_{p_idx}",
            region_class=RegionClass.PARAGRAPH,
            stream=StreamKind.PRIMARY,
            order_index=p_idx,
            bbox=p_box,
            polygon=p_box.to_polygon(),
        )
        for p_idx, p_box in sorted(para_boxes.items())
    )
    img = PreprocessingImage.from_array(canvas, mode=ImageMode.GRAY, source_file_name="ltr_single_col.png")
    return SyntheticLayoutFixture(
        name="ltr_single_column_paragraphs",
        description="LTR single column with asymmetric margins, Turkish dots, and two paragraphs.",
        reading_direction=ReadingDirection.LTR,
        page_image=img,
        dot_mask=dot_mask,
        ink_mask=(canvas < 200),
        gt_regions=gt_regions,
        gt_lines=tuple(gt_lines),
        expect_manual_review=False,
    )


def _build_rtl_arabic_diacritics_and_specks() -> SyntheticLayoutFixture:
    w, h = 460, 340
    canvas = np.full((h, w), 248, dtype=np.uint8)
    dot_mask = np.zeros((h, w), dtype=np.int32)
    ink = 16
    dot_id = 1

    baselines = [54, 106, 158, 210, 262]
    gt_lines: list[GroundTruthLine] = []
    block_box: BoundingBox | None = None

    for idx, by in enumerate(baselines):
        l_box, dot_id = _draw_rtl_arabic_line(
            canvas,
            dot_mask,
            x_left_limit=52,
            x_right_start=w - 42,
            baseline_y=by,
            ink=ink,
            seed_offset=idx * 2,
            next_dot_id=dot_id,
        )
        gt_lines.append(
            GroundTruthLine(
                line_id=f"gt_line_{idx:04d}",
                region_id="gt_block_0",
                stream=StreamKind.PRIMARY,
                order_index=idx,
                direction=ReadingDirection.RTL,
                bbox=l_box,
                polygon=l_box.to_polygon(),
            )
        )
        block_box = l_box if block_box is None else block_box.union(l_box)

    # Add isolated 1x1 margin specks far away from text (should be classified NOISE_SPECK, not lines)
    for sx, sy in ((10, 18), (16, 175), (w - 12, 295), (220, h - 10)):
        canvas[sy, sx] = ink

    assert block_box is not None
    gt_regions = (
        GroundTruthRegion(
            region_id="gt_block_0",
            region_class=RegionClass.MAIN_TEXT_BLOCK,
            stream=StreamKind.PRIMARY,
            order_index=0,
            bbox=block_box,
            polygon=block_box.to_polygon(),
        ),
    )
    img = PreprocessingImage.from_array(canvas, mode=ImageMode.GRAY, source_file_name="rtl_diacritics.png")
    return SyntheticLayoutFixture(
        name="rtl_arabic_diacritics_and_specks",
        description="RTL Arabic/Ottoman lines with nuqta/harakat marks and isolated 1x1 margin specks.",
        reading_direction=ReadingDirection.RTL,
        page_image=img,
        dot_mask=dot_mask,
        ink_mask=(canvas < 200),
        gt_regions=gt_regions,
        gt_lines=tuple(gt_lines),
        expect_manual_review=False,
    )


def _build_ltr_two_column_header_footnote() -> SyntheticLayoutFixture:
    w, h = 620, 440
    canvas = np.full((h, w), 248, dtype=np.uint8)
    dot_mask = np.zeros((h, w), dtype=np.int32)
    ink = 18
    dot_id = 1

    gt_lines: list[GroundTruthLine] = []
    order = 0

    # Header (top centered-left)
    hdr_box, dot_id = _draw_latin_line(
        canvas, dot_mask, x_start=170, x_limit=450, top=24, ink=ink, seed_offset=1, next_dot_id=dot_id
    )
    gt_lines.append(
        GroundTruthLine(
            line_id=f"gt_line_{order:04d}",
            region_id="gt_header",
            stream=StreamKind.PRIMARY,
            order_index=order,
            direction=ReadingDirection.LTR,
            bbox=hdr_box,
            polygon=hdr_box.to_polygon(),
        )
    )
    order += 1

    # Left column (x: 34..272) -> read BEFORE right column
    left_box: BoundingBox | None = None
    for row_idx, top in enumerate([92, 130, 168, 206, 244]):
        l_box, dot_id = _draw_latin_line(
            canvas, dot_mask, x_start=34, x_limit=272, top=top, ink=ink, seed_offset=10 + row_idx, next_dot_id=dot_id
        )
        gt_lines.append(
            GroundTruthLine(
                line_id=f"gt_line_{order:04d}",
                region_id="gt_col_left",
                stream=StreamKind.PRIMARY,
                order_index=order,
                direction=ReadingDirection.LTR,
                bbox=l_box,
                polygon=l_box.to_polygon(),
            )
        )
        order += 1
        left_box = l_box if left_box is None else left_box.union(l_box)

    # Right column (x: 348..586)
    right_box: BoundingBox | None = None
    for row_idx, top in enumerate([92, 130, 168, 206, 244]):
        l_box, dot_id = _draw_latin_line(
            canvas, dot_mask, x_start=348, x_limit=586, top=top, ink=ink, seed_offset=20 + row_idx, next_dot_id=dot_id
        )
        gt_lines.append(
            GroundTruthLine(
                line_id=f"gt_line_{order:04d}",
                region_id="gt_col_right",
                stream=StreamKind.PRIMARY,
                order_index=order,
                direction=ReadingDirection.LTR,
                bbox=l_box,
                polygon=l_box.to_polygon(),
            )
        )
        order += 1
        right_box = l_box if right_box is None else right_box.union(l_box)

    # Footnote separator rule
    _draw_rect(canvas, 310, 34, 312, 320, ink)

    # Footnote lines below separator
    fn_box: BoundingBox | None = None
    for row_idx, top in enumerate([338, 376]):
        l_box, dot_id = _draw_latin_line(
            canvas, dot_mask, x_start=34, x_limit=420, top=top, ink=ink, seed_offset=30 + row_idx, next_dot_id=dot_id
        )
        gt_lines.append(
            GroundTruthLine(
                line_id=f"gt_line_{order:04d}",
                region_id="gt_footnote",
                stream=StreamKind.FOOTNOTE,
                order_index=order,
                direction=ReadingDirection.LTR,
                bbox=l_box,
                polygon=l_box.to_polygon(),
            )
        )
        order += 1
        fn_box = l_box if fn_box is None else fn_box.union(l_box)

    assert left_box is not None and right_box is not None and fn_box is not None
    gt_regions = (
        GroundTruthRegion("gt_header", RegionClass.HEADER, StreamKind.PRIMARY, 0, hdr_box, hdr_box.to_polygon()),
        GroundTruthRegion("gt_col_left", RegionClass.COLUMN, StreamKind.PRIMARY, 1, left_box, left_box.to_polygon()),
        GroundTruthRegion("gt_col_right", RegionClass.COLUMN, StreamKind.PRIMARY, 2, right_box, right_box.to_polygon()),
        GroundTruthRegion("gt_footnote", RegionClass.FOOTNOTE, StreamKind.FOOTNOTE, 3, fn_box, fn_box.to_polygon()),
    )
    img = PreprocessingImage.from_array(canvas, mode=ImageMode.GRAY, source_file_name="ltr_two_col.png")
    return SyntheticLayoutFixture(
        name="ltr_two_column_header_footnote",
        description="LTR two-column layout with top header, footnote separator rule, and bottom footnote.",
        reading_direction=ReadingDirection.LTR,
        page_image=img,
        dot_mask=dot_mask,
        ink_mask=(canvas < 200),
        gt_regions=gt_regions,
        gt_lines=tuple(gt_lines),
        expect_manual_review=False,
    )


def _build_rtl_two_column_header() -> SyntheticLayoutFixture:
    w, h = 640, 400
    canvas = np.full((h, w), 248, dtype=np.uint8)
    dot_mask = np.zeros((h, w), dtype=np.int32)
    ink = 16
    dot_id = 1

    gt_lines: list[GroundTruthLine] = []
    order = 0

    # Top header
    hdr_box, dot_id = _draw_rtl_arabic_line(
        canvas, dot_mask, x_left_limit=190, x_right_start=450, baseline_y=36, ink=ink, seed_offset=0, next_dot_id=dot_id
    )
    gt_lines.append(
        GroundTruthLine(
            line_id=f"gt_line_{order:04d}",
            region_id="gt_header",
            stream=StreamKind.PRIMARY,
            order_index=order,
            direction=ReadingDirection.RTL,
            bbox=hdr_box,
            polygon=hdr_box.to_polygon(),
        )
    )
    order += 1

    # RIGHT column FIRST in RTL reading order (x: 355..604)
    right_box: BoundingBox | None = None
    for row_idx, by in enumerate([114, 166, 218, 270, 322]):
        l_box, dot_id = _draw_rtl_arabic_line(
            canvas, dot_mask, x_left_limit=355, x_right_start=604, baseline_y=by, ink=ink, seed_offset=5 + row_idx, next_dot_id=dot_id
        )
        gt_lines.append(
            GroundTruthLine(
                line_id=f"gt_line_{order:04d}",
                region_id="gt_col_right",
                stream=StreamKind.PRIMARY,
                order_index=order,
                direction=ReadingDirection.RTL,
                bbox=l_box,
                polygon=l_box.to_polygon(),
            )
        )
        order += 1
        right_box = l_box if right_box is None else right_box.union(l_box)

    # LEFT column SECOND in RTL reading order (x: 36..285)
    left_box: BoundingBox | None = None
    for row_idx, by in enumerate([114, 166, 218, 270, 322]):
        l_box, dot_id = _draw_rtl_arabic_line(
            canvas, dot_mask, x_left_limit=36, x_right_start=285, baseline_y=by, ink=ink, seed_offset=15 + row_idx, next_dot_id=dot_id
        )
        gt_lines.append(
            GroundTruthLine(
                line_id=f"gt_line_{order:04d}",
                region_id="gt_col_left",
                stream=StreamKind.PRIMARY,
                order_index=order,
                direction=ReadingDirection.RTL,
                bbox=l_box,
                polygon=l_box.to_polygon(),
            )
        )
        order += 1
        left_box = l_box if left_box is None else left_box.union(l_box)

    assert right_box is not None and left_box is not None
    gt_regions = (
        GroundTruthRegion("gt_header", RegionClass.HEADER, StreamKind.PRIMARY, 0, hdr_box, hdr_box.to_polygon()),
        GroundTruthRegion("gt_col_right", RegionClass.COLUMN, StreamKind.PRIMARY, 1, right_box, right_box.to_polygon()),
        GroundTruthRegion("gt_col_left", RegionClass.COLUMN, StreamKind.PRIMARY, 2, left_box, left_box.to_polygon()),
    )
    img = PreprocessingImage.from_array(canvas, mode=ImageMode.GRAY, source_file_name="rtl_two_col.png")
    return SyntheticLayoutFixture(
        name="rtl_two_column_header",
        description="RTL two-column Arabic/Ottoman layout where right column is ordered before left column.",
        reading_direction=ReadingDirection.RTL,
        page_image=img,
        dot_mask=dot_mask,
        ink_mask=(canvas < 200),
        gt_regions=gt_regions,
        gt_lines=tuple(gt_lines),
        expect_manual_review=False,
    )


def _build_rtl_skewed_page(skew_deg: float = 3.5) -> SyntheticLayoutFixture:
    w, h = 500, 360
    clean = np.full((h, w), 248, dtype=np.uint8)
    clean_dot_mask = np.zeros((h, w), dtype=np.int32)
    ink = 16
    dot_id = 1

    clean_boxes: list[BoundingBox] = []
    for idx, by in enumerate([68, 124, 180, 236, 292]):
        l_box, dot_id = _draw_rtl_arabic_line(
            clean, clean_dot_mask, x_left_limit=64, x_right_start=w - 64, baseline_y=by, ink=ink, seed_offset=idx * 3, next_dot_id=dot_id
        )
        clean_boxes.append(l_box)

    clean_wrap = PreprocessingImage.from_array(clean, mode=ImageMode.GRAY)
    skewed_wrap = rotate_image(clean_wrap, skew_deg, interpolation=InterpolationMode.BILINEAR)

    # Rotate clean binary ink and dot mask with NEAREST so GT masks stay exact on skewed page
    clean_ink_u8 = np.where(clean < 200, 0, 255).astype(np.uint8)
    skewed_ink_wrap = rotate_image(
        PreprocessingImage.from_array(clean_ink_u8, mode=ImageMode.BINARY),
        skew_deg,
        interpolation=InterpolationMode.NEAREST,
    )
    skewed_ink_mask = skewed_ink_wrap.data == 0

    # Nearest-neighbor map for dot_mask IDs
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    rad = np.deg2rad(skew_deg)
    cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    dx, dy = xx - cx, yy - cy
    x_src = np.floor(cx + dx * cos_a - dy * sin_a + 0.5).astype(np.intp)
    y_src = np.floor(cy + dx * sin_a + dy * cos_a + 0.5).astype(np.intp)
    in_b = (x_src >= 0) & (x_src < w) & (y_src >= 0) & (y_src < h)
    skewed_dot_mask = np.zeros((h, w), dtype=np.int32)
    skewed_dot_mask[in_b] = clean_dot_mask[y_src[in_b], x_src[in_b]]

    # Transform clean GT boxes onto the skewed original_page coordinate frame
    clean_to_skewed = PageCoordinateTransform.from_deskew_rotation(w, h, -skew_deg)
    gt_lines: list[GroundTruthLine] = []
    block_box_clean = clean_boxes[0]
    for b in clean_boxes[1:]:
        block_box_clean = block_box_clean.union(b)

    for idx, c_box in enumerate(clean_boxes):
        poly = clean_to_skewed.working_bbox_to_original_polygon(c_box)
        e_box, _ = poly.enclosing_bbox(max_width=w, max_height=h)
        gt_lines.append(
            GroundTruthLine(
                line_id=f"gt_line_{idx:04d}",
                region_id="gt_block_0",
                stream=StreamKind.PRIMARY,
                order_index=idx,
                direction=ReadingDirection.RTL,
                bbox=e_box,
                polygon=poly,
            )
        )

    reg_poly = clean_to_skewed.working_bbox_to_original_polygon(block_box_clean)
    reg_box, _ = reg_poly.enclosing_bbox(max_width=w, max_height=h)
    gt_regions = (
        GroundTruthRegion("gt_block_0", RegionClass.MAIN_TEXT_BLOCK, StreamKind.PRIMARY, 0, reg_box, reg_poly),
    )
    img = PreprocessingImage.from_array(
        skewed_wrap.data,
        mode=ImageMode.GRAY,
        source_file_name="rtl_skewed.png",
    )
    return SyntheticLayoutFixture(
        name="rtl_skewed_page",
        description=f"Skewed (+{skew_deg:.1f} deg) RTL Arabic/Ottoman page with rotated polygon ground truth.",
        reading_direction=ReadingDirection.RTL,
        page_image=img,
        dot_mask=skewed_dot_mask,
        ink_mask=skewed_ink_mask,
        gt_regions=gt_regions,
        gt_lines=tuple(gt_lines),
        expect_manual_review=False,
        skew_angle_deg=skew_deg,
    )


def _build_sparse_and_dense_text() -> SyntheticLayoutFixture:
    w, h = 460, 360
    canvas = np.full((h, w), 248, dtype=np.uint8)
    dot_mask = np.zeros((h, w), dtype=np.int32)
    ink = 18
    dot_id = 1

    # Upper sparse short lines, lower dense closely-spaced lines (gap = 5 px)
    line_specs = [
        (40, 180, 36),
        (40, 140, 88),
        (40, 420, 160),
        (40, 420, 183),
        (40, 420, 206),
        (40, 420, 229),
        (40, 420, 252),
    ]
    gt_lines: list[GroundTruthLine] = []
    for idx, (x0, x_lim, top) in enumerate(line_specs):
        l_box, dot_id = _draw_latin_line(
            canvas, dot_mask, x_start=x0, x_limit=x_lim, top=top, ink=ink, seed_offset=idx * 5, next_dot_id=dot_id
        )
        gt_lines.append(
            GroundTruthLine(
                line_id=f"gt_line_{idx:04d}",
                region_id="gt_block",
                stream=StreamKind.PRIMARY,
                order_index=idx,
                direction=ReadingDirection.LTR,
                bbox=l_box,
                polygon=l_box.to_polygon(),
            )
        )
    img = PreprocessingImage.from_array(canvas, mode=ImageMode.GRAY, source_file_name="sparse_dense.png")
    return SyntheticLayoutFixture(
        name="sparse_and_dense_text",
        description="Mixed sparse short lines and closely spaced dense lines.",
        reading_direction=ReadingDirection.LTR,
        page_image=img,
        dot_mask=dot_mask,
        ink_mask=(canvas < 200),
        gt_regions=(),
        gt_lines=tuple(gt_lines),
        expect_manual_review=False,
    )


def _build_complex_table_image_marginalia() -> SyntheticLayoutFixture:
    w, h = 660, 480
    canvas = np.full((h, w), 248, dtype=np.uint8)
    dot_mask = np.zeros((h, w), dtype=np.int32)
    ink = 18
    dot_id = 1

    gt_lines: list[GroundTruthLine] = []
    order = 0

    # Main RTL column in center/right (x: 190..540)
    main_box: BoundingBox | None = None
    for idx, by in enumerate([48, 92, 136, 180]):
        l_box, dot_id = _draw_rtl_arabic_line(
            canvas, dot_mask, x_left_limit=190, x_right_start=540, baseline_y=by, ink=ink, seed_offset=idx * 2, next_dot_id=dot_id
        )
        gt_lines.append(
            GroundTruthLine(
                line_id=f"gt_line_{order:04d}",
                region_id="gt_main",
                stream=StreamKind.PRIMARY,
                order_index=order,
                direction=ReadingDirection.RTL,
                bbox=l_box,
                polygon=l_box.to_polygon(),
            )
        )
        order += 1
        main_box = l_box if main_box is None else main_box.union(l_box)

    # Outer narrow short marginal note on the right margin (x: 565..640, y ~ 90..150)
    marg_box: BoundingBox | None = None
    for idx, by in enumerate([98, 134]):
        l_box, dot_id = _draw_rtl_arabic_line(
            canvas, dot_mask, x_left_limit=568, x_right_start=638, baseline_y=by, ink=ink, seed_offset=20 + idx, next_dot_id=dot_id
        )
        gt_lines.append(
            GroundTruthLine(
                line_id=f"gt_line_{order:04d}",
                region_id="gt_marginalia",
                stream=StreamKind.MARGINALIA,
                order_index=order,
                direction=ReadingDirection.RTL,
                bbox=l_box,
                polygon=l_box.to_polygon(),
            )
        )
        order += 1
        marg_box = l_box if marg_box is None else marg_box.union(l_box)

    # Ruled 3x3 TABLE grid (x: 40..320, y: 250..420)
    tx0, ty0, tx1, ty1 = 40, 250, 320, 420
    for gy in (ty0, 306, 362, ty1 - 2):
        _draw_rect(canvas, gy, tx0, gy + 2, tx1, ink)
    for gx in (tx0, 133, 226, tx1 - 2):
        _draw_rect(canvas, ty0, gx, ty1, gx + 2, ink)

    # Solid illustration / IMAGE block (x: 370..560, y: 250..410)
    _draw_rect(canvas, 250, 370, 410, 560, 75)
    _draw_rect(canvas, 275, 405, 385, 525, 165)

    assert main_box is not None and marg_box is not None
    table_box = BoundingBox(tx0, ty0, tx1, ty1, CoordinateFrame.ORIGINAL_PAGE)
    image_box = BoundingBox(370, 250, 560, 410, CoordinateFrame.ORIGINAL_PAGE)
    gt_regions = (
        GroundTruthRegion("gt_main", RegionClass.MAIN_TEXT_BLOCK, StreamKind.PRIMARY, 0, main_box, main_box.to_polygon()),
        GroundTruthRegion("gt_marginalia", RegionClass.MARGINALIA, StreamKind.MARGINALIA, 1, marg_box, marg_box.to_polygon()),
        GroundTruthRegion("gt_table", RegionClass.TABLE, StreamKind.NON_TEXT, None, table_box, table_box.to_polygon()),
        GroundTruthRegion("gt_image", RegionClass.IMAGE, StreamKind.NON_TEXT, None, image_box, image_box.to_polygon()),
    )
    img = PreprocessingImage.from_array(canvas, mode=ImageMode.GRAY, source_file_name="complex_layout.png")
    return SyntheticLayoutFixture(
        name="complex_table_image_marginalia",
        description="Complex layout with main RTL block, outer marginalia, ruled table, and illustration.",
        reading_direction=ReadingDirection.RTL,
        page_image=img,
        dot_mask=dot_mask,
        ink_mask=(canvas < 200),
        gt_regions=gt_regions,
        gt_lines=tuple(gt_lines),
        expect_manual_review=True,
    )


def build_synthetic_layout_suite(seed: int = 42) -> tuple[SyntheticLayoutFixture, ...]:
    """Build all 7 deterministic Phase P03 synthetic layout & segmentation fixtures."""
    _ = seed  # Reserved for deterministic perturbations if expanded; currently fully procedural.
    return (
        _build_ltr_single_column_paragraphs(),
        _build_rtl_arabic_diacritics_and_specks(),
        _build_ltr_two_column_header_footnote(),
        _build_rtl_two_column_header(),
        _build_rtl_skewed_page(skew_deg=3.5),
        _build_sparse_and_dense_text(),
        _build_complex_table_image_marginalia(),
    )
