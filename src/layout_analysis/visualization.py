"""Deterministic Pillow overlays and diagnostic panels for Phase P03 layout analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.image_processing.visualization import _to_display_rgb
from src.layout_analysis.models import (
    ComponentRole,
    PageLayoutResult,
    ReadingDirection,
    RegionClass,
    StreamKind,
)
from src.layout_analysis.projections import (
    compute_horizontal_projection,
    compute_vertical_projection,
)

_REGION_COLORS: dict[RegionClass, tuple[int, int, int]] = {
    RegionClass.MAIN_TEXT_BLOCK: (30, 90, 210),
    RegionClass.COLUMN: (25, 115, 225),
    RegionClass.PARAGRAPH: (75, 155, 235),
    RegionClass.HEADER: (0, 145, 130),
    RegionClass.FOOTNOTE: (190, 105, 15),
    RegionClass.MARGINALIA: (165, 45, 175),
    RegionClass.PAGE_NUMBER: (100, 100, 115),
    RegionClass.TABLE: (215, 50, 45),
    RegionClass.IMAGE: (16, 150, 72),
    RegionClass.SEPARATOR: (130, 70, 170),
    RegionClass.UNKNOWN: (160, 110, 20),
}

_ROLE_COLORS: dict[ComponentRole, tuple[int, int, int]] = {
    ComponentRole.TEXT_BODY: (25, 55, 120),
    ComponentRole.DIACRITIC_OR_DOT: (15, 175, 75),
    ComponentRole.NOISE_SPECK: (220, 40, 40),
    ComponentRole.SEPARATOR: (140, 40, 175),
    ComponentRole.IMAGE: (20, 150, 165),
    ComponentRole.TABLE_GRID: (220, 140, 20),
    ComponentRole.BORDER_ARTIFACT: (145, 145, 145),
}


def _draw_closed_polygon(
    draw: ImageDraw.ImageDraw,
    points: tuple[tuple[float, float], ...],
    *,
    color: tuple[int, int, int],
    width: int = 2,
) -> None:
    pts = [(float(x), float(y)) for x, y in points]
    draw.line(pts + [pts[0]], fill=color, width=width)


def _draw_arrow_segment(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: tuple[int, int, int],
    width: int = 2,
) -> None:
    draw.line([p0, p1], fill=color, width=width)
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = float(np.hypot(dx, dy))
    if length < 6.0:
        return
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    head = 7.0
    wing = 3.5
    tip = p1
    left = (tip[0] - head * ux + wing * px, tip[1] - head * uy + wing * py)
    right = (tip[0] - head * ux - wing * px, tip[1] - head * uy - wing * py)
    draw.polygon([tip, left, right], fill=color)


def render_layout_overlay(
    result: PageLayoutResult,
    *,
    draw_regions: bool = True,
    draw_lines: bool = True,
    draw_reading_order_arrows: bool = True,
    add_header_banner: bool = True,
) -> Image.Image:
    """Draw region polygons, line polygons, order IDs, and reading-order flow on the untouched original page."""
    base_rgb = _to_display_rgb(result.original_image)
    font = ImageFont.load_default()
    banner_h = 28 if add_header_banner else 0
    canvas = Image.new("RGB", (base_rgb.width, base_rgb.height + banner_h), color=(248, 249, 251))
    canvas.paste(base_rgb, (0, banner_h))
    draw = ImageDraw.Draw(canvas)

    def shift_pts(pts: tuple[tuple[float, float], ...]) -> tuple[tuple[float, float], ...]:
        if banner_h == 0:
            return pts
        return tuple((x, y + banner_h) for x, y in pts)

    if add_header_banner:
        review_tag = "MANUAL_REVIEW" if result.requires_manual_review else "AUTO_OK"
        banner_txt = (
            f"P03 Layout | dir={result.reading_direction.value.upper()} | "
            f"regions={len(result.regions)} | lines={len(result.lines)} | "
            f"skew={result.coordinate_transform.rotation_deg:+.2f}deg | {review_tag}"
        )
        draw.rectangle((0, 0, canvas.width - 1, banner_h - 1), fill=(28, 36, 48))
        draw.text((8, 7), banner_txt, fill=(242, 246, 250), font=font)

    if draw_regions:
        for reg in result.regions:
            color = _REGION_COLORS.get(reg.region_class, (90, 90, 90))
            pts = shift_pts(reg.original_polygon.points)
            w = 1 if reg.region_class == RegionClass.PARAGRAPH else 2
            _draw_closed_polygon(draw, pts, color=color, width=w)
            lbl = f"{reg.region_class.value}"
            if reg.order_index is not None:
                lbl = f"[{reg.order_index}] {lbl}"
            lx = int(max(2, min(p[0] for p in pts)))
            ly = int(max(banner_h + 2, min(p[1] for p in pts) - 12))
            draw.rectangle((lx - 1, ly - 1, lx + len(lbl) * 6 + 3, ly + 11), fill=color)
            draw.text((lx + 1, ly), lbl, fill=(255, 255, 255), font=font)

    if draw_lines:
        for ln in result.lines:
            pts = shift_pts(ln.original_polygon.points)
            line_color = (220, 45, 45) if ln.quality.requires_manual_review else (18, 155, 72)
            _draw_closed_polygon(draw, pts, color=line_color, width=2)

            badge = f"#{ln.order_index}"
            badge_w = len(badge) * 6 + 6
            if ln.direction == ReadingDirection.LTR:
                bx = int(max(2, min(p[0] for p in pts)))
            else:
                bx = int(min(canvas.width - badge_w - 2, max(p[0] for p in pts) - badge_w))
            by = int(max(banner_h + 1, min(p[1] for p in pts)))
            draw.rectangle((bx, by, bx + badge_w, by + 12), fill=line_color)
            draw.text((bx + 3, by + 1), badge, fill=(255, 255, 255), font=font)

    if draw_reading_order_arrows:
        primary_lines = sorted(
            (ln for ln in result.lines if ln.stream == StreamKind.PRIMARY),
            key=lambda l: l.order_index,
        )
        for i in range(len(primary_lines) - 1):
            a = primary_lines[i].original_bbox.center
            b = primary_lines[i + 1].original_bbox.center
            _draw_arrow_segment(
                draw,
                (a[0], a[1] + banner_h),
                (b[0], b[1] + banner_h),
                color=(235, 120, 20),
                width=2,
            )

    return canvas


def _render_component_role_map(result: PageLayoutResult) -> Image.Image:
    """Render working-page connected components color-coded by role (dots bright green)."""
    w_img = result.working_image
    canvas_arr = np.full((w_img.height, w_img.width, 3), 250, dtype=np.uint8)
    fg = result.segmentation_mask.data == 0
    # Paint baseline dark ink lightly so even unassigned pixels remain visible
    canvas_arr[fg] = np.array([180, 180, 180], dtype=np.uint8)

    for comp in result.classified_components:
        b = comp.bbox
        color = _ROLE_COLORS.get(comp.role, (40, 40, 40))
        sub_fg = fg[b.y_min : b.y_max, b.x_min : b.x_max]
        sub_rgb = canvas_arr[b.y_min : b.y_max, b.x_min : b.x_max]
        sub_rgb[sub_fg] = np.array(color, dtype=np.uint8)

    img = Image.fromarray(canvas_arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    legend = "Body:Navy | Diacritic/Dot:Green | Sep:Purple | Table:Amber | Speck:Red"
    draw.rectangle((0, 0, img.width - 1, 16), fill=(242, 244, 248))
    draw.text((6, 3), legend, fill=(25, 30, 40), font=font)
    return img


def _render_projection_profiles_tile(result: PageLayoutResult) -> Image.Image:
    """Render horizontal and vertical projection profile curves for the working foreground mask."""
    fg = result.segmentation_mask.data == 0
    h_proj = compute_horizontal_projection(fg)
    v_proj = compute_vertical_projection(fg)

    w, h = result.working_image.width, result.working_image.height
    tile_w = max(280, w)
    tile_h = max(240, h)
    img = Image.new("RGB", (tile_w, tile_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    # Top half: Horizontal projection (rotated so x=row index or y=row index; use bar chart)
    mid_y = tile_h // 2
    draw.text((8, 6), "Horizontal Projection Profile (ink per row)", fill=(25, 35, 55), font=font)
    h_max = max(1, int(h_proj.max()))
    plot_h1 = mid_y - 34
    for i in range(h_proj.size):
        px = 12 + int(i * (tile_w - 24) / max(1, h_proj.size))
        bar = int((float(h_proj[i]) / float(h_max)) * max(10, plot_h1))
        if bar > 0:
            draw.line((px, mid_y - 10, px, mid_y - 10 - bar), fill=(40, 105, 195), width=1)

    draw.line((8, mid_y, tile_w - 8, mid_y), fill=(200, 205, 215), width=1)
    draw.text((8, mid_y + 6), "Vertical Projection Profile (ink per col)", fill=(25, 35, 55), font=font)
    v_max = max(1, int(v_proj.max()))
    plot_h2 = tile_h - mid_y - 34
    for i in range(v_proj.size):
        px = 12 + int(i * (tile_w - 24) / max(1, v_proj.size))
        bar = int((float(v_proj[i]) / float(v_max)) * max(10, plot_h2))
        if bar > 0:
            draw.line((px, tile_h - 10, px, tile_h - 10 - bar), fill=(25, 155, 95), width=1)

    return img


def render_segmentation_diagnostic_panel(result: PageLayoutResult) -> Image.Image:
    """Create a 3-tile side-by-side diagnostic PNG: overlay, component roles, and projections."""
    overlay = render_layout_overlay(result, add_header_banner=False)
    role_map = _render_component_role_map(result)
    proj_tile = _render_projection_profiles_tile(result)

    tiles = [
        ("1. Original Page Overlay", overlay),
        ("2. Component Roles (Dots=Green)", role_map),
        ("3. 1D Projection Profiles", proj_tile),
    ]

    margin = 14
    gap = 14
    header_h = 38
    label_h = 18
    tile_h = max(im.height for _, im in tiles)
    total_w = sum(im.width for _, im in tiles) + gap * (len(tiles) - 1) + 2 * margin
    total_h = margin + header_h + label_h + tile_h + margin

    canvas = Image.new("RGB", (total_w, total_h), color=(248, 249, 251))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    title = (
        f"P03 Diagnostic | page={result.page_id} | dir={result.reading_direction.value} | "
        f"policy={result.binarization_provenance.policy_used} | "
        f"components={result.component_summary.total_components} | lines={len(result.lines)}"
    )
    draw.text((margin, margin), title, fill=(15, 20, 30), font=font)

    cx = margin
    y_tile = margin + header_h
    for label, im in tiles:
        draw.text((cx, y_tile), label, fill=(45, 55, 70), font=font)
        draw.rectangle(
            (cx - 1, y_tile + label_h - 1, cx + im.width, y_tile + label_h + im.height),
            outline=(190, 195, 205),
            width=1,
        )
        canvas.paste(im, (cx, y_tile + label_h))
        cx += im.width + gap

    return canvas


def save_overlay_image(image: Image.Image, path: str | Path) -> Path:
    """Save a rendered Pillow overlay or diagnostic PNG cleanly to ``path``."""
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    image.save(resolved, format="PNG")
    return resolved
