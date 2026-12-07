"""Deterministic NumPy + Pillow rendering for before/after visual panels and histogram/CDF plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.image_processing.histogram import compute_histogram
from src.image_processing.models import (
    HistogramResult,
    ImageMode,
    PreprocessingImage,
    coerce_preprocessing_image,
)


def _to_display_rgb(image: np.ndarray | PreprocessingImage) -> Image.Image:
    """Convert any ``COLOR``, ``GRAY``, or ``BINARY`` image into a displayable RGB Pillow Image."""
    wrapped = coerce_preprocessing_image(image)
    if wrapped.mode in (ImageMode.GRAY, ImageMode.BINARY):
        return Image.fromarray(wrapped.data, mode="L").convert("RGB")
    if wrapped.color_space == "RGB":
        return Image.fromarray(wrapped.data, mode="RGB")
    # Composite RGBA onto white paper for clear visual inspection.
    arr = wrapped.data.astype(np.float64)
    alpha = arr[:, :, 3:4] / 255.0
    comp = np.floor(alpha * arr[:, :, :3] + (1.0 - alpha) * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
    return Image.fromarray(comp, mode="RGB")


def render_histogram_plot(
    hist: HistogramResult,
    *,
    width: int = 540,
    height: int = 220,
    title: str = "Intensity Histogram & CDF",
    threshold_marker: int | None = None,
    show_cdf: bool = True,
) -> Image.Image:
    """Render a deterministic 256-bin intensity histogram with optional CDF polyline and threshold."""
    canvas = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    pad_left = 44
    pad_right = 20
    pad_top = 28
    pad_bottom = 28
    plot_w = max(256, width - pad_left - pad_right)
    plot_h = max(60, height - pad_top - pad_bottom)

    # Title
    if title:
        draw.text((pad_left, 8), title, fill=(20, 20, 20), font=font)

    # Axes box
    x0, y0 = pad_left, pad_top
    x1, y1 = pad_left + plot_w, pad_top + plot_h
    draw.rectangle((x0, y0, x1, y1), outline=(180, 180, 180), width=1)

    max_count = int(hist.counts.max()) if hist.total_pixels > 0 else 1
    max_count = max(max_count, 1)

    # Histogram bars (256 bins)
    for k in range(256):
        bx0 = x0 + int(k * plot_w / 256.0)
        bx1 = max(bx0, x0 + int((k + 1) * plot_w / 256.0) - 1)
        bar_h = int((float(hist.counts[k]) / float(max_count)) * (plot_h - 4))
        if bar_h > 0:
            draw.rectangle((bx0, y1 - bar_h, bx1, y1), fill=(70, 95, 130))

    # Normalized CDF polyline in orange/blue
    if show_cdf and hist.total_pixels > 0:
        pts: list[tuple[int, int]] = []
        for k in range(256):
            px = x0 + int((k + 0.5) * plot_w / 256.0)
            py = y1 - int(float(hist.cdf_normalized[k]) * (plot_h - 4))
            pts.append((px, py))
        draw.line(pts, fill=(215, 95, 20), width=2)

    # Optional Otsu / global threshold marker
    if threshold_marker is not None and 0 <= threshold_marker <= 255:
        tx = x0 + int((threshold_marker + 0.5) * plot_w / 256.0)
        draw.line((tx, y0, tx, y1), fill=(210, 30, 30), width=2)
        label_x = min(tx + 4, x1 - 45)
        draw.text((label_x, y0 + 4), f"t={threshold_marker}", fill=(210, 30, 30), font=font)

    # X-axis intensity ticks
    for tick in (0, 64, 128, 192, 255):
        tx = x0 + int(tick * plot_w / 255.0)
        draw.line((tx, y1, tx, y1 + 4), fill=(90, 90, 90), width=1)
        draw.text((tx - 8, y1 + 6), str(tick), fill=(70, 70, 70), font=font)

    # Legend note
    if show_cdf:
        draw.text((x1 - 120, 8), "Bars:Hist | Line:CDF", fill=(100, 100, 100), font=font)

    return canvas


def render_comparison_panel(
    before: np.ndarray | PreprocessingImage,
    after: np.ndarray | PreprocessingImage,
    *,
    title: str,
    subtitle: str = "",
    include_histograms: bool = False,
    include_difference: bool = False,
    threshold_marker: int | None = None,
    metrics: dict[str, str] | None = None,
) -> Image.Image:
    """Create a labeled side-by-side Before/After comparison PNG (with optional diff & histograms)."""
    before_wrap = coerce_preprocessing_image(before)
    after_wrap = coerce_preprocessing_image(after)

    before_rgb = _to_display_rgb(before_wrap)
    after_rgb = _to_display_rgb(after_wrap)

    panel_tiles: list[tuple[str, Image.Image]] = [
        (f"Before ({before_wrap.mode.value})", before_rgb),
        (f"After ({after_wrap.mode.value})", after_rgb),
    ]

    if include_difference and before_wrap.shape[:2] == after_wrap.shape[:2]:
        b_arr = (
            before_wrap.data.astype(np.float64)
            if before_wrap.data.ndim == 2
            else np.mean(before_wrap.data[:, :, :3].astype(np.float64), axis=2)
        )
        a_arr = (
            after_wrap.data.astype(np.float64)
            if after_wrap.data.ndim == 2
            else np.mean(after_wrap.data[:, :, :3].astype(np.float64), axis=2)
        )
        diff_u8 = np.clip(np.abs(a_arr - b_arr) * 2.0, 0.0, 255.0).astype(np.uint8)
        diff_rgb = Image.fromarray(diff_u8, mode="L").convert("RGB")
        panel_tiles.append(("Abs Diff (2x)", diff_rgb))

    margin = 16
    gap = 16
    header_h = 46 if subtitle else 28
    label_h = 20

    tile_w = max(img.width for _, img in panel_tiles)
    tile_h = max(img.height for _, img in panel_tiles)
    top_row_w = len(panel_tiles) * tile_w + (len(panel_tiles) - 1) * gap

    hist_row_imgs: list[Image.Image] = []
    if include_histograms and before_wrap.data.ndim == 2 and after_wrap.data.ndim == 2:
        plot_w = max(320, tile_w)
        hist_before = compute_histogram(before_wrap)
        hist_after = compute_histogram(after_wrap)
        hist_row_imgs = [
            render_histogram_plot(
                hist_before,
                width=plot_w,
                height=190,
                title="Before Histogram & CDF",
                threshold_marker=threshold_marker,
            ),
            render_histogram_plot(
                hist_after,
                width=plot_w,
                height=190,
                title="After Histogram & CDF",
                threshold_marker=None,
            ),
        ]

    hist_row_w = (
        sum(im.width for im in hist_row_imgs) + gap * max(0, len(hist_row_imgs) - 1)
        if hist_row_imgs
        else 0
    )
    hist_row_h = max((im.height for im in hist_row_imgs), default=0)

    metrics_lines: list[str] = []
    if metrics:
        items = [f"{k}: {v}" for k, v in metrics.items()]
        metrics_lines.append(" | ".join(items))
    footer_h = 26 * len(metrics_lines)

    canvas_w = max(top_row_w, hist_row_w, 560) + 2 * margin
    canvas_h = (
        margin
        + header_h
        + label_h
        + tile_h
        + (gap + hist_row_h if hist_row_imgs else 0)
        + (gap + footer_h if footer_h else 0)
        + margin
    )

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text((margin, margin), title, fill=(15, 15, 15), font=font)
    if subtitle:
        draw.text((margin, margin + 18), subtitle, fill=(85, 85, 85), font=font)

    y_tiles = margin + header_h
    for idx, (label, tile_img) in enumerate(panel_tiles):
        tx = margin + idx * (tile_w + gap)
        draw.text((tx, y_tiles), label, fill=(40, 40, 40), font=font)
        draw.rectangle(
            (tx - 1, y_tiles + label_h - 1, tx + tile_img.width, y_tiles + label_h + tile_img.height),
            outline=(190, 190, 190),
            width=1,
        )
        canvas.paste(tile_img, (tx, y_tiles + label_h))

    y_cursor = y_tiles + label_h + tile_h
    if hist_row_imgs:
        y_cursor += gap
        hx = margin
        for h_img in hist_row_imgs:
            canvas.paste(h_img, (hx, y_cursor))
            hx += h_img.width + gap
        y_cursor += hist_row_h

    if metrics_lines:
        y_cursor += gap
        for m_idx, line in enumerate(metrics_lines):
            draw.text((margin, y_cursor + m_idx * 20), line, fill=(30, 60, 110), font=font)

    return canvas


def save_comparison_panel(panel: Image.Image, path: str | Path) -> Path:
    """Save a rendered comparison panel PNG cleanly to ``path``."""
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    panel.save(resolved, format="PNG")
    return resolved
