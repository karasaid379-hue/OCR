"""Shared pytest configuration and synthetic fixture helpers for MIRAS OCR tests."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def make_asymmetric_rgb_image(width: int = 16, height: int = 10) -> Image.Image:
    """Create a tiny deterministic RGB image with distinct red/green/blue corners."""
    arr = np.full((height, width, 3), 240, dtype=np.uint8)
    arr[0, 0] = [255, 0, 0]         # Top-left: pure Red
    arr[0, -1] = [0, 255, 0]        # Top-right: pure Green
    arr[-1, 0] = [0, 0, 255]        # Bottom-left: pure Blue
    arr[-1, -1] = [10, 20, 30]      # Bottom-right: dark marker
    return Image.fromarray(arr, mode="RGB")


def create_multipage_pdf(path: Path) -> Path:
    """Create a tiny 3-page PDF covering native_text, scanned_image, and mixed pages."""
    doc = pymupdf.open()
    try:
        # Page 0: native text only (72 x 144 pt = 1 x 2 inches)
        p0 = doc.new_page(width=72, height=144)
        p0.insert_text((8, 36), "Page Zero Text", fontsize=9)

        # Page 1: embedded raster image only (scanned_image, 144 x 72 pt)
        p1 = doc.new_page(width=144, height=72)
        raster_bytes = b""
        img = make_asymmetric_rgb_image(12, 8)
        from io import BytesIO

        buf = BytesIO()
        img.save(buf, format="PNG")
        raster_bytes = buf.getvalue()
        p1.insert_image(pymupdf.Rect(8, 8, 136, 64), stream=raster_bytes)

        # Page 2: both text and raster image (mixed, 72 x 72 pt)
        p2 = doc.new_page(width=72, height=72)
        p2.insert_text((6, 20), "Mixed", fontsize=8)
        p2.insert_image(pymupdf.Rect(8, 28, 64, 64), stream=raster_bytes)

        doc.save(str(path))
    finally:
        doc.close()
    return path
