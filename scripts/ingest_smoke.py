"""CLI smoke-test script for MIRAS OCR Phase P01 (image and PDF ingestion).

Loads either a user-supplied image/PDF or code-generated temporary synthetic
PNG and multi-page PDF samples (--self-test), reporting structured metadata
without performing any preprocessing, segmentation, or OCR.
"""

from __future__ import annotations

import argparse
import getpass
import json
import logging
from pathlib import Path
import platform
import re
import sys
import tempfile
from typing import Any

from PIL import Image
import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion import (  # noqa: E402
    AlphaPolicy,
    IngestionConfig,
    IngestionError,
    OrientationPolicy,
    load_document,
)

LOGGER = logging.getLogger("miras_ocr.ingest_smoke")


def sanitize_text(value: str) -> str:
    """Scrub home directory paths, OS username, and hostname from CLI output."""
    sanitized = value
    home_path = str(Path.home())
    home_variants = {
        home_path,
        home_path.replace("\\", "/"),
        home_path.replace("/", "\\"),
    }
    for variant in sorted((v for v in home_variants if v), key=len, reverse=True):
        sanitized = re.sub(re.escape(variant), "<USER_HOME>", sanitized, flags=re.IGNORECASE)

    try:
        username = getpass.getuser()
    except Exception:
        username = ""
    if username:
        sanitized = re.sub(re.escape(username), "<REDACTED_USER>", sanitized, flags=re.IGNORECASE)

    hostname = platform.node()
    if hostname:
        sanitized = re.sub(re.escape(hostname), "<REDACTED_HOST>", sanitized, flags=re.IGNORECASE)

    return sanitized


def _create_self_test_fixtures(temp_dir: Path) -> tuple[Path, Path]:
    """Generate a temporary synthetic PNG and 2-page PDF for smoke testing."""
    png_path = temp_dir / "smoke_sample.png"
    img = Image.new("RGB", (24, 16), color=(240, 240, 240))
    img.putpixel((0, 0), (200, 30, 30))
    img.putpixel((23, 15), (30, 30, 200))
    img.save(png_path, format="PNG", dpi=(300, 300))

    pdf_path = temp_dir / "smoke_multipage.pdf"
    doc = pymupdf.open()
    try:
        page0 = doc.new_page(width=72, height=144)
        page0.insert_text((10, 36), "MIRAS OCR P01", fontsize=10)
        page1 = doc.new_page(width=144, height=72)
        page1.draw_rect(pymupdf.Rect(8, 8, 136, 64), color=(0, 0, 0), width=1.5)
        doc.save(str(pdf_path))
    finally:
        doc.close()

    return png_path, pdf_path


def _format_document_text(payload: dict[str, Any]) -> str:
    """Format an IngestedDocument metadata dict as concise human-readable text."""
    meta = payload["metadata"]
    lines = [
        f"=== Document: {meta['source_file_name']} ===",
        f"Format            : {meta['source_format']}",
        f"File Size (bytes) : {meta['file_size_bytes']}",
        f"Total Pages       : {meta['total_page_count']}",
        f"Source SHA-256    : {meta['source_sha256']}",
    ]
    for page in payload["pages"]:
        dpi = page["dpi_info"]
        orient = page["orientation_info"]
        lines.extend(
            [
                f"  -- Page {page['page_index'] + 1}/{page['total_page_count']} --",
                f"  Dimensions (WxH): {page['width']} x {page['height']} px",
                f"  Color / Order   : {page['color_mode']} ({page['channel_count']} ch, order={page['channel_order']})",
                f"  Array           : shape={page['array_shape']}, dtype={page['array_dtype']}, bytes={page['memory_bytes']}",
                f"  Pixel Range     : [{page['pixel_min']}, {page['pixel_max']}]",
                f"  DPI Info        : x={dpi['dpi_x']}, y={dpi['dpi_y']}, source={dpi['dpi_source']}, pdf_mode={dpi['pdf_source_mode']}",
                f"  Orientation     : policy={orient['policy']}, raw_exif={orient['raw_exif_orientation']}, pdf_rot={orient['pdf_rotation_degrees']}, applied={orient['orientation_applied']} ({orient['applied_transform']})",
                f"  Warnings        : {page['warnings'] if page['warnings'] else 'None'}",
            ]
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Phase P01 ingestion smoke verification."""
    parser = argparse.ArgumentParser(
        description="MIRAS OCR Phase P01 ingestion smoke test (loads images/PDFs and reports metadata)."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        help="Path to an image (PNG, JPEG, TIFF, BMP) or PDF file. Optional when --self-test is set.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Generate temporary synthetic PNG and multi-page PDF fixtures and ingest both.",
    )
    parser.add_argument(
        "--page",
        type=int,
        default=None,
        help="Optional 0-based page index to load (default: load all pages).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PDF rasterization DPI (default: 300).",
    )
    parser.add_argument(
        "--orientation-policy",
        choices=[p.value for p in OrientationPolicy],
        default=OrientationPolicy.APPLY_EXIF.value,
        help="EXIF orientation handling policy (default: apply_exif).",
    )
    parser.add_argument(
        "--alpha-policy",
        choices=[p.value for p in AlphaPolicy],
        default=AlphaPolicy.PRESERVE.value,
        help="RGBA alpha channel policy (default: preserve).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    args = parser.parse_args(argv)

    if not args.self_test and not args.input_path:
        parser.error("Provide an input_path or pass --self-test.")

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    try:
        config = IngestionConfig(
            pdf_dpi=args.dpi,
            orientation_policy=OrientationPolicy(args.orientation_policy),
            alpha_policy=AlphaPolicy(args.alpha_policy),
        )
        page_indices = [args.page] if args.page is not None else None

        if args.self_test:
            with tempfile.TemporaryDirectory(prefix="miras_p01_smoke_") as tmp_dir:
                png_path, pdf_path = _create_self_test_fixtures(Path(tmp_dir))
                docs = [
                    load_document(png_path, page_indices=page_indices, config=config).to_metadata_dict(),
                    load_document(pdf_path, page_indices=page_indices, config=config).to_metadata_dict(),
                ]
            if args.json:
                print(sanitize_text(json.dumps({"self_test": True, "documents": docs}, indent=2)))
            else:
                print(sanitize_text("=== MIRAS OCR P01 Ingestion Self-Test ==="))
                for doc_payload in docs:
                    print(sanitize_text(_format_document_text(doc_payload)))
            return 0

        doc_payload = load_document(
            args.input_path,
            page_indices=page_indices,
            config=config,
        ).to_metadata_dict()

        if args.json:
            print(sanitize_text(json.dumps(doc_payload, indent=2)))
        else:
            print(sanitize_text(_format_document_text(doc_payload)))
        return 0

    except IngestionError as exc:
        print(sanitize_text(f"IngestionError ({type(exc).__name__}): {exc}"), file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover
        print(sanitize_text(f"UnexpectedError ({type(exc).__name__}): {exc}"), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
