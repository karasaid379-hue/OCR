"""PyMuPDF-based PDF validator and configurable-DPI page rasterizer."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import logging
import math
from typing import Literal

import numpy as np
import pymupdf

from src.ingestion.exceptions import (
    CorruptDocumentError,
    EmptyFileError,
    EncryptedDocumentError,
    IngestionError,
    InvalidDimensionsError,
    UnsupportedColorModeError,
    UnsupportedFormatError,
)
from src.ingestion.models import (
    AlphaPolicy,
    ColorMode,
    DocumentMetadata,
    DpiInfo,
    IngestedPage,
    IngestionConfig,
    OrientationInfo,
    PdfColorSpace,
    inspect_rgba_alpha_warning,
)
from src.ingestion.validators import (
    ValidatedSourceFile,
    resolve_page_indices,
    validate_dimensions,
    validate_page_count,
)

LOGGER = logging.getLogger("miras_ocr.ingestion.pdf_loader")

_KNOWN_NON_PDF_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "PNG"),
    (b"\xff\xd8\xff", "JPEG"),
    (b"GIF87a", "GIF"),
    (b"GIF89a", "GIF"),
    (b"BM", "BMP"),
    (b"II*\x00", "TIFF"),
    (b"MM\x00*", "TIFF"),
)


def _check_pdf_header(validated: ValidatedSourceFile) -> None:
    """Verify the file begins with a valid %PDF- signature rather than another format."""
    with validated.path.open("rb") as handle:
        header = handle.read(1024)

    if b"%PDF-" in header:
        return

    for sig, fmt_name in _KNOWN_NON_PDF_SIGNATURES:
        if header.startswith(sig):
            raise UnsupportedFormatError(
                f"File '{validated.source_file_name}' has '.pdf' extension, but its header "
                f"matches {fmt_name}. Silent reinterpretation is disabled."
            )
    if header.startswith(b"RIFF") and b"WEBP" in header[:16]:
        raise UnsupportedFormatError(
            f"File '{validated.source_file_name}' has '.pdf' extension, but its header "
            "matches WEBP. Silent reinterpretation is disabled."
        )

    raise CorruptDocumentError(
        f"File '{validated.source_file_name}' is missing a valid '%PDF-' header and appears corrupt."
    )


@contextmanager
def _open_verified_pdf(validated: ValidatedSourceFile) -> Iterator[pymupdf.Document]:
    """Open a PDF document read-only with PyMuPDF and reject encrypted/corrupt documents."""
    _check_pdf_header(validated)
    doc: pymupdf.Document | None = None
    try:
        doc = pymupdf.open(str(validated.path), filetype="pdf")
    except pymupdf.EmptyFileError as exc:
        raise EmptyFileError(f"PDF file is empty: '{validated.source_file_name}'.") from exc
    except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as exc:
        raise CorruptDocumentError(
            f"Failed to parse PDF '{validated.source_file_name}': {exc}"
        ) from exc

    try:
        if doc.needs_pass or doc.is_encrypted:
            raise EncryptedDocumentError(
                f"PDF '{validated.source_file_name}' is encrypted or password-protected; "
                "decrypt it explicitly before ingestion."
            )
        yield doc
    finally:
        doc.close()


def _detect_pdf_source_mode(
    page: pymupdf.Page,
) -> Literal["scanned_image", "native_text", "mixed", "empty_or_vector"]:
    """Inspect embedded text vs embedded image presence without performing any OCR."""
    has_text = bool(page.get_text("text").strip())
    has_images = len(page.get_images(full=False)) > 0
    if has_text and has_images:
        return "mixed"
    if has_text:
        return "native_text"
    if has_images:
        return "scanned_image"
    return "empty_or_vector"


def _resolve_pdf_raster_target(
    config: IngestionConfig,
) -> tuple[pymupdf.Colorspace, bool, ColorMode, int, str]:
    """Map PdfColorSpace + AlphaPolicy to PyMuPDF get_pixmap options and canonical layout."""
    if config.pdf_color_space == PdfColorSpace.GRAY:
        return pymupdf.csGRAY, False, ColorMode.GRAY, 1, "GRAY"
    if config.pdf_color_space == PdfColorSpace.RGB:
        return pymupdf.csRGB, False, ColorMode.RGB, 3, "RGB"
    if config.pdf_color_space == PdfColorSpace.RGBA:
        if config.alpha_policy == AlphaPolicy.REJECT:
            raise UnsupportedColorModeError(
                "PdfColorSpace.RGBA cannot be used when AlphaPolicy.REJECT is configured."
            )
        return pymupdf.csRGB, True, ColorMode.RGBA, 4, "RGBA"
    raise UnsupportedColorModeError(f"Unsupported PdfColorSpace: {config.pdf_color_space!r}.")


def inspect_pdf_document(
    validated: ValidatedSourceFile,
    config: IngestionConfig,
) -> DocumentMetadata:
    """Inspect PDF metadata and page count without rasterizing page bitmaps."""
    with _open_verified_pdf(validated) as doc:
        total_pages = len(doc)
        validate_page_count(total_pages, config.limits, context=validated.source_file_name)
        return DocumentMetadata(
            source_file_name=validated.source_file_name,
            source_format=validated.source_format,
            source_sha256=validated.source_sha256,
            file_size_bytes=validated.file_size_bytes,
            total_page_count=total_pages,
        )


def prepare_pdf_page_indices(
    validated: ValidatedSourceFile,
    page_indices: Sequence[int] | None,
    config: IngestionConfig,
) -> tuple[int, tuple[int, ...]]:
    """Open PDF briefly to validate page count and resolve requested page indices."""
    with _open_verified_pdf(validated) as doc:
        total_pages = len(doc)
        validate_page_count(total_pages, config.limits, context=validated.source_file_name)
        resolved = resolve_page_indices(page_indices, total_pages)
        return total_pages, resolved


def _rasterize_pdf_page(
    page: pymupdf.Page,
    validated: ValidatedSourceFile,
    page_index: int,
    total_pages: int,
    config: IngestionConfig,
) -> IngestedPage:
    """Rasterize one PDF page at configured DPI into a read-only uint8 IngestedPage."""
    rect = page.rect
    width_pt = float(rect.width)
    height_pt = float(rect.height)
    if not math.isfinite(width_pt) or not math.isfinite(height_pt) or width_pt <= 0.0 or height_pt <= 0.0:
        raise InvalidDimensionsError(
            f"{validated.source_file_name}[page={page_index}]: PDF page has invalid MediaBox/CropBox "
            f"dimensions ({width_pt}x{height_pt} pt)."
        )

    est_width = math.ceil(width_pt * config.pdf_dpi / 72.0)
    est_height = math.ceil(height_pt * config.pdf_dpi / 72.0)
    validate_dimensions(
        est_width,
        est_height,
        config.limits,
        context=f"{validated.source_file_name}[page={page_index}]@{config.pdf_dpi}dpi",
    )

    cs, use_alpha, color_mode, channel_count, channel_order = _resolve_pdf_raster_target(config)

    try:
        source_mode = _detect_pdf_source_mode(page)
        pix = page.get_pixmap(dpi=config.pdf_dpi, colorspace=cs, alpha=use_alpha)
    except IngestionError:
        raise
    except (RuntimeError, ValueError, MemoryError) as exc:
        raise CorruptDocumentError(
            f"Failed to rasterize '{validated.source_file_name}' page {page_index}: {exc}"
        ) from exc

    validate_dimensions(
        pix.width,
        pix.height,
        config.limits,
        context=f"{validated.source_file_name}[page={page_index}]",
    )
    if pix.n != channel_count:
        raise CorruptDocumentError(
            f"Rasterized pixmap channel mismatch in '{validated.source_file_name}' page {page_index}: "
            f"expected {channel_count}, got {pix.n}."
        )

    raw_bytes = pix.samples
    if pix.stride == pix.width * pix.n:
        flat = np.frombuffer(raw_bytes, dtype=np.uint8)
        if channel_count == 1:
            arr = flat.reshape((pix.height, pix.width)).copy()
        else:
            arr = flat.reshape((pix.height, pix.width, channel_count)).copy()
    else:
        strided = np.ndarray(
            shape=(pix.height, pix.width, channel_count),
            dtype=np.uint8,
            buffer=raw_bytes,
            strides=(pix.stride, channel_count, 1),
        )
        arr = (strided[:, :, 0] if channel_count == 1 else strided).copy()

    warnings: list[str] = []
    if color_mode == ColorMode.RGBA:
        warnings.append(inspect_rgba_alpha_warning(arr))

    arr.setflags(write=False)

    pdf_rotation = int(page.rotation)
    orientation_info = OrientationInfo(
        policy=config.orientation_policy,
        raw_exif_orientation=None,
        pdf_rotation_degrees=pdf_rotation,
        orientation_applied=(pdf_rotation != 0),
        applied_transform=f"pdf_rotate_{pdf_rotation}" if pdf_rotation != 0 else "none",
    )
    dpi_info = DpiInfo(
        dpi_x=float(config.pdf_dpi),
        dpi_y=float(config.pdf_dpi),
        dpi_source="pdf_rasterization",
        is_rasterized_pdf=True,
        pdf_page_width_pt=round(width_pt, 4),
        pdf_page_height_pt=round(height_pt, 4),
        pdf_source_mode=source_mode,
    )

    LOGGER.debug(
        "Rasterized PDF page %s[%d/%d] at %d DPI -> %dx%d %s (mode=%s)",
        validated.source_file_name,
        page_index,
        total_pages,
        config.pdf_dpi,
        pix.width,
        pix.height,
        color_mode.value,
        source_mode,
    )

    return IngestedPage(
        image=arr,
        width=pix.width,
        height=pix.height,
        color_mode=color_mode,
        channel_count=channel_count,
        channel_order=channel_order,
        source_file_name=validated.source_file_name,
        source_sha256=validated.source_sha256,
        source_format=validated.source_format,
        page_index=page_index,
        total_page_count=total_pages,
        dpi_info=dpi_info,
        orientation_info=orientation_info,
        warnings=tuple(warnings),
    )


def iter_pdf_pages(
    validated: ValidatedSourceFile,
    resolved_indices: tuple[int, ...],
    total_pages: int,
    config: IngestionConfig,
) -> Iterator[IngestedPage]:
    """Stream requested PDF pages rasterized at configured DPI as IngestedPage objects."""
    with _open_verified_pdf(validated) as doc:
        for page_index in resolved_indices:
            page = doc.load_page(page_index)
            yield _rasterize_pdf_page(
                page=page,
                validated=validated,
                page_index=page_index,
                total_pages=total_pages,
                config=config,
            )
