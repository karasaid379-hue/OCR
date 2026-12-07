"""Pillow-based image decoder for PNG, JPEG, TIFF (single/multi-page), and BMP."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import logging
import math
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.ingestion.exceptions import (
    CorruptDocumentError,
    IngestionError,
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
    OrientationPolicy,
    inspect_rgba_alpha_warning,
)
from src.ingestion.validators import (
    ValidatedSourceFile,
    resolve_page_indices,
    validate_dimensions,
    validate_page_count,
)

LOGGER = logging.getLogger("miras_ocr.ingestion.image_loader")

_EXIF_ORIENTATION_TAG = 0x0112
_TIFF_ORIENTATION_TAG = 274
_TIFF_X_RESOLUTION_TAG = 282
_TIFF_Y_RESOLUTION_TAG = 283
_TIFF_RESOLUTION_UNIT_TAG = 296

_EXIF_TRANSPOSE_MAP: dict[int, tuple[Image.Transpose | None, Image.Transpose | None, str, bool]] = {
    1: (None, None, "none", False),
    2: (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_LEFT_RIGHT, "exif_2_flip_horizontal", True),
    3: (Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_180, "exif_3_rot180", False),
    4: (Image.Transpose.FLIP_TOP_BOTTOM, Image.Transpose.FLIP_TOP_BOTTOM, "exif_4_flip_vertical", True),
    5: (Image.Transpose.TRANSPOSE, Image.Transpose.TRANSPOSE, "exif_5_transpose", True),
    6: (Image.Transpose.ROTATE_270, Image.Transpose.ROTATE_90, "exif_6_rot90_cw", False),
    7: (Image.Transpose.TRANSVERSE, Image.Transpose.TRANSVERSE, "exif_7_transverse", True),
    8: (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270, "exif_8_rot270_cw", False),
}

_MODE_MAP: dict[str, tuple[ColorMode, int, str]] = {
    "L": (ColorMode.GRAY, 1, "GRAY"),
    "RGB": (ColorMode.RGB, 3, "RGB"),
    "RGBA": (ColorMode.RGBA, 4, "RGBA"),
}


def _to_finite_positive_float(value: Any) -> float | None:
    """Convert Pillow/IFDRational DPI values to a finite positive float or None."""
    try:
        num = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not math.isfinite(num) or num <= 0.0:
        return None
    return round(num, 4)


def _extract_dpi_info(img: Image.Image) -> tuple[DpiInfo, list[str]]:
    """Extract embedded DPI metadata from Pillow info or TIFF tags without inventing DPI."""
    warnings: list[str] = []
    dpi_x: float | None = None
    dpi_y: float | None = None

    raw_dpi = img.info.get("dpi")
    if isinstance(raw_dpi, (tuple, list)) and len(raw_dpi) == 2:
        dpi_x = _to_finite_positive_float(raw_dpi[0])
        dpi_y = _to_finite_positive_float(raw_dpi[1])

    if (dpi_x is None or dpi_y is None) and hasattr(img, "tag_v2"):
        tags = img.tag_v2
        x_res = _to_finite_positive_float(tags.get(_TIFF_X_RESOLUTION_TAG))
        y_res = _to_finite_positive_float(tags.get(_TIFF_Y_RESOLUTION_TAG))
        unit = tags.get(_TIFF_RESOLUTION_UNIT_TAG, 2)
        if x_res is not None and y_res is not None and unit in (2, 3):
            scale = 2.54 if unit == 3 else 1.0
            dpi_x = round(x_res * scale, 4)
            dpi_y = round(y_res * scale, 4)

    if dpi_x is None or dpi_y is None:
        warnings.append(
            "missing_dpi_metadata: image does not declare valid embedded DPI; recorded as unknown."
        )
        return (
            DpiInfo(
                dpi_x=None,
                dpi_y=None,
                dpi_source="unknown",
                is_rasterized_pdf=False,
            ),
            warnings,
        )

    if abs(dpi_x - dpi_y) > 0.5:
        warnings.append(
            f"non_square_dpi: horizontal DPI ({dpi_x}) differs from vertical DPI ({dpi_y})."
        )

    return (
        DpiInfo(
            dpi_x=dpi_x,
            dpi_y=dpi_y,
            dpi_source="embedded_metadata",
            is_rasterized_pdf=False,
        ),
        warnings,
    )


def _extract_raw_exif_orientation(img: Image.Image) -> int | None:
    """Read raw EXIF or TIFF Orientation tag (0x0112 / 274) if present."""
    raw_val: Any = None
    try:
        exif = img.getexif()
        if exif:
            raw_val = exif.get(_EXIF_ORIENTATION_TAG)
    except Exception:
        raw_val = None

    if raw_val is None and hasattr(img, "tag_v2"):
        raw_val = img.tag_v2.get(_TIFF_ORIENTATION_TAG)

    if raw_val is None:
        return None
    try:
        return int(raw_val)
    except (TypeError, ValueError):
        return None


def _apply_orientation_policy(
    frame: Image.Image,
    raw_orientation: int | None,
    decoded_already_oriented: bool,
    policy: OrientationPolicy,
) -> tuple[Image.Image, OrientationInfo, list[str]]:
    """Apply or ignore EXIF orientation tags and record exact orientation provenance."""
    warnings: list[str] = []

    if raw_orientation is not None and raw_orientation not in _EXIF_TRANSPOSE_MAP:
        warnings.append(
            f"invalid_exif_orientation_tag: unrecognized EXIF orientation={raw_orientation}; "
            "pixels left unmodified."
        )
        return (
            frame,
            OrientationInfo(
                policy=policy,
                raw_exif_orientation=raw_orientation,
                pdf_rotation_degrees=None,
                orientation_applied=False,
                applied_transform="none",
            ),
            warnings,
        )

    if policy == OrientationPolicy.IGNORE_EXIF:
        transformed = frame
        if raw_orientation is not None and raw_orientation != 1:
            if decoded_already_oriented:
                _, inverse_op, _, _ = _EXIF_TRANSPOSE_MAP[raw_orientation]
                if inverse_op is not None:
                    transformed = frame.transpose(inverse_op)
            warnings.append(
                f"ignored_exif_orientation: EXIF orientation={raw_orientation} ignored per "
                "OrientationPolicy.IGNORE_EXIF."
            )
        return (
            transformed,
            OrientationInfo(
                policy=policy,
                raw_exif_orientation=raw_orientation,
                pdf_rotation_degrees=None,
                orientation_applied=False,
                applied_transform="none",
            ),
            warnings,
        )

    if raw_orientation is None or raw_orientation == 1:
        return (
            frame,
            OrientationInfo(
                policy=policy,
                raw_exif_orientation=raw_orientation,
                pdf_rotation_degrees=None,
                orientation_applied=False,
                applied_transform="none",
            ),
            warnings,
        )

    transpose_op, _, transform_name, is_mirror = _EXIF_TRANSPOSE_MAP[raw_orientation]
    if is_mirror:
        warnings.append(
            f"exif_mirror_transform_applied: EXIF orientation={raw_orientation} ({transform_name}) "
            "contains a horizontal/vertical mirror; verify scan orientation integrity for RTL/LTR text."
        )

    transformed = (
        frame
        if (decoded_already_oriented or transpose_op is None)
        else frame.transpose(transpose_op)
    )
    return (
        transformed,
        OrientationInfo(
            policy=policy,
            raw_exif_orientation=raw_orientation,
            pdf_rotation_degrees=None,
            orientation_applied=True,
            applied_transform=transform_name,
        ),
        warnings,
    )


class _OpenedPillowImage:
    """Context manager opening a Pillow Image over an explicit read-only file handle."""

    def __init__(self, validated: ValidatedSourceFile) -> None:
        self._validated = validated
        self._handle: Any = None
        self._img: Image.Image | None = None
        self._prev_max_pixels: int | None = None

    def __enter__(self) -> Image.Image:
        self._prev_max_pixels = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = None
        try:
            self._handle = self._validated.path.open("rb")
            self._img = Image.open(self._handle)
        except (UnidentifiedImageError, SyntaxError, OSError, ValueError) as exc:
            self.__exit__(type(exc), exc, exc.__traceback__)
            raise CorruptDocumentError(
                f"Failed to decode image '{self._validated.source_file_name}': {exc}"
            ) from exc

        actual_format = (self._img.format or "").upper()
        expected_format = self._validated.source_format.value
        if actual_format != expected_format:
            self.__exit__(None, None, None)
            raise UnsupportedFormatError(
                f"File '{self._validated.source_file_name}' has extension for {expected_format}, "
                f"but decoded container format is '{actual_format or 'UNKNOWN'}'. "
                "Silent reinterpretation is disabled."
            )
        return self._img

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            if self._img is not None:
                self._img.close()
        finally:
            self._img = None
            if self._handle is not None:
                self._handle.close()
                self._handle = None
            Image.MAX_IMAGE_PIXELS = self._prev_max_pixels


def inspect_image_document(
    validated: ValidatedSourceFile,
    config: IngestionConfig,
) -> DocumentMetadata:
    """Inspect image container metadata and frame count without decoding all pixels."""
    with _OpenedPillowImage(validated) as img:
        total_pages = int(getattr(img, "n_frames", 1))
        validate_page_count(total_pages, config.limits, context=validated.source_file_name)
        return DocumentMetadata(
            source_file_name=validated.source_file_name,
            source_format=validated.source_format,
            source_sha256=validated.source_sha256,
            file_size_bytes=validated.file_size_bytes,
            total_page_count=total_pages,
        )


def _decode_current_frame(
    img: Image.Image,
    validated: ValidatedSourceFile,
    page_index: int,
    total_pages: int,
    config: IngestionConfig,
) -> IngestedPage:
    """Validate and decode the currently sought Pillow image frame into an IngestedPage."""
    raw_width, raw_height = img.size
    validate_dimensions(
        raw_width,
        raw_height,
        config.limits,
        context=f"{validated.source_file_name}[page={page_index}]",
    )

    if img.mode not in _MODE_MAP:
        raise UnsupportedColorModeError(
            f"Image '{validated.source_file_name}' page {page_index} has unsupported Pillow color "
            f"mode '{img.mode}'. Supported modes are 'L' (GRAY), 'RGB', and 'RGBA'."
        )
    if img.mode == "RGBA" and config.alpha_policy == AlphaPolicy.REJECT:
        raise UnsupportedColorModeError(
            f"Image '{validated.source_file_name}' page {page_index} uses RGBA alpha channel, "
            "which is rejected under AlphaPolicy.REJECT."
        )

    dpi_info, warnings = _extract_dpi_info(img)
    raw_orientation = _extract_raw_exif_orientation(img)

    try:
        img.load()
        post_load_orientation = _extract_raw_exif_orientation(img)
        frame = img.copy()
    except (OSError, SyntaxError, ValueError, MemoryError) as exc:
        raise CorruptDocumentError(
            f"Corrupt image pixel data in '{validated.source_file_name}' page {page_index}: {exc}"
        ) from exc

    decoded_already_oriented = (
        raw_orientation is not None
        and raw_orientation != 1
        and post_load_orientation is None
    )

    try:
        frame, orientation_info, orient_warnings = _apply_orientation_policy(
            frame,
            raw_orientation,
            decoded_already_oriented,
            config.orientation_policy,
        )
        warnings.extend(orient_warnings)

        final_width, final_height = frame.size
        validate_dimensions(
            final_width,
            final_height,
            config.limits,
            context=f"{validated.source_file_name}[page={page_index}]",
        )

        color_mode, channel_count, channel_order = _MODE_MAP[frame.mode]
        arr = np.asarray(frame, dtype=np.uint8)
        if not arr.flags.c_contiguous or not arr.flags.owndata:
            arr = np.ascontiguousarray(arr, dtype=np.uint8).copy()

        if color_mode == ColorMode.RGBA:
            warnings.append(inspect_rgba_alpha_warning(arr))

        arr.setflags(write=False)
    finally:
        frame.close()

    LOGGER.debug(
        "Loaded image page %s[%d/%d]: %dx%d %s",
        validated.source_file_name,
        page_index,
        total_pages,
        final_width,
        final_height,
        color_mode.value,
    )

    return IngestedPage(
        image=arr,
        width=final_width,
        height=final_height,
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


def prepare_image_page_indices(
    validated: ValidatedSourceFile,
    page_indices: Sequence[int] | None,
    config: IngestionConfig,
) -> tuple[int, tuple[int, ...]]:
    """Open image briefly to validate frame count and resolve requested page indices."""
    with _OpenedPillowImage(validated) as img:
        total_pages = int(getattr(img, "n_frames", 1))
        validate_page_count(total_pages, config.limits, context=validated.source_file_name)
        resolved = resolve_page_indices(page_indices, total_pages)
        return total_pages, resolved


def iter_image_pages(
    validated: ValidatedSourceFile,
    resolved_indices: tuple[int, ...],
    total_pages: int,
    config: IngestionConfig,
) -> Iterator[IngestedPage]:
    """Stream requested frames from a validated image file as IngestedPage objects."""
    with _OpenedPillowImage(validated) as img:
        for page_index in resolved_indices:
            try:
                if total_pages > 1 or page_index > 0:
                    img.seek(page_index)
            except (EOFError, OSError, ValueError) as exc:
                raise CorruptDocumentError(
                    f"Failed to seek to page {page_index} in '{validated.source_file_name}': {exc}"
                ) from exc
            yield _decode_current_frame(
                img=img,
                validated=validated,
                page_index=page_index,
                total_pages=total_pages,
                config=config,
            )
