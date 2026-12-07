"""Data contracts, enums, and configuration dataclasses for MIRAS OCR ingestion."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Literal

import numpy as np

from src.ingestion.exceptions import (
    InvalidConfigurationError,
    InvalidDimensionsError,
    InvalidPageIndexError,
    UnsupportedColorModeError,
)


class SourceFormat(str, Enum):
    """Supported input container formats for Phase P01 ingestion."""

    PNG = "PNG"
    JPEG = "JPEG"
    TIFF = "TIFF"
    BMP = "BMP"
    PDF = "PDF"


class ColorMode(str, Enum):
    """Canonical internal image color modes exposed to later phases."""

    GRAY = "GRAY"
    RGB = "RGB"
    RGBA = "RGBA"


class OrientationPolicy(str, Enum):
    """Policy controlling whether EXIF orientation tags are applied on load."""

    APPLY_EXIF = "apply_exif"
    IGNORE_EXIF = "ignore_exif"


class AlphaPolicy(str, Enum):
    """Policy controlling how 4-channel RGBA images with alpha are handled."""

    PRESERVE = "preserve"
    REJECT = "reject"


class PdfColorSpace(str, Enum):
    """Target color space when rasterizing PDF pages via PyMuPDF."""

    RGB = "RGB"
    GRAY = "GRAY"
    RGBA = "RGBA"


def _require_positive_int(name: str, value: Any) -> int:
    """Validate that ``value`` is a positive integer (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise InvalidConfigurationError(
            f"Configuration field '{name}' must be a positive integer; got {value!r}."
        )
    return value


@dataclass(frozen=True)
class IngestionLimits:
    """Configurable safety caps preventing memory exhaustion on large files."""

    max_file_size_bytes: int = 200 * 1024 * 1024
    max_page_count: int = 500
    max_dimension_px: int = 12_000
    max_pixels_per_page: int = 80_000_000
    max_total_pixel_bytes: int = 512 * 1024 * 1024
    min_pdf_dpi: int = 72
    max_pdf_dpi: int = 1200

    def __post_init__(self) -> None:
        _require_positive_int("max_file_size_bytes", self.max_file_size_bytes)
        _require_positive_int("max_page_count", self.max_page_count)
        _require_positive_int("max_dimension_px", self.max_dimension_px)
        _require_positive_int("max_pixels_per_page", self.max_pixels_per_page)
        _require_positive_int("max_total_pixel_bytes", self.max_total_pixel_bytes)
        min_dpi = _require_positive_int("min_pdf_dpi", self.min_pdf_dpi)
        max_dpi = _require_positive_int("max_pdf_dpi", self.max_pdf_dpi)
        if min_dpi > max_dpi:
            raise InvalidConfigurationError(
                f"min_pdf_dpi ({min_dpi}) cannot exceed max_pdf_dpi ({max_dpi})."
            )


@dataclass(frozen=True)
class IngestionConfig:
    """Per-job configuration for image decoding and PDF rasterization."""

    pdf_dpi: int = 300
    pdf_color_space: PdfColorSpace = PdfColorSpace.RGB
    orientation_policy: OrientationPolicy = OrientationPolicy.APPLY_EXIF
    alpha_policy: AlphaPolicy = AlphaPolicy.PRESERVE
    limits: IngestionLimits = field(default_factory=IngestionLimits)

    def __post_init__(self) -> None:
        if not isinstance(self.limits, IngestionLimits):
            raise InvalidConfigurationError(
                f"limits must be an IngestionLimits instance; got {type(self.limits).__name__}."
            )
        if not isinstance(self.pdf_color_space, PdfColorSpace):
            raise InvalidConfigurationError(
                f"Invalid pdf_color_space: {self.pdf_color_space!r}."
            )
        if not isinstance(self.orientation_policy, OrientationPolicy):
            raise InvalidConfigurationError(
                f"Invalid orientation_policy: {self.orientation_policy!r}."
            )
        if not isinstance(self.alpha_policy, AlphaPolicy):
            raise InvalidConfigurationError(
                f"Invalid alpha_policy: {self.alpha_policy!r}."
            )
        dpi = _require_positive_int("pdf_dpi", self.pdf_dpi)
        if dpi < self.limits.min_pdf_dpi or dpi > self.limits.max_pdf_dpi:
            raise InvalidConfigurationError(
                f"pdf_dpi ({dpi}) must be within [{self.limits.min_pdf_dpi}, {self.limits.max_pdf_dpi}]."
            )


@dataclass(frozen=True)
class DpiInfo:
    """Resolution and PDF rasterization provenance metadata for a loaded page."""

    dpi_x: float | None
    dpi_y: float | None
    dpi_source: Literal["embedded_metadata", "pdf_rasterization", "unknown"]
    is_rasterized_pdf: bool
    pdf_page_width_pt: float | None = None
    pdf_page_height_pt: float | None = None
    pdf_source_mode: Literal["scanned_image", "native_text", "mixed", "empty_or_vector"] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert resolution metadata to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class OrientationInfo:
    """Recorded orientation metadata and applied transform for a loaded page."""

    policy: OrientationPolicy
    raw_exif_orientation: int | None
    pdf_rotation_degrees: int | None
    orientation_applied: bool
    applied_transform: str

    def to_dict(self) -> dict[str, Any]:
        """Convert orientation metadata to a JSON-serializable dictionary."""
        payload = asdict(self)
        payload["policy"] = self.policy.value
        return payload


_EXPECTED_COLOR_LAYOUT: dict[ColorMode, tuple[int, str, int]] = {
    ColorMode.GRAY: (1, "GRAY", 2),
    ColorMode.RGB: (3, "RGB", 3),
    ColorMode.RGBA: (4, "RGBA", 3),
}


@dataclass(frozen=True)
class IngestedPage:
    """Canonical immutable page representation passed from ingestion to later phases."""

    image: np.ndarray
    width: int
    height: int
    color_mode: ColorMode
    channel_count: int
    channel_order: str
    source_file_name: str
    source_sha256: str
    source_format: SourceFormat
    page_index: int
    total_page_count: int
    dpi_info: DpiInfo
    orientation_info: OrientationInfo
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.image, np.ndarray):
            raise TypeError(f"image must be a numpy.ndarray; got {type(self.image).__name__}.")
        if self.image.dtype != np.uint8:
            raise UnsupportedColorModeError(
                f"IngestedPage image dtype must be uint8; got {self.image.dtype}."
            )
        if self.width <= 0 or self.height <= 0:
            raise InvalidDimensionsError(
                f"Page dimensions must be positive; got width={self.width}, height={self.height}."
            )
        if self.color_mode not in _EXPECTED_COLOR_LAYOUT:
            raise UnsupportedColorModeError(f"Unsupported ColorMode: {self.color_mode!r}.")

        exp_channels, exp_order, exp_ndim = _EXPECTED_COLOR_LAYOUT[self.color_mode]
        if self.channel_count != exp_channels or self.channel_order != exp_order:
            raise UnsupportedColorModeError(
                f"ColorMode {self.color_mode.value} requires channel_count={exp_channels} and "
                f"channel_order={exp_order!r}; got channel_count={self.channel_count}, "
                f"channel_order={self.channel_order!r}."
            )

        expected_shape = (
            (self.height, self.width)
            if exp_ndim == 2
            else (self.height, self.width, exp_channels)
        )
        if self.image.shape != expected_shape:
            raise InvalidDimensionsError(
                f"Image array shape {self.image.shape} does not match expected shape {expected_shape}."
            )

        if self.total_page_count <= 0 or self.page_index < 0 or self.page_index >= self.total_page_count:
            raise InvalidPageIndexError(
                f"page_index {self.page_index} is invalid for total_page_count={self.total_page_count}."
            )

        arr = self.image
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
            object.__setattr__(self, "image", arr)
        arr.setflags(write=False)

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of page metadata without raw pixel data."""
        return {
            "source_file_name": self.source_file_name,
            "source_sha256": self.source_sha256,
            "source_format": self.source_format.value,
            "page_index": self.page_index,
            "total_page_count": self.total_page_count,
            "width": self.width,
            "height": self.height,
            "color_mode": self.color_mode.value,
            "channel_count": self.channel_count,
            "channel_order": self.channel_order,
            "array_shape": list(self.image.shape),
            "array_dtype": str(self.image.dtype),
            "memory_bytes": int(self.image.nbytes),
            "pixel_min": int(self.image.min()),
            "pixel_max": int(self.image.max()),
            "dpi_info": self.dpi_info.to_dict(),
            "orientation_info": self.orientation_info.to_dict(),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class DocumentMetadata:
    """Lightweight document-level metadata obtained without decoding every page."""

    source_file_name: str
    source_format: SourceFormat
    source_sha256: str
    file_size_bytes: int
    total_page_count: int
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Convert document metadata to a JSON-serializable dictionary."""
        return {
            "source_file_name": self.source_file_name,
            "source_format": self.source_format.value,
            "source_sha256": self.source_sha256,
            "file_size_bytes": self.file_size_bytes,
            "total_page_count": self.total_page_count,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class IngestedDocument:
    """Full document ingestion bundle containing document metadata and loaded pages."""

    metadata: DocumentMetadata
    pages: tuple[IngestedPage, ...]

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of document and page metadata."""
        return {
            "metadata": self.metadata.to_dict(),
            "pages": [page.to_metadata_dict() for page in self.pages],
        }


def inspect_rgba_alpha_warning(image_array: np.ndarray) -> str:
    """Build an explicit warning describing how an RGBA alpha channel was preserved."""
    min_alpha = int(image_array[:, :, 3].min())
    if min_alpha < 255:
        return (
            f"alpha_channel_present: 4-channel RGBA image contains non-opaque pixels "
            f"(min_alpha={min_alpha}); alpha preserved unchanged for downstream processing."
        )
    return (
        "alpha_channel_present: 4-channel RGBA image preserved unchanged "
        "(all pixels opaque, alpha=255)."
    )
