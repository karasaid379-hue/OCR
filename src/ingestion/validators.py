"""Pre-flight validation, filename sanitization, hashing, and limit guards."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

from src.ingestion.exceptions import (
    CorruptDocumentError,
    EmptyFileError,
    InvalidDimensionsError,
    InvalidPageIndexError,
    ResourceLimitExceededError,
    SourceFileNotFoundError,
    UnsupportedFormatError,
)
from src.ingestion.models import IngestionLimits, SourceFormat

EXTENSION_TO_FORMAT: dict[str, SourceFormat] = {
    ".png": SourceFormat.PNG,
    ".jpg": SourceFormat.JPEG,
    ".jpeg": SourceFormat.JPEG,
    ".tif": SourceFormat.TIFF,
    ".tiff": SourceFormat.TIFF,
    ".bmp": SourceFormat.BMP,
    ".pdf": SourceFormat.PDF,
}

_UNSAFE_FILENAME_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class ValidatedSourceFile:
    """Validated read-only file handle attributes computed before decoding."""

    path: Path
    source_file_name: str
    source_format: SourceFormat
    file_size_bytes: int
    source_sha256: str


def sanitize_filename(path: str | Path) -> str:
    """Return a privacy-safe basename stripped of parent folders and unsafe characters."""
    raw = str(path).replace("\\", "/")
    basename = raw.rsplit("/", 1)[-1]
    cleaned = _UNSAFE_FILENAME_CHARS_RE.sub("_", basename).strip("._ ")
    if not cleaned:
        return "unnamed_file"
    return cleaned[:128]


def compute_file_sha256(path: Path) -> str:
    """Compute the hexadecimal SHA-256 checksum of ``path`` using read-only chunks."""
    digest = sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65_536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def validate_source_file(path: str | Path, limits: IngestionLimits) -> ValidatedSourceFile:
    """Verify file existence, extension allowlist, size bounds, and compute SHA-256."""
    resolved = Path(path)
    safe_name = sanitize_filename(resolved)

    if not resolved.exists():
        raise SourceFileNotFoundError(f"Input file does not exist: '{safe_name}'.")
    if not resolved.is_file():
        raise SourceFileNotFoundError(f"Input path is not a regular file: '{safe_name}'.")

    suffix = resolved.suffix.lower()
    if suffix not in EXTENSION_TO_FORMAT:
        supported = ", ".join(sorted(EXTENSION_TO_FORMAT))
        raise UnsupportedFormatError(
            f"Unsupported file extension '{suffix or '<none>'}' for '{safe_name}'. "
            f"Supported extensions: {supported}."
        )

    file_size = resolved.stat().st_size
    if file_size == 0:
        raise EmptyFileError(f"Input file is empty (0 bytes): '{safe_name}'.")
    if file_size > limits.max_file_size_bytes:
        raise ResourceLimitExceededError(
            f"File '{safe_name}' is {file_size} bytes, exceeding max_file_size_bytes "
            f"({limits.max_file_size_bytes} bytes)."
        )

    return ValidatedSourceFile(
        path=resolved,
        source_file_name=safe_name,
        source_format=EXTENSION_TO_FORMAT[suffix],
        file_size_bytes=file_size,
        source_sha256=compute_file_sha256(resolved),
    )


def validate_dimensions(
    width: int,
    height: int,
    limits: IngestionLimits,
    context: str = "",
) -> None:
    """Validate positive image/page dimensions and enforce pixel caps without downsampling."""
    prefix = f"{context}: " if context else ""
    if width <= 0 or height <= 0:
        raise InvalidDimensionsError(
            f"{prefix}Dimensions must be positive (> 0); got width={width}, height={height}."
        )
    if width > limits.max_dimension_px or height > limits.max_dimension_px:
        raise ResourceLimitExceededError(
            f"{prefix}Dimensions {width}x{height} exceed max_dimension_px "
            f"({limits.max_dimension_px}). Silent downsampling is disabled."
        )
    total_pixels = width * height
    if total_pixels > limits.max_pixels_per_page:
        raise ResourceLimitExceededError(
            f"{prefix}Pixel count {total_pixels} ({width}x{height}) exceeds "
            f"max_pixels_per_page ({limits.max_pixels_per_page}). Silent downsampling is disabled."
        )


def validate_page_count(total_pages: int, limits: IngestionLimits, context: str = "") -> None:
    """Validate that a document has at least one page and stays within max_page_count."""
    prefix = f"{context}: " if context else ""
    if total_pages <= 0:
        raise CorruptDocumentError(f"{prefix}Document contains no readable pages (count={total_pages}).")
    if total_pages > limits.max_page_count:
        raise ResourceLimitExceededError(
            f"{prefix}Document page count {total_pages} exceeds max_page_count "
            f"({limits.max_page_count})."
        )


def validate_page_index(page_index: int, total_pages: int) -> int:
    """Validate a 0-based page index against ``total_pages``."""
    if isinstance(page_index, bool) or not isinstance(page_index, int):
        raise InvalidPageIndexError(
            f"page_index must be an integer; got {type(page_index).__name__}."
        )
    if page_index < 0 or page_index >= total_pages:
        raise InvalidPageIndexError(
            f"page_index {page_index} is out of range for document with {total_pages} page(s) "
            f"(valid range: 0..{total_pages - 1})."
        )
    return page_index


def resolve_page_indices(
    page_indices: Sequence[int] | None,
    total_pages: int,
) -> tuple[int, ...]:
    """Validate and resolve requested page indices (defaults to all pages in order)."""
    if page_indices is None:
        return tuple(range(total_pages))
    if isinstance(page_indices, (str, bytes)) or not isinstance(page_indices, Sequence):
        raise InvalidPageIndexError(
            f"page_indices must be a sequence of integers; got {type(page_indices).__name__}."
        )
    if len(page_indices) == 0:
        raise InvalidPageIndexError("page_indices cannot be empty.")
    return tuple(validate_page_index(idx, total_pages) for idx in page_indices)
