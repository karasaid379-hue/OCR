"""UI-independent public ingestion service for images and PDFs."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import logging
from pathlib import Path

from src.ingestion.exceptions import InvalidConfigurationError, ResourceLimitExceededError
from src.ingestion.image_loader import (
    inspect_image_document,
    iter_image_pages,
    prepare_image_page_indices,
)
from src.ingestion.models import (
    DocumentMetadata,
    IngestedDocument,
    IngestedPage,
    IngestionConfig,
    SourceFormat,
)
from src.ingestion.pdf_loader import (
    inspect_pdf_document,
    iter_pdf_pages,
    prepare_pdf_page_indices,
)
from src.ingestion.validators import validate_page_index, validate_source_file

LOGGER = logging.getLogger("miras_ocr.ingestion.service")


def _resolve_config(config: IngestionConfig | None) -> IngestionConfig:
    """Return the provided IngestionConfig or construct default configuration."""
    if config is None:
        return IngestionConfig()
    if not isinstance(config, IngestionConfig):
        raise InvalidConfigurationError(
            f"config must be an IngestionConfig instance; got {type(config).__name__}."
        )
    return config


def inspect_document(
    path: str | Path,
    config: IngestionConfig | None = None,
) -> DocumentMetadata:
    """Validate and inspect document-level metadata without decoding full pixel arrays."""
    cfg = _resolve_config(config)
    validated = validate_source_file(path, cfg.limits)
    if validated.source_format == SourceFormat.PDF:
        return inspect_pdf_document(validated, cfg)
    return inspect_image_document(validated, cfg)


def iter_document_pages(
    path: str | Path,
    page_indices: Sequence[int] | None = None,
    config: IngestionConfig | None = None,
) -> Iterator[IngestedPage]:
    """Validate eagerly and stream requested pages one by one as IngestedPage objects."""
    cfg = _resolve_config(config)
    validated = validate_source_file(path, cfg.limits)

    if validated.source_format == SourceFormat.PDF:
        total_pages, resolved_indices = prepare_pdf_page_indices(validated, page_indices, cfg)
        return iter_pdf_pages(validated, resolved_indices, total_pages, cfg)

    total_pages, resolved_indices = prepare_image_page_indices(validated, page_indices, cfg)
    return iter_image_pages(validated, resolved_indices, total_pages, cfg)


def load_page(
    path: str | Path,
    page_index: int = 0,
    config: IngestionConfig | None = None,
) -> IngestedPage:
    """Load or rasterize a single 0-based page from an image or PDF file."""
    cfg = _resolve_config(config)
    if isinstance(page_index, bool) or not isinstance(page_index, int):
        validate_page_index(page_index, 1)  # Raises InvalidPageIndexError consistently
    pages = iter_document_pages(path, page_indices=(page_index,), config=cfg)
    return next(pages)


def load_document(
    path: str | Path,
    page_indices: Sequence[int] | None = None,
    config: IngestionConfig | None = None,
) -> IngestedDocument:
    """Load selected (or all) pages into memory while enforcing max_total_pixel_bytes."""
    cfg = _resolve_config(config)
    metadata = inspect_document(path, config=cfg)

    loaded_pages: list[IngestedPage] = []
    cumulative_bytes = 0
    for page in iter_document_pages(path, page_indices=page_indices, config=cfg):
        cumulative_bytes += int(page.image.nbytes)
        if cumulative_bytes > cfg.limits.max_total_pixel_bytes:
            raise ResourceLimitExceededError(
                f"Cumulative in-memory pixel buffer ({cumulative_bytes} bytes) for "
                f"'{metadata.source_file_name}' exceeds max_total_pixel_bytes "
                f"({cfg.limits.max_total_pixel_bytes} bytes). Use iter_document_pages() "
                "or pass a smaller page_indices subset."
            )
        loaded_pages.append(page)

    LOGGER.info(
        "Ingested '%s' (%s): %d/%d page(s) loaded (%d pixel bytes).",
        metadata.source_file_name,
        metadata.source_format.value,
        len(loaded_pages),
        metadata.total_page_count,
        cumulative_bytes,
    )
    return IngestedDocument(metadata=metadata, pages=tuple(loaded_pages))
