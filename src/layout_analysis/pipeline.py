"""Unified Phase P03 document layout and line-segmentation pipeline."""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING

import numpy as np

from src.image_processing.models import ImageMode, PreprocessingImage
from src.layout_analysis.binarization import prepare_segmentation_workspace
from src.layout_analysis.connected_components import (
    classify_components,
    extract_connected_components,
)
from src.layout_analysis.exceptions import InvalidLayoutConfigError
from src.layout_analysis.lines import segment_lines_in_regions
from src.layout_analysis.models import LayoutConfig, PageLayoutResult
from src.layout_analysis.reading_order import solve_reading_order
from src.layout_analysis.regions import detect_page_regions, subdivide_paragraphs

if TYPE_CHECKING:
    from src.ingestion.models import IngestedPage


def _extract_raw_buffer(input_data: IngestedPage | PreprocessingImage | np.ndarray) -> np.ndarray | None:
    from src.ingestion.models import IngestedPage

    if isinstance(input_data, IngestedPage):
        return input_data.image
    if isinstance(input_data, PreprocessingImage):
        return input_data.data
    if isinstance(input_data, np.ndarray):
        return input_data
    return None


class LayoutPipeline:
    """Configurable, immutable end-to-end Phase P03 layout and line-segmentation runner."""

    def __init__(self, config: LayoutConfig | None = None) -> None:
        if config is None:
            self.config = LayoutConfig()
        elif isinstance(config, LayoutConfig):
            self.config = config
        else:
            raise InvalidLayoutConfigError(
                f"config must be a LayoutConfig; got {type(config).__name__}."
            )

    def run(
        self,
        input_data: IngestedPage | PreprocessingImage | np.ndarray,
        *,
        input_mode: ImageMode | None = None,
        document_id: str | None = None,
        page_id: str | None = None,
        page_index: int | None = None,
        original_page_override: IngestedPage | PreprocessingImage | np.ndarray | None = None,
    ) -> PageLayoutResult:
        """Segment a page into traced regions, ordered streams, and unmirrored line crops."""
        raw_ref = _extract_raw_buffer(input_data)
        raw_sha_before = (
            sha256(np.ascontiguousarray(raw_ref).tobytes()).hexdigest()
            if raw_ref is not None
            else None
        )

        ws = prepare_segmentation_workspace(
            input_data,
            self.config,
            input_mode=input_mode,
            original_page_override=original_page_override,
        )

        resolved_page_index = (
            page_index
            if page_index is not None
            else (ws.original_image.page_index if ws.original_image.page_index is not None else 0)
        )
        resolved_page_id = page_id or f"page_{resolved_page_index:04d}"

        label_map, raw_components = extract_connected_components(
            ws.fg_mask,
            connectivity=self.config.connectivity,
            coordinate_frame=ws.coordinate_transform.working_frame,
        )
        classified_components, comp_summary = classify_components(
            raw_components,
            ws.fg_mask,
            ws.fg_mask.shape,
            self.config,
        )

        region_drafts, region_warnings = detect_page_regions(
            classified_components,
            label_map,
            ws.fg_mask.shape,
            resolved_page_index,
            self.config,
            ws.coordinate_transform,
            comp_summary.median_body_height_px,
        )

        regions_with_lines, lines = segment_lines_in_regions(
            region_drafts,
            label_map,
            ws.crop_source_image,
            ws.fg_mask,
            self.config,
            ws.coordinate_transform,
            comp_summary.median_body_height_px,
        )

        regions_para, lines_para = subdivide_paragraphs(
            regions_with_lines,
            lines,
            self.config,
            ws.coordinate_transform,
            comp_summary.median_body_height_px,
        )

        ordered_regions, ordered_lines, ro_graph, needs_review, review_reasons = solve_reading_order(
            regions_para,
            lines_para,
            self.config,
        )

        all_warnings: list[str] = list(ws.warnings) + list(region_warnings)
        for ln in ordered_lines:
            all_warnings.extend(ln.quality.warnings)
        for rg in ordered_regions:
            all_warnings.extend(rg.quality.warnings)

        if raw_ref is not None and raw_sha_before is not None:
            raw_sha_after = sha256(np.ascontiguousarray(raw_ref).tobytes()).hexdigest()
            if raw_sha_after != raw_sha_before:  # pragma: no cover
                raise RuntimeError("Input pixel buffer was unexpectedly mutated during LayoutPipeline.run().")

        return PageLayoutResult(
            schema_version="p03_page_layout_v1",
            document_id=document_id,
            page_id=resolved_page_id,
            page_index=resolved_page_index,
            profile_id=self.config.profile_id,
            reading_direction=self.config.reading_direction,
            config_name=self.config.config_name,
            source_file_name=ws.original_image.source_file_name,
            source_sha256=ws.original_image.source_sha256,
            binarization_provenance=ws.binarization_provenance,
            coordinate_transform=ws.coordinate_transform,
            component_summary=comp_summary,
            regions=ordered_regions,
            lines=ordered_lines,
            reading_order_graph=ro_graph,
            requires_manual_review=needs_review,
            manual_review_reasons=review_reasons,
            warnings=tuple(dict.fromkeys(all_warnings)),
            original_image=ws.original_image,
            working_image=ws.working_image,
            segmentation_mask=ws.segmentation_mask,
            classified_components=classified_components,
        )


def segment_page_layout(
    input_data: IngestedPage | PreprocessingImage | np.ndarray,
    config: LayoutConfig | None = None,
    *,
    input_mode: ImageMode | None = None,
    document_id: str | None = None,
    page_id: str | None = None,
    page_index: int | None = None,
    original_page_override: IngestedPage | PreprocessingImage | np.ndarray | None = None,
) -> PageLayoutResult:
    """Convenience entry point to run Phase P03 layout analysis and line segmentation."""
    return LayoutPipeline(config=config).run(
        input_data,
        input_mode=input_mode,
        document_id=document_id,
        page_id=page_id,
        page_index=page_index,
        original_page_override=original_page_override,
    )
