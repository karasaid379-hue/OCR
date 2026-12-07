"""Public API for MIRAS OCR Phase P03 (document layout analysis and line segmentation)."""

from __future__ import annotations

from src.layout_analysis.binarization import (
    SegmentationWorkspace,
    prepare_segmentation_workspace,
)
from src.layout_analysis.connected_components import (
    classify_components,
    extract_connected_components,
)
from src.layout_analysis.evaluation import (
    LayoutEvaluationReport,
    compute_bbox_iou,
    compute_polygon_mask_iou,
    evaluate_line_segmentation,
    rasterize_polygon_mask,
)
from src.layout_analysis.exceptions import (
    CoordinateTransformError,
    InvalidLayoutConfigError,
    InvalidLayoutInputError,
    LayoutExportOverwriteError,
    LayoutSegmentationError,
    SchemaValidationError,
)
from src.layout_analysis.exporter import (
    ExportedLayoutBundle,
    export_layout_result,
)
from src.layout_analysis.lines import segment_lines_in_regions
from src.layout_analysis.models import (
    BinarizationPolicyMode,
    BinarizationProvenance,
    BoundingBox,
    ComponentRole,
    ComponentSummary,
    ConnectedComponent,
    CoordinateFrame,
    CropSourcePolicy,
    LayoutConfig,
    LayoutRegion,
    LineSegment,
    PageLayoutResult,
    Polygon,
    QualityIndicators,
    ReadingDirection,
    ReadingOrderEdge,
    ReadingOrderGraph,
    ReadingOrderNode,
    RegionClass,
    StreamKind,
)
from src.layout_analysis.pipeline import (
    LayoutPipeline,
    segment_page_layout,
)
from src.layout_analysis.projections import (
    ProjectionProfile1D,
    build_component_mask,
    build_projection_profile,
    compute_horizontal_projection,
    compute_vertical_projection,
    extract_active_bands_1d,
    extract_valleys_1d,
    smooth_profile_1d,
)
from src.layout_analysis.reading_order import solve_reading_order
from src.layout_analysis.regions import (
    RegionDraft,
    detect_page_regions,
    subdivide_paragraphs,
)
from src.layout_analysis.schemas import (
    load_json_schema,
    validate_line_crops_manifest,
    validate_page_layout_record,
)
from src.layout_analysis.synthetic import (
    GroundTruthLine,
    GroundTruthRegion,
    SyntheticLayoutFixture,
    build_synthetic_layout_suite,
)
from src.layout_analysis.transforms import PageCoordinateTransform
from src.layout_analysis.visualization import (
    render_layout_overlay,
    render_segmentation_diagnostic_panel,
    save_overlay_image,
)

__all__ = [
    "BinarizationPolicyMode",
    "BinarizationProvenance",
    "BoundingBox",
    "ComponentRole",
    "ComponentSummary",
    "ConnectedComponent",
    "CoordinateFrame",
    "CoordinateTransformError",
    "CropSourcePolicy",
    "ExportedLayoutBundle",
    "GroundTruthLine",
    "GroundTruthRegion",
    "InvalidLayoutConfigError",
    "InvalidLayoutInputError",
    "LayoutConfig",
    "LayoutEvaluationReport",
    "LayoutExportOverwriteError",
    "LayoutPipeline",
    "LayoutRegion",
    "LayoutSegmentationError",
    "LineSegment",
    "PageCoordinateTransform",
    "PageLayoutResult",
    "Polygon",
    "ProjectionProfile1D",
    "QualityIndicators",
    "ReadingDirection",
    "ReadingOrderEdge",
    "ReadingOrderGraph",
    "ReadingOrderNode",
    "RegionClass",
    "RegionDraft",
    "SchemaValidationError",
    "SegmentationWorkspace",
    "StreamKind",
    "SyntheticLayoutFixture",
    "build_component_mask",
    "build_projection_profile",
    "build_synthetic_layout_suite",
    "classify_components",
    "compute_bbox_iou",
    "compute_horizontal_projection",
    "compute_polygon_mask_iou",
    "compute_vertical_projection",
    "detect_page_regions",
    "evaluate_line_segmentation",
    "export_layout_result",
    "extract_active_bands_1d",
    "extract_connected_components",
    "extract_valleys_1d",
    "load_json_schema",
    "prepare_segmentation_workspace",
    "rasterize_polygon_mask",
    "render_layout_overlay",
    "render_segmentation_diagnostic_panel",
    "save_overlay_image",
    "segment_lines_in_regions",
    "segment_page_layout",
    "smooth_profile_1d",
    "solve_reading_order",
    "subdivide_paragraphs",
    "validate_line_crops_manifest",
    "validate_page_layout_record",
]
