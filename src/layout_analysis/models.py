"""Immutable data contracts, enums, and configuration dataclasses for Phase P03 layout analysis."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from src.image_processing.models import BinaryPolarity, PreprocessingImage
from src.layout_analysis.exceptions import (
    CoordinateTransformError,
    InvalidLayoutConfigError,
)

if TYPE_CHECKING:
    from src.layout_analysis.transforms import PageCoordinateTransform


class ReadingDirection(str, Enum):
    """Explicit script reading direction within lines and across columns."""

    LTR = "ltr"
    RTL = "rtl"


class CoordinateFrame(str, Enum):
    """Explicit coordinate frame to which bounding boxes and polygons refer."""

    ORIGINAL_PAGE = "original_page"
    WORKING_DESKEWED = "working_deskewed"


class RegionClass(str, Enum):
    """Structural layout region categories supported in Phase P03."""

    MAIN_TEXT_BLOCK = "text_block"
    COLUMN = "column"
    PARAGRAPH = "paragraph"
    HEADER = "header"
    FOOTNOTE = "footnote"
    MARGINALIA = "marginalia"
    PAGE_NUMBER = "page_number"
    TABLE = "table"
    IMAGE = "image"
    SEPARATOR = "separator"
    UNKNOWN = "unknown"


class StreamKind(str, Enum):
    """Logical reading-order stream separated from raw geometric coordinates."""

    PRIMARY = "primary"
    FOOTNOTE = "footnote"
    MARGINALIA = "marginalia"
    NON_TEXT = "non_text"


class ComponentRole(str, Enum):
    """Conservative functional classification of connected foreground components."""

    TEXT_BODY = "text_body"
    DIACRITIC_OR_DOT = "diacritic_or_dot"
    NOISE_SPECK = "noise_speck"
    SEPARATOR = "separator"
    IMAGE = "image"
    TABLE_GRID = "table_grid"
    BORDER_ARTIFACT = "border_artifact"


class BinarizationPolicyMode(str, Enum):
    """How Phase P03 obtains a foreground mask when input is COLOR or GRAY."""

    AUTO = "auto"
    OTSU = "otsu"
    ADAPTIVE = "adaptive"
    GLOBAL = "global"


class CropSourcePolicy(str, Enum):
    """Pixel source domain used when slicing exported line crops."""

    WORKING_CONTINUOUS = "working_continuous"
    WORKING_BINARY = "working_binary"


def _require_int(name: str, value: Any, *, min_value: int | None = None, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidLayoutConfigError(
            f"Parameter '{name}' must be an integer; got {value!r} ({type(value).__name__})."
        )
    if min_value is not None and value < min_value:
        raise InvalidLayoutConfigError(f"Parameter '{name}' must be >= {min_value}; got {value}.")
    if max_value is not None and value > max_value:
        raise InvalidLayoutConfigError(f"Parameter '{name}' must be <= {max_value}; got {value}.")
    return value


def _require_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidLayoutConfigError(
            f"Parameter '{name}' must be a real number; got {value!r} ({type(value).__name__})."
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise InvalidLayoutConfigError(f"Parameter '{name}' must be finite; got {value!r}.")
    if strictly_positive and fval <= 0.0:
        raise InvalidLayoutConfigError(f"Parameter '{name}' must be > 0; got {fval}.")
    if min_value is not None and fval < min_value:
        raise InvalidLayoutConfigError(f"Parameter '{name}' must be >= {min_value}; got {fval}.")
    if max_value is not None and fval > max_value:
        raise InvalidLayoutConfigError(f"Parameter '{name}' must be <= {max_value}; got {fval}.")
    return fval


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise InvalidLayoutConfigError(
            f"Parameter '{name}' must be a bool; got {value!r} ({type(value).__name__})."
        )
    return value


@dataclass(frozen=True)
class BoundingBox:
    """Half-open integer bounding box ``[x_min, y_min, x_max, y_max]`` with explicit coordinate frame."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int
    coordinate_frame: CoordinateFrame

    def __post_init__(self) -> None:
        if not isinstance(self.coordinate_frame, CoordinateFrame):
            raise CoordinateTransformError(
                f"coordinate_frame must be CoordinateFrame; got {self.coordinate_frame!r}."
            )
        for name, val in (
            ("x_min", self.x_min),
            ("y_min", self.y_min),
            ("x_max", self.x_max),
            ("y_max", self.y_max),
        ):
            if isinstance(val, bool) or not isinstance(val, int):
                raise CoordinateTransformError(
                    f"BoundingBox.{name} must be an int; got {val!r} ({type(val).__name__})."
                )
        if self.x_min < 0 or self.y_min < 0:
            raise CoordinateTransformError(
                f"BoundingBox origin must be non-negative; got ({self.x_min}, {self.y_min})."
            )
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise CoordinateTransformError(
                f"BoundingBox must have x_min < x_max and y_min < y_max; got "
                f"[{self.x_min}, {self.y_min}, {self.x_max}, {self.y_max}]."
            )

    @property
    def width(self) -> int:
        """Box width in pixels."""
        return self.x_max - self.x_min

    @property
    def height(self) -> int:
        """Box height in pixels."""
        return self.y_max - self.y_min

    @property
    def area(self) -> int:
        """Box area in pixels."""
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        """Center point ``(cx, cy)`` in pixel coordinates."""
        return ((self.x_min + self.x_max) / 2.0, (self.y_min + self.y_max) / 2.0)

    def union(self, other: BoundingBox) -> BoundingBox:
        """Return the smallest bounding box enclosing both boxes (must share coordinate_frame)."""
        if self.coordinate_frame != other.coordinate_frame:
            raise CoordinateTransformError(
                f"Cannot union boxes in different frames: "
                f"{self.coordinate_frame.value} vs {other.coordinate_frame.value}."
            )
        return BoundingBox(
            x_min=min(self.x_min, other.x_min),
            y_min=min(self.y_min, other.y_min),
            x_max=max(self.x_max, other.x_max),
            y_max=max(self.y_max, other.y_max),
            coordinate_frame=self.coordinate_frame,
        )

    def expand(
        self,
        pad_left: int,
        pad_top: int,
        pad_right: int,
        pad_bottom: int,
        *,
        max_width: int,
        max_height: int,
    ) -> BoundingBox:
        """Expand the box by non-negative padding, clamped safely to ``[0, max_width] x [0, max_height]``."""
        if min(pad_left, pad_top, pad_right, pad_bottom) < 0:
            raise CoordinateTransformError("Padding values must be >= 0.")
        x0 = max(0, self.x_min - pad_left)
        y0 = max(0, self.y_min - pad_top)
        x1 = min(max_width, self.x_max + pad_right)
        y1 = min(max_height, self.y_max + pad_bottom)
        if x0 >= x1 or y0 >= y1:
            raise CoordinateTransformError(
                f"Expanded box is empty within bounds ({max_width}x{max_height}): "
                f"[{x0}, {y0}, {x1}, {y1}]."
            )
        return BoundingBox(
            x_min=x0,
            y_min=y0,
            x_max=x1,
            y_max=y1,
            coordinate_frame=self.coordinate_frame,
        )

    def to_polygon(self) -> Polygon:
        """Convert this axis-aligned box into its 4-vertex closed-order clockwise polygon."""
        return Polygon(
            points=(
                (float(self.x_min), float(self.y_min)),
                (float(self.x_max), float(self.y_min)),
                (float(self.x_max), float(self.y_max)),
                (float(self.x_min), float(self.y_max)),
            ),
            coordinate_frame=self.coordinate_frame,
        )

    def to_coords_list(self) -> list[int]:
        """Return ``[x_min, y_min, x_max, y_max]`` list."""
        return [self.x_min, self.y_min, self.x_max, self.y_max]

    def to_dict(self) -> dict[str, Any]:
        """Serialize box with explicit coordinate frame."""
        return {
            "x_min": self.x_min,
            "y_min": self.y_min,
            "x_max": self.x_max,
            "y_max": self.y_max,
            "coordinate_frame": self.coordinate_frame.value,
        }


@dataclass(frozen=True)
class Polygon:
    """Ordered 2D polygon vertices with explicit coordinate frame."""

    points: tuple[tuple[float, float], ...]
    coordinate_frame: CoordinateFrame

    def __post_init__(self) -> None:
        if not isinstance(self.coordinate_frame, CoordinateFrame):
            raise CoordinateTransformError(
                f"coordinate_frame must be CoordinateFrame; got {self.coordinate_frame!r}."
            )
        if len(self.points) < 3:
            raise CoordinateTransformError(
                f"Polygon requires at least 3 points; got {len(self.points)}."
            )
        cleaned: list[tuple[float, float]] = []
        for idx, pt in enumerate(self.points):
            if not isinstance(pt, (tuple, list)) or len(pt) != 2:
                raise CoordinateTransformError(
                    f"Polygon point {idx} must be a 2-tuple (x, y); got {pt!r}."
                )
            px, py = pt
            if (
                isinstance(px, bool)
                or isinstance(py, bool)
                or not isinstance(px, (int, float))
                or not isinstance(py, (int, float))
            ):
                raise CoordinateTransformError(
                    f"Polygon point {idx} coordinates must be numbers; got {pt!r}."
                )
            fx, fy = float(px), float(py)
            if not (math.isfinite(fx) and math.isfinite(fy)):
                raise CoordinateTransformError(
                    f"Polygon point {idx} contains non-finite coordinate: {pt!r}."
                )
            cleaned.append((fx, fy))
        object.__setattr__(self, "points", tuple(cleaned))

    def enclosing_bbox(self, *, max_width: int, max_height: int) -> tuple[BoundingBox, bool]:
        """Return integer half-open enclosing BoundingBox clipped to ``[0, max_width] x [0, max_height]``."""
        xs = [pt[0] for pt in self.points]
        ys = [pt[1] for pt in self.points]
        raw_x0 = int(math.floor(min(xs)))
        raw_y0 = int(math.floor(min(ys)))
        raw_x1 = int(math.ceil(max(xs)))
        raw_y1 = int(math.ceil(max(ys)))

        x0 = max(0, min(raw_x0, max_width - 1))
        y0 = max(0, min(raw_y0, max_height - 1))
        x1 = min(max_width, max(raw_x1, x0 + 1))
        y1 = min(max_height, max(raw_y1, y0 + 1))
        was_clipped = (x0 != raw_x0) or (y0 != raw_y0) or (x1 != raw_x1) or (y1 != raw_y1)
        return (
            BoundingBox(
                x_min=x0,
                y_min=y0,
                x_max=x1,
                y_max=y1,
                coordinate_frame=self.coordinate_frame,
            ),
            was_clipped,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize polygon with rounded coordinates and explicit coordinate frame."""
        return {
            "points": [[round(x, 3), round(y, 3)] for x, y in self.points],
            "coordinate_frame": self.coordinate_frame.value,
        }


@dataclass(frozen=True)
class BinarizationProvenance:
    """Traceable record of which image domain and binarization policy drove segmentation."""

    input_mode: str
    input_color_space: str
    policy_used: Literal["provided_binary", "internal_otsu", "internal_adaptive", "internal_global"]
    threshold_value: int | None
    polarity: str
    ink_ratio: float
    crop_source_policy: str
    crop_image_mode: str

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable binarization provenance."""
        return {
            "input_mode": self.input_mode,
            "input_color_space": self.input_color_space,
            "policy_used": self.policy_used,
            "threshold_value": self.threshold_value,
            "polarity": self.polarity,
            "ink_ratio": round(float(self.ink_ratio), 6),
            "crop_source_policy": self.crop_source_policy,
            "crop_image_mode": self.crop_image_mode,
        }


@dataclass(frozen=True)
class ConnectedComponent:
    """Single foreground connected component with exact shape statistics and assigned role."""

    component_id: int
    bbox: BoundingBox
    area: int
    centroid_x: float
    centroid_y: float
    aspect_ratio: float
    fill_ratio: float
    role: ComponentRole = ComponentRole.TEXT_BODY
    nearest_body_distance_px: float | None = None

    def with_role(
        self, role: ComponentRole, nearest_body_distance_px: float | None = None
    ) -> ConnectedComponent:
        """Return a copy of this component with an updated functional role."""
        return replace(
            self,
            role=role,
            nearest_body_distance_px=nearest_body_distance_px,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable component summary."""
        return {
            "component_id": self.component_id,
            "bbox": self.bbox.to_dict(),
            "area": self.area,
            "centroid": [round(self.centroid_x, 3), round(self.centroid_y, 3)],
            "aspect_ratio": round(self.aspect_ratio, 4),
            "fill_ratio": round(self.fill_ratio, 4),
            "role": self.role.value,
            "nearest_body_distance_px": (
                round(self.nearest_body_distance_px, 3)
                if self.nearest_body_distance_px is not None
                else None
            ),
        }


@dataclass(frozen=True)
class ComponentSummary:
    """Page-level connected-component statistics and role counts."""

    total_components: int
    role_counts: dict[str, int]
    median_body_height_px: float
    median_body_width_px: float
    connectivity: int

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable summary."""
        return {
            "total_components": self.total_components,
            "role_counts": dict(self.role_counts),
            "median_body_height_px": round(float(self.median_body_height_px), 3),
            "median_body_width_px": round(float(self.median_body_width_px), 3),
            "connectivity": self.connectivity,
        }


@dataclass(frozen=True)
class QualityIndicators:
    """Confidence, ink coverage, and explicit warning flags for a region or line."""

    confidence: float
    ink_ratio: float
    component_count: int
    diacritic_component_count: int
    touches_page_border: bool = False
    has_neighbor_intrusion: bool = False
    possibly_merged: bool = False
    requires_manual_review: bool = False
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not (0.0 <= self.confidence <= 1.0) or not math.isfinite(self.confidence):
            raise InvalidLayoutConfigError(
                f"QualityIndicators.confidence must be in [0.0, 1.0]; got {self.confidence}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable quality metrics and warnings."""
        return {
            "confidence": round(float(self.confidence), 4),
            "ink_ratio": round(float(self.ink_ratio), 6),
            "component_count": self.component_count,
            "diacritic_component_count": self.diacritic_component_count,
            "touches_page_border": self.touches_page_border,
            "has_neighbor_intrusion": self.has_neighbor_intrusion,
            "possibly_merged": self.possibly_merged,
            "requires_manual_review": self.requires_manual_review,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class LayoutConfig:
    """Validated configuration governing layout segmentation, diacritic protection, and cropping."""

    config_name: str = "default_layout"
    profile_id: str | None = None
    reading_direction: ReadingDirection = ReadingDirection.LTR
    binarization_policy: BinarizationPolicyMode = BinarizationPolicyMode.AUTO
    global_threshold: int = 128
    adaptive_block_size: int = 31
    adaptive_c_offset: float = 10.0
    polarity: BinaryPolarity = BinaryPolarity.DARK_INK_ON_LIGHT
    crop_source_policy: CropSourcePolicy = CropSourcePolicy.WORKING_CONTINUOUS
    enable_deskew: bool = True
    min_deskew_angle_deg: float = 0.35
    max_deskew_angle_deg: float = 15.0
    deskew_step_deg: float = 0.5
    connectivity: Literal[4, 8] = 8
    min_body_area_px: int = 8
    min_body_dim_px: int = 3
    max_noise_speck_area_px: int = 3
    diacritic_max_x_gap_px: int = 10
    diacritic_max_y_gap_px: int = 18
    diacritic_y_gap_body_scale: float = 1.35
    diacritic_x_gap_body_scale: float = 0.75
    min_column_gutter_px: int = 22
    column_gutter_body_scale: float = 2.0
    macro_zone_gap_body_scale: float = 2.0
    paragraph_gap_scale: float = 1.65
    paragraph_indent_body_scale: float = 1.5
    projection_smooth_window: int = 3
    line_merge_gap_px: int = 2
    merged_line_height_scale: float = 2.15
    pad_top_px: int = 4
    pad_bottom_px: int = 4
    pad_left_px: int = 6
    pad_right_px: int = 6
    pad_y_body_scale: float = 0.0
    pad_x_body_scale: float = 0.0
    detect_paragraphs: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.config_name, str) or not self.config_name.strip():
            raise InvalidLayoutConfigError("config_name must be a non-empty string.")
        if self.profile_id is not None and (
            not isinstance(self.profile_id, str) or not self.profile_id.strip()
        ):
            raise InvalidLayoutConfigError("profile_id must be None or a non-empty string.")
        if not isinstance(self.reading_direction, ReadingDirection):
            raise InvalidLayoutConfigError(
                f"reading_direction must be ReadingDirection; got {self.reading_direction!r}."
            )
        if not isinstance(self.binarization_policy, BinarizationPolicyMode):
            raise InvalidLayoutConfigError(
                f"binarization_policy must be BinarizationPolicyMode; got {self.binarization_policy!r}."
            )
        if not isinstance(self.polarity, BinaryPolarity):
            raise InvalidLayoutConfigError(
                f"polarity must be BinaryPolarity; got {self.polarity!r}."
            )
        if not isinstance(self.crop_source_policy, CropSourcePolicy):
            raise InvalidLayoutConfigError(
                f"crop_source_policy must be CropSourcePolicy; got {self.crop_source_policy!r}."
            )

        _require_int("global_threshold", self.global_threshold, min_value=0, max_value=255)
        bs = _require_int("adaptive_block_size", self.adaptive_block_size, min_value=3)
        if bs % 2 == 0:
            raise InvalidLayoutConfigError(f"adaptive_block_size must be odd; got {bs}.")
        _require_float("adaptive_c_offset", self.adaptive_c_offset)
        _require_bool("enable_deskew", self.enable_deskew)
        _require_float("min_deskew_angle_deg", self.min_deskew_angle_deg, min_value=0.0, max_value=45.0)
        _require_float("max_deskew_angle_deg", self.max_deskew_angle_deg, min_value=0.5, max_value=45.0)
        _require_float("deskew_step_deg", self.deskew_step_deg, strictly_positive=True, max_value=15.0)
        if isinstance(self.connectivity, bool) or self.connectivity not in (4, 8):
            raise InvalidLayoutConfigError(
                f"connectivity must be 4 or 8; got {self.connectivity!r}."
            )

        _require_int("min_body_area_px", self.min_body_area_px, min_value=1)
        _require_int("min_body_dim_px", self.min_body_dim_px, min_value=1)
        _require_int("max_noise_speck_area_px", self.max_noise_speck_area_px, min_value=0)
        _require_int("diacritic_max_x_gap_px", self.diacritic_max_x_gap_px, min_value=0)
        _require_int("diacritic_max_y_gap_px", self.diacritic_max_y_gap_px, min_value=0)
        _require_float("diacritic_y_gap_body_scale", self.diacritic_y_gap_body_scale, min_value=0.0)
        _require_float("diacritic_x_gap_body_scale", self.diacritic_x_gap_body_scale, min_value=0.0)
        _require_int("min_column_gutter_px", self.min_column_gutter_px, min_value=1)
        _require_float("column_gutter_body_scale", self.column_gutter_body_scale, strictly_positive=True)
        _require_float("macro_zone_gap_body_scale", self.macro_zone_gap_body_scale, strictly_positive=True)
        _require_float("paragraph_gap_scale", self.paragraph_gap_scale, min_value=1.05)
        _require_float("paragraph_indent_body_scale", self.paragraph_indent_body_scale, strictly_positive=True)
        pw = _require_int("projection_smooth_window", self.projection_smooth_window, min_value=1)
        if pw % 2 == 0:
            raise InvalidLayoutConfigError(f"projection_smooth_window must be odd; got {pw}.")
        _require_int("line_merge_gap_px", self.line_merge_gap_px, min_value=0)
        _require_float("merged_line_height_scale", self.merged_line_height_scale, min_value=1.25)
        _require_int("pad_top_px", self.pad_top_px, min_value=0)
        _require_int("pad_bottom_px", self.pad_bottom_px, min_value=0)
        _require_int("pad_left_px", self.pad_left_px, min_value=0)
        _require_int("pad_right_px", self.pad_right_px, min_value=0)
        _require_float("pad_y_body_scale", self.pad_y_body_scale, min_value=0.0, max_value=1.0)
        _require_float("pad_x_body_scale", self.pad_x_body_scale, min_value=0.0, max_value=1.5)
        _require_bool("detect_paragraphs", self.detect_paragraphs)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LayoutConfig:
        """Build a validated ``LayoutConfig`` from a JSON-compatible dictionary."""
        if not isinstance(raw, dict):
            raise InvalidLayoutConfigError(
                f"LayoutConfig payload must be a dict; got {type(raw).__name__}."
            )
        known = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(raw.keys()) - known)
        if unknown:
            raise InvalidLayoutConfigError(f"Unknown LayoutConfig field(s): {unknown}.")

        kwargs: dict[str, Any] = dict(raw)
        enum_map: dict[str, type[Enum]] = {
            "reading_direction": ReadingDirection,
            "binarization_policy": BinarizationPolicyMode,
            "polarity": BinaryPolarity,
            "crop_source_policy": CropSourcePolicy,
        }
        for key, enum_cls in enum_map.items():
            if key in kwargs and not isinstance(kwargs[key], enum_cls):
                try:
                    kwargs[key] = enum_cls(kwargs[key])
                except ValueError as exc:
                    valid = [e.value for e in enum_cls]
                    raise InvalidLayoutConfigError(
                        f"Invalid {key}={kwargs[key]!r}; expected one of {valid}."
                    ) from exc
        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str | Path) -> LayoutConfig:
        """Load and validate a ``LayoutConfig`` JSON preset file."""
        resolved = Path(path)
        if not resolved.exists():
            raise InvalidLayoutConfigError(f"Layout config file not found: '{resolved.name}'.")
        try:
            payload = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise InvalidLayoutConfigError(
                f"Failed to parse layout config '{resolved.name}': {exc}"
            ) from exc
        return cls.from_dict(payload)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return {
            "config_name": self.config_name,
            "profile_id": self.profile_id,
            "reading_direction": self.reading_direction.value,
            "binarization_policy": self.binarization_policy.value,
            "global_threshold": self.global_threshold,
            "adaptive_block_size": self.adaptive_block_size,
            "adaptive_c_offset": self.adaptive_c_offset,
            "polarity": self.polarity.value,
            "crop_source_policy": self.crop_source_policy.value,
            "enable_deskew": self.enable_deskew,
            "min_deskew_angle_deg": self.min_deskew_angle_deg,
            "max_deskew_angle_deg": self.max_deskew_angle_deg,
            "deskew_step_deg": self.deskew_step_deg,
            "connectivity": self.connectivity,
            "min_body_area_px": self.min_body_area_px,
            "min_body_dim_px": self.min_body_dim_px,
            "max_noise_speck_area_px": self.max_noise_speck_area_px,
            "diacritic_max_x_gap_px": self.diacritic_max_x_gap_px,
            "diacritic_max_y_gap_px": self.diacritic_max_y_gap_px,
            "diacritic_y_gap_body_scale": self.diacritic_y_gap_body_scale,
            "diacritic_x_gap_body_scale": self.diacritic_x_gap_body_scale,
            "min_column_gutter_px": self.min_column_gutter_px,
            "column_gutter_body_scale": self.column_gutter_body_scale,
            "macro_zone_gap_body_scale": self.macro_zone_gap_body_scale,
            "paragraph_gap_scale": self.paragraph_gap_scale,
            "paragraph_indent_body_scale": self.paragraph_indent_body_scale,
            "projection_smooth_window": self.projection_smooth_window,
            "line_merge_gap_px": self.line_merge_gap_px,
            "merged_line_height_scale": self.merged_line_height_scale,
            "pad_top_px": self.pad_top_px,
            "pad_bottom_px": self.pad_bottom_px,
            "pad_left_px": self.pad_left_px,
            "pad_right_px": self.pad_right_px,
            "detect_paragraphs": self.detect_paragraphs,
        }


@dataclass(frozen=True)
class LayoutRegion:
    """Detected structural page region with traceable original & working coordinates."""

    region_id: str
    page_index: int
    region_class: RegionClass
    stream: StreamKind
    order_index: int | None
    direction: ReadingDirection
    parent_region_id: str | None
    anchor_line_id: str | None
    original_bbox: BoundingBox
    original_polygon: Polygon
    working_bbox: BoundingBox
    line_ids: tuple[str, ...]
    quality: QualityIndicators

    def to_dict(self) -> dict[str, Any]:
        """Serialize region metadata to JSON-compatible dictionary."""
        return {
            "region_id": self.region_id,
            "page_index": self.page_index,
            "region_class": self.region_class.value,
            "stream": self.stream.value,
            "order_index": self.order_index,
            "direction": self.direction.value,
            "parent_region_id": self.parent_region_id,
            "anchor_line_id": self.anchor_line_id,
            "original_bbox": self.original_bbox.to_dict(),
            "original_polygon": self.original_polygon.to_dict(),
            "working_bbox": self.working_bbox.to_dict(),
            "line_ids": list(self.line_ids),
            "quality": self.quality.to_dict(),
        }


@dataclass(frozen=True)
class LineSegment:
    """Segmented horizontal text line with unmirrored crop image and traceable coordinates."""

    line_id: str
    page_index: int
    region_id: str
    column_id: str | None
    stream: StreamKind
    order_index: int
    direction: ReadingDirection
    original_bbox: BoundingBox
    original_polygon: Polygon
    working_bbox: BoundingBox
    core_ink_bbox: BoundingBox
    baseline_y: float
    quality: QualityIndicators
    crop_image: PreprocessingImage
    crop_file_name: str | None = None
    crop_sha256: str | None = None

    def to_dict(
        self,
        *,
        crop_file_name_override: str | None = None,
        crop_sha256_override: str | None = None,
    ) -> dict[str, Any]:
        """Serialize line metadata (excluding raw pixel array) to JSON-compatible dictionary."""
        return {
            "line_id": self.line_id,
            "page_index": self.page_index,
            "region_id": self.region_id,
            "column_id": self.column_id,
            "stream": self.stream.value,
            "order_index": self.order_index,
            "direction": self.direction.value,
            "original_bbox": self.original_bbox.to_dict(),
            "original_polygon": self.original_polygon.to_dict(),
            "working_bbox": self.working_bbox.to_dict(),
            "core_ink_bbox": self.core_ink_bbox.to_dict(),
            "baseline_y": round(float(self.baseline_y), 3),
            "crop_width": self.crop_image.width,
            "crop_height": self.crop_image.height,
            "crop_mode": self.crop_image.mode.value,
            "crop_file_name": crop_file_name_override if crop_file_name_override is not None else self.crop_file_name,
            "crop_sha256": crop_sha256_override if crop_sha256_override is not None else self.crop_sha256,
            "quality": self.quality.to_dict(),
        }


@dataclass(frozen=True)
class ReadingOrderNode:
    """Single region or line entry in the explicit reading-order sequence."""

    element_id: str
    element_kind: Literal["region", "line"]
    stream: StreamKind
    order_index: int
    direction: ReadingDirection
    confidence: float
    requires_manual_review: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize reading-order node."""
        return {
            "element_id": self.element_id,
            "element_kind": self.element_kind,
            "stream": self.stream.value,
            "order_index": self.order_index,
            "direction": self.direction.value,
            "confidence": round(float(self.confidence), 4),
            "requires_manual_review": self.requires_manual_review,
        }


@dataclass(frozen=True)
class ReadingOrderEdge:
    """Directed structural or reading-flow link between ordered regions/lines."""

    source_id: str
    target_id: str
    edge_type: Literal[
        "next_in_flow",
        "column_transition",
        "footnote_supplement",
        "marginal_anchor_candidate",
    ]

    def to_dict(self) -> dict[str, Any]:
        """Serialize reading-order edge."""
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "edge_type": self.edge_type,
        }


@dataclass(frozen=True)
class ReadingOrderGraph:
    """Explicit reading-order representation across regions, columns, lines, and side streams."""

    reading_direction: ReadingDirection
    region_nodes: tuple[ReadingOrderNode, ...]
    line_nodes: tuple[ReadingOrderNode, ...]
    edges: tuple[ReadingOrderEdge, ...]
    ordering_confidence: float
    is_ambiguous: bool
    ambiguity_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize reading-order graph."""
        return {
            "reading_direction": self.reading_direction.value,
            "region_nodes": [node.to_dict() for node in self.region_nodes],
            "line_nodes": [node.to_dict() for node in self.line_nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "ordering_confidence": round(float(self.ordering_confidence), 4),
            "is_ambiguous": self.is_ambiguous,
            "ambiguity_reasons": list(self.ambiguity_reasons),
        }


@dataclass(frozen=True)
class PageLayoutResult:
    """Complete immutable Phase P03 page segmentation output."""

    schema_version: str
    document_id: str | None
    page_id: str
    page_index: int
    profile_id: str | None
    reading_direction: ReadingDirection
    config_name: str
    source_file_name: str | None
    source_sha256: str | None
    binarization_provenance: BinarizationProvenance
    coordinate_transform: PageCoordinateTransform
    component_summary: ComponentSummary
    regions: tuple[LayoutRegion, ...]
    lines: tuple[LineSegment, ...]
    reading_order_graph: ReadingOrderGraph
    requires_manual_review: bool
    manual_review_reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    original_image: PreprocessingImage
    working_image: PreprocessingImage
    segmentation_mask: PreprocessingImage
    classified_components: tuple[ConnectedComponent, ...] = field(default=())

    def to_record_dict(
        self,
        *,
        line_export_map: dict[str, tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Build the schema-compliant JSON dictionary (``p03_page_layout_v1``)."""
        line_dicts: list[dict[str, Any]] = []
        for line in self.lines:
            if line_export_map is not None and line.line_id in line_export_map:
                fname, sha = line_export_map[line.line_id]
                line_dicts.append(line.to_dict(crop_file_name_override=fname, crop_sha256_override=sha))
            else:
                line_dicts.append(line.to_dict())

        return {
            "schema_version": self.schema_version,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "document_id": self.document_id,
            "page_id": self.page_id,
            "page_index": self.page_index,
            "profile_id": self.profile_id,
            "reading_direction": self.reading_direction.value,
            "config_name": self.config_name,
            "source_file_name": self.source_file_name,
            "source_sha256": self.source_sha256,
            "original_dimensions": {
                "width": self.original_image.width,
                "height": self.original_image.height,
            },
            "working_dimensions": {
                "width": self.working_image.width,
                "height": self.working_image.height,
            },
            "binarization_provenance": self.binarization_provenance.to_dict(),
            "coordinate_transform": self.coordinate_transform.to_dict(),
            "component_summary": self.component_summary.to_dict(),
            "regions": [region.to_dict() for region in self.regions],
            "lines": line_dicts,
            "reading_order_graph": self.reading_order_graph.to_dict(),
            "requires_manual_review": self.requires_manual_review,
            "manual_review_reasons": list(self.manual_review_reasons),
            "warnings": list(self.warnings),
        }
