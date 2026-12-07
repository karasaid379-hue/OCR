"""Reversible geometric coordinate transforms between working deskewed and original page frames."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from src.layout_analysis.exceptions import CoordinateTransformError
from src.layout_analysis.models import BoundingBox, CoordinateFrame, Polygon


@dataclass(frozen=True)
class PageCoordinateTransform:
    """Exact invertible 2D planar rotation transform matching ``src.image_processing.deskew.rotate_image``."""

    original_width: int
    original_height: int
    working_width: int
    working_height: int
    rotation_deg: float
    center_x: float
    center_y: float
    working_frame: CoordinateFrame

    def __post_init__(self) -> None:
        for name, val in (
            ("original_width", self.original_width),
            ("original_height", self.original_height),
            ("working_width", self.working_width),
            ("working_height", self.working_height),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise CoordinateTransformError(f"{name} must be a positive int; got {val!r}.")
        for name, val in (
            ("rotation_deg", self.rotation_deg),
            ("center_x", self.center_x),
            ("center_y", self.center_y),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise CoordinateTransformError(f"{name} must be finite; got {val!r}.")
        if not isinstance(self.working_frame, CoordinateFrame):
            raise CoordinateTransformError(
                f"working_frame must be CoordinateFrame; got {self.working_frame!r}."
            )

    @classmethod
    def identity(cls, width: int, height: int) -> PageCoordinateTransform:
        """Create a no-op identity transform where working coordinates equal original_page."""
        return cls(
            original_width=width,
            original_height=height,
            working_width=width,
            working_height=height,
            rotation_deg=0.0,
            center_x=(width - 1) / 2.0,
            center_y=(height - 1) / 2.0,
            working_frame=CoordinateFrame.ORIGINAL_PAGE,
        )

    @classmethod
    def from_deskew_rotation(
        cls,
        width: int,
        height: int,
        rotation_deg: float,
    ) -> PageCoordinateTransform:
        """Create a reversible transform corresponding to ``rotate_image(..., angle_deg=rotation_deg)``."""
        if abs(rotation_deg) < 1e-12:
            return cls.identity(width, height)
        return cls(
            original_width=width,
            original_height=height,
            working_width=width,
            working_height=height,
            rotation_deg=float(rotation_deg),
            center_x=(width - 1) / 2.0,
            center_y=(height - 1) / 2.0,
            working_frame=CoordinateFrame.WORKING_DESKEWED,
        )

    @property
    def is_identity(self) -> bool:
        """True when working and original page frames are identical."""
        return (
            abs(self.rotation_deg) < 1e-12
            and self.original_width == self.working_width
            and self.original_height == self.working_height
        )

    def working_point_to_original(self, x_w: float, y_w: float) -> tuple[float, float]:
        """Map a working-frame point ``(x_w, y_w)`` back to ``original_page`` coordinates."""
        if self.is_identity:
            return (float(x_w), float(y_w))
        rad = math.radians(self.rotation_deg)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        dx = float(x_w) - self.center_x
        dy = float(y_w) - self.center_y
        x_o = self.center_x + dx * cos_a - dy * sin_a
        y_o = self.center_y + dx * sin_a + dy * cos_a
        return (x_o, y_o)

    def original_point_to_working(self, x_o: float, y_o: float) -> tuple[float, float]:
        """Map an ``original_page`` point ``(x_o, y_o)`` forward to working coordinates."""
        if self.is_identity:
            return (float(x_o), float(y_o))
        rad = math.radians(self.rotation_deg)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        dx = float(x_o) - self.center_x
        dy = float(y_o) - self.center_y
        x_w = self.center_x + dx * cos_a + dy * sin_a
        y_w = self.center_y - dx * sin_a + dy * cos_a
        return (x_w, y_w)

    def working_bbox_to_original_polygon(self, bbox: BoundingBox) -> Polygon:
        """Transform a working-frame bounding box into a 4-vertex polygon in ``original_page``."""
        corners = (
            (float(bbox.x_min), float(bbox.y_min)),
            (float(bbox.x_max), float(bbox.y_min)),
            (float(bbox.x_max), float(bbox.y_max)),
            (float(bbox.x_min), float(bbox.y_max)),
        )
        mapped = tuple(self.working_point_to_original(x, y) for x, y in corners)
        return Polygon(points=mapped, coordinate_frame=CoordinateFrame.ORIGINAL_PAGE)

    def working_bbox_to_original_bbox(self, bbox: BoundingBox) -> tuple[BoundingBox, bool]:
        """Return the enclosing integer ``original_page`` box and whether page clipping occurred."""
        if self.is_identity:
            return (
                BoundingBox(
                    x_min=bbox.x_min,
                    y_min=bbox.y_min,
                    x_max=bbox.x_max,
                    y_max=bbox.y_max,
                    coordinate_frame=CoordinateFrame.ORIGINAL_PAGE,
                ),
                False,
            )
        poly = self.working_bbox_to_original_polygon(bbox)
        return poly.enclosing_bbox(
            max_width=self.original_width,
            max_height=self.original_height,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize coordinate transform metadata."""
        return {
            "original_width": self.original_width,
            "original_height": self.original_height,
            "working_width": self.working_width,
            "working_height": self.working_height,
            "rotation_deg": round(float(self.rotation_deg), 6),
            "center_x": round(float(self.center_x), 3),
            "center_y": round(float(self.center_y), 3),
            "working_frame": self.working_frame.value,
            "is_identity": self.is_identity,
        }
