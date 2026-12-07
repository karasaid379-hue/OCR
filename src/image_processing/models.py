"""Immutable image contracts, enums, validation helpers, and result dataclasses for Phase P02."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from src.image_processing.exceptions import (
    IncompatibleImageModeError,
    InvalidImageError,
    InvalidParameterError,
)

if TYPE_CHECKING:
    from src.ingestion.models import IngestedPage


class ImageMode(str, Enum):
    """Canonical pixel domain tracked across preprocessing operations."""

    COLOR = "COLOR"
    GRAY = "GRAY"
    BINARY = "BINARY"


class BinaryPolarity(str, Enum):
    """Foreground/background intensity convention for binary document images."""

    DARK_INK_ON_LIGHT = "dark_ink_on_light"
    LIGHT_FOREGROUND_ON_DARK = "light_foreground_on_dark"


class BorderMode(str, Enum):
    """Boundary padding policy for spatial neighborhood and rotation operations."""

    REFLECT = "reflect"
    REPLICATE = "replicate"
    CONSTANT = "constant"
    IDENTITY = "identity"


class AlphaGrayscalePolicy(str, Enum):
    """Policy controlling how 4-channel RGBA images are converted to grayscale."""

    COMPOSITE_OVER_BACKGROUND = "composite_over_background"
    DROP_ALPHA = "drop_alpha"


class AdaptiveMethod(str, Enum):
    """Local reference estimator for adaptive thresholding."""

    MEAN = "mean"
    GAUSSIAN = "gaussian"


class StructuringElementShape(str, Enum):
    """Built-in morphological structuring element geometries."""

    RECTANGLE = "rectangle"
    CROSS = "cross"
    ELLIPSE = "ellipse"


class MorphologyOp(str, Enum):
    """Supported morphological operations."""

    ERODE = "erode"
    DILATE = "dilate"
    OPENING = "opening"
    CLOSING = "closing"


class InterpolationMode(str, Enum):
    """Pixel resampling rule for geometric rotation / deskew."""

    BILINEAR = "bilinear"
    NEAREST = "nearest"


_VALID_COLOR_SPACES: dict[ImageMode, tuple[str, ...]] = {
    ImageMode.COLOR: ("RGB", "RGBA"),
    ImageMode.GRAY: ("GRAY",),
    ImageMode.BINARY: ("BINARY",),
}


def validate_odd_kernel_size(name: str, value: Any, *, min_size: int = 3) -> int:
    """Validate that ``value`` is an odd integer >= ``min_size`` (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidParameterError(
            f"Parameter '{name}' must be an integer; got {value!r} ({type(value).__name__})."
        )
    if value < min_size:
        raise InvalidParameterError(
            f"Parameter '{name}' must be >= {min_size}; got {value}."
        )
    if value % 2 == 0:
        raise InvalidParameterError(
            f"Parameter '{name}' must be an odd integer; got even value {value}."
        )
    return value


def validate_positive_float(name: str, value: Any) -> float:
    """Validate that ``value`` is a finite strictly positive real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidParameterError(
            f"Parameter '{name}' must be a real number; got {value!r} ({type(value).__name__})."
        )
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise InvalidParameterError(
            f"Parameter '{name}' must be finite and > 0; got {value!r}."
        )
    return fval


def validate_finite_float(name: str, value: Any) -> float:
    """Validate that ``value`` is a finite real number (rejecting booleans, NaN, inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidParameterError(
            f"Parameter '{name}' must be a real number; got {value!r} ({type(value).__name__})."
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise InvalidParameterError(f"Parameter '{name}' must be finite; got {value!r}.")
    return fval


def validate_uint8_scalar(name: str, value: Any) -> int:
    """Validate that ``value`` is an integer within [0, 255] (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidParameterError(
            f"Parameter '{name}' must be an integer in [0, 255]; got {value!r} ({type(value).__name__})."
        )
    if value < 0 or value > 255:
        raise InvalidParameterError(
            f"Parameter '{name}' must be within [0, 255]; got {value}."
        )
    return value


def round_clip_uint8(arr: np.ndarray) -> np.ndarray:
    """Clip a real-valued array to [0.0, 255.0], round half-up, and cast to ``np.uint8``."""
    arr_f64 = np.asarray(arr, dtype=np.float64)
    clipped = np.clip(arr_f64, 0.0, 255.0)
    return np.floor(clipped + 0.5).astype(np.uint8)


@dataclass(frozen=True)
class PreprocessingImage:
    """Immutable image container carrying pixel data, domain mode, and provenance metadata."""

    data: np.ndarray
    mode: ImageMode
    color_space: Literal["RGB", "RGBA", "GRAY", "BINARY"]
    polarity: BinaryPolarity | None = None
    source_file_name: str | None = None
    source_sha256: str | None = None
    page_index: int | None = None
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.data, np.ndarray):
            raise InvalidImageError(
                f"PreprocessingImage.data must be a numpy.ndarray; got {type(self.data).__name__}."
            )
        if self.data.dtype != np.uint8:
            raise InvalidImageError(
                f"PreprocessingImage.data dtype must be uint8; got {self.data.dtype}."
            )
        if not isinstance(self.mode, ImageMode):
            raise InvalidImageError(f"Unsupported ImageMode: {self.mode!r}.")
        if self.color_space not in _VALID_COLOR_SPACES[self.mode]:
            raise InvalidImageError(
                f"color_space={self.color_space!r} is incompatible with mode={self.mode.value}."
            )

        if self.data.ndim not in (2, 3):
            raise InvalidImageError(
                f"Image array must be 2D or 3D; got ndim={self.data.ndim} (shape={self.data.shape})."
            )
        height, width = self.data.shape[0], self.data.shape[1]
        if height <= 0 or width <= 0:
            raise InvalidImageError(
                f"Image dimensions must be positive; got shape={self.data.shape}."
            )

        if self.mode == ImageMode.COLOR:
            expected_ch = 3 if self.color_space == "RGB" else 4
            if self.data.ndim != 3 or self.data.shape[2] != expected_ch:
                raise InvalidImageError(
                    f"COLOR image with color_space={self.color_space!r} must have shape "
                    f"(H, W, {expected_ch}); got {self.data.shape}."
                )
            if self.polarity is not None:
                raise InvalidImageError("COLOR image must have polarity=None.")
        elif self.mode == ImageMode.GRAY:
            if self.data.ndim != 2:
                raise InvalidImageError(
                    f"GRAY image must be 2D (H, W); got shape={self.data.shape}."
                )
            if self.polarity is not None:
                raise InvalidImageError("GRAY image must have polarity=None.")
        elif self.mode == ImageMode.BINARY:
            if self.data.ndim != 2:
                raise InvalidImageError(
                    f"BINARY image must be 2D (H, W); got shape={self.data.shape}."
                )
            if not isinstance(self.polarity, BinaryPolarity):
                raise InvalidImageError(
                    f"BINARY image requires a BinaryPolarity instance; got {self.polarity!r}."
                )
            if not bool(np.all((self.data == 0) | (self.data == 255))):
                raise InvalidImageError(
                    "BINARY image pixels must strictly belong to {0, 255}."
                )

        # Always own an immutable, C-contiguous copy so external callers cannot mutate state.
        arr_copy = np.array(self.data, dtype=np.uint8, copy=True, order="C")
        arr_copy.setflags(write=False)
        object.__setattr__(self, "data", arr_copy)

    @property
    def height(self) -> int:
        """Image height in pixels (axis 0)."""
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        """Image width in pixels (axis 1)."""
        return int(self.data.shape[1])

    @property
    def shape(self) -> tuple[int, ...]:
        """Pixel array shape ``(H, W)`` or ``(H, W, C)``."""
        return tuple(int(dim) for dim in self.data.shape)

    @property
    def channel_count(self) -> int:
        """Number of pixel channels (1 for GRAY/BINARY, 3 for RGB, 4 for RGBA)."""
        return 1 if self.data.ndim == 2 else int(self.data.shape[2])

    @classmethod
    def from_ingested_page(cls, page: IngestedPage) -> PreprocessingImage:
        """Construct an immutable ``PreprocessingImage`` from a Phase P01 ``IngestedPage``."""
        from src.ingestion.models import ColorMode, IngestedPage

        if not isinstance(page, IngestedPage):
            raise InvalidImageError(
                f"Expected IngestedPage; got {type(page).__name__}."
            )
        if page.color_mode == ColorMode.GRAY:
            mode = ImageMode.GRAY
            color_space: Literal["RGB", "RGBA", "GRAY", "BINARY"] = "GRAY"
        elif page.color_mode == ColorMode.RGB:
            mode = ImageMode.COLOR
            color_space = "RGB"
        elif page.color_mode == ColorMode.RGBA:
            mode = ImageMode.COLOR
            color_space = "RGBA"
        else:  # pragma: no cover
            raise InvalidImageError(f"Unsupported P01 ColorMode: {page.color_mode!r}.")

        return cls(
            data=page.image,
            mode=mode,
            color_space=color_space,
            polarity=None,
            source_file_name=page.source_file_name,
            source_sha256=page.source_sha256,
            page_index=page.page_index,
            warnings=page.warnings,
        )

    @classmethod
    def from_array(
        cls,
        array: np.ndarray,
        mode: ImageMode | None = None,
        *,
        polarity: BinaryPolarity | None = None,
        source_file_name: str | None = None,
        source_sha256: str | None = None,
        page_index: int | None = None,
        warnings: tuple[str, ...] = (),
    ) -> PreprocessingImage:
        """Wrap a raw ``np.uint8`` array as an immutable ``PreprocessingImage``."""
        if not isinstance(array, np.ndarray):
            raise InvalidImageError(
                f"Input image must be a numpy.ndarray or PreprocessingImage; got {type(array).__name__}."
            )
        if array.dtype != np.uint8:
            raise InvalidImageError(
                f"Input image dtype must be uint8; got {array.dtype}."
            )
        if array.ndim == 2:
            inferred_mode = mode if mode is not None else ImageMode.GRAY
            if inferred_mode == ImageMode.COLOR:
                raise InvalidImageError("Cannot treat a 2D array as ImageMode.COLOR.")
            if inferred_mode == ImageMode.BINARY:
                resolved_polarity = (
                    polarity if polarity is not None else BinaryPolarity.DARK_INK_ON_LIGHT
                )
                return cls(
                    data=array,
                    mode=ImageMode.BINARY,
                    color_space="BINARY",
                    polarity=resolved_polarity,
                    source_file_name=source_file_name,
                    source_sha256=source_sha256,
                    page_index=page_index,
                    warnings=warnings,
                )
            if polarity is not None:
                raise InvalidParameterError("polarity may only be set for ImageMode.BINARY.")
            return cls(
                data=array,
                mode=ImageMode.GRAY,
                color_space="GRAY",
                polarity=None,
                source_file_name=source_file_name,
                source_sha256=source_sha256,
                page_index=page_index,
                warnings=warnings,
            )

        if array.ndim == 3 and array.shape[2] in (3, 4):
            if mode is not None and mode != ImageMode.COLOR:
                raise IncompatibleImageModeError(
                    f"3D image with {array.shape[2]} channels must use ImageMode.COLOR; got {mode.value}."
                )
            if polarity is not None:
                raise InvalidParameterError("polarity may only be set for ImageMode.BINARY.")
            cs: Literal["RGB", "RGBA"] = "RGB" if array.shape[2] == 3 else "RGBA"
            return cls(
                data=array,
                mode=ImageMode.COLOR,
                color_space=cs,
                polarity=None,
                source_file_name=source_file_name,
                source_sha256=source_sha256,
                page_index=page_index,
                warnings=warnings,
            )

        raise InvalidImageError(
            f"Expected 2D (H, W) or 3D (H, W, 3|4) uint8 array; got shape={array.shape}."
        )

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable metadata summary without pixel buffers."""
        return {
            "mode": self.mode.value,
            "color_space": self.color_space,
            "polarity": self.polarity.value if self.polarity is not None else None,
            "width": self.width,
            "height": self.height,
            "channel_count": self.channel_count,
            "array_shape": list(self.shape),
            "array_dtype": str(self.data.dtype),
            "pixel_min": int(self.data.min()),
            "pixel_max": int(self.data.max()),
            "source_file_name": self.source_file_name,
            "source_sha256": self.source_sha256,
            "page_index": self.page_index,
            "warnings": list(self.warnings),
        }


def coerce_preprocessing_image(
    image: np.ndarray | PreprocessingImage,
    *,
    mode: ImageMode | None = None,
    polarity: BinaryPolarity | None = None,
) -> PreprocessingImage:
    """Normalize an array or ``PreprocessingImage`` into a validated ``PreprocessingImage``."""
    if isinstance(image, PreprocessingImage):
        return image
    return PreprocessingImage.from_array(image, mode=mode, polarity=polarity)


def validate_uint8_2d(
    image: np.ndarray | PreprocessingImage,
    *,
    allow_binary: bool = True,
    context: str = "",
) -> tuple[np.ndarray, PreprocessingImage]:
    """Validate that ``image`` is a 2D uint8 array (GRAY or optionally BINARY)."""
    prefix = f"{context}: " if context else ""
    wrapped = coerce_preprocessing_image(image)
    if wrapped.mode == ImageMode.COLOR:
        raise IncompatibleImageModeError(
            f"{prefix}Expected a single-channel 2D image (GRAY"
            f"{' or BINARY' if allow_binary else ''}); got COLOR ({wrapped.color_space})."
        )
    if not allow_binary and wrapped.mode == ImageMode.BINARY:
        raise IncompatibleImageModeError(
            f"{prefix}Operation requires continuous GRAY image; got BINARY."
        )
    return wrapped.data, wrapped


def _reflect_indices(length: int, pad_before: int, pad_after: int) -> np.ndarray:
    """Build valid 1D reflection indices for any positive ``length`` and padding size."""
    if length == 1:
        return np.zeros(pad_before + 1 + pad_after, dtype=np.intp)
    period = 2 * (length - 1)
    raw = np.arange(-pad_before, length + pad_after, dtype=np.intp)
    mod = np.mod(raw, period)
    return np.where(mod >= length, period - mod, mod)


def pad_image_2d(
    image: np.ndarray,
    pad_y: int,
    pad_x: int,
    *,
    border_mode: BorderMode = BorderMode.REFLECT,
    fill_value: int = 255,
) -> np.ndarray:
    """Pad a 2D ``uint8`` array safely, including tiny (1x1, 1xN, Nx1) dimensions."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise InvalidImageError(
            f"pad_image_2d requires a 2D uint8 array; got shape={image.shape}, dtype={image.dtype}."
        )
    if pad_y < 0 or pad_x < 0:
        raise InvalidParameterError(f"Padding sizes must be >= 0; got pad_y={pad_y}, pad_x={pad_x}.")
    if pad_y == 0 and pad_x == 0:
        return image.copy()

    if border_mode == BorderMode.CONSTANT:
        fv = validate_uint8_scalar("fill_value", fill_value)
        return np.pad(image, ((pad_y, pad_y), (pad_x, pad_x)), mode="constant", constant_values=fv)

    if border_mode == BorderMode.REPLICATE:
        return np.pad(image, ((pad_y, pad_y), (pad_x, pad_x)), mode="edge")

    if border_mode == BorderMode.REFLECT:
        height, width = image.shape
        iy = _reflect_indices(height, pad_y, pad_y)
        ix = _reflect_indices(width, pad_x, pad_x)
        return image[np.ix_(iy, ix)]

    raise InvalidParameterError(
        f"Unsupported border_mode for 2D padding: {border_mode!r}."
    )


@dataclass(frozen=True)
class HistogramResult:
    """256-bin intensity histogram, PMF, and CDF for a single-channel image."""

    counts: np.ndarray
    pmf: np.ndarray
    cdf: np.ndarray
    cdf_normalized: np.ndarray
    total_pixels: int

    def __post_init__(self) -> None:
        for field_name in ("counts", "pmf", "cdf", "cdf_normalized"):
            arr = np.array(getattr(self, field_name), copy=True)
            arr.setflags(write=False)
            object.__setattr__(self, field_name, arr)

    def to_dict(self) -> dict[str, Any]:
        """Convert histogram arrays and summary counts to JSON-serializable Python types."""
        return {
            "total_pixels": self.total_pixels,
            "counts": [int(x) for x in self.counts],
            "pmf": [float(x) for x in self.pmf],
            "cdf": [int(x) for x in self.cdf],
            "cdf_normalized": [float(x) for x in self.cdf_normalized],
        }


@dataclass(frozen=True)
class ContrastMetrics:
    """Quantitative intensity spread and contrast descriptors for a 2D image."""

    min_intensity: int
    max_intensity: int
    dynamic_range: int
    mean_intensity: float
    std_intensity: float
    p5_intensity: float
    p95_intensity: float
    percentile_range_90: float
    michelson_contrast: float
    is_constant: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert contrast metrics to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class EqualizationResult:
    """Output bundle from global histogram equalization including LUT and before/after stats."""

    image: PreprocessingImage
    lut: np.ndarray
    histogram_before: HistogramResult
    histogram_after: HistogramResult
    contrast_before: ContrastMetrics
    contrast_after: ContrastMetrics
    was_constant: bool

    def __post_init__(self) -> None:
        lut_arr = np.array(self.lut, dtype=np.uint8, copy=True)
        lut_arr.setflags(write=False)
        object.__setattr__(self, "lut", lut_arr)

    def to_dict(self) -> dict[str, Any]:
        """Return a concise JSON-serializable summary of equalization behavior."""
        return {
            "was_constant": self.was_constant,
            "lut": [int(x) for x in self.lut],
            "contrast_before": self.contrast_before.to_dict(),
            "contrast_after": self.contrast_after.to_dict(),
            "image": self.image.to_metadata_dict(),
        }


@dataclass(frozen=True)
class OtsuResult:
    """Output bundle from from-scratch Otsu global thresholding."""

    image: PreprocessingImage
    threshold: int
    tied_threshold_range: tuple[int, int]
    between_class_variance: np.ndarray
    total_variance: float
    separability: float
    was_constant: bool

    def __post_init__(self) -> None:
        bcv = np.array(self.between_class_variance, dtype=np.float64, copy=True)
        bcv.setflags(write=False)
        object.__setattr__(self, "between_class_variance", bcv)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of Otsu threshold selection."""
        return {
            "threshold": self.threshold,
            "tied_threshold_range": list(self.tied_threshold_range),
            "max_between_class_variance": float(np.max(self.between_class_variance)),
            "total_variance": self.total_variance,
            "separability": self.separability,
            "was_constant": self.was_constant,
            "image": self.image.to_metadata_dict(),
        }


@dataclass(frozen=True)
class SkewEstimate:
    """Skew estimation output produced by horizontal projection-profile variance search."""

    skew_angle_deg: float
    correction_angle_deg: float
    tested_angles_deg: tuple[float, ...]
    projection_variances: tuple[float, ...]
    confidence_ratio: float
    ink_pixel_count: int
    is_degenerate: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert skew estimate metrics to a JSON-serializable dictionary."""
        return {
            "skew_angle_deg": self.skew_angle_deg,
            "correction_angle_deg": self.correction_angle_deg,
            "confidence_ratio": self.confidence_ratio,
            "ink_pixel_count": self.ink_pixel_count,
            "is_degenerate": self.is_degenerate,
            "tested_angle_count": len(self.tested_angles_deg),
        }


@dataclass(frozen=True)
class DeskewResult:
    """Combined output of skew estimation and geometric rotation correction."""

    image: PreprocessingImage
    estimate: SkewEstimate
    interpolation: InterpolationMode
    border_mode: BorderMode

    def to_dict(self) -> dict[str, Any]:
        """Convert deskew metadata and estimate to a JSON-serializable dictionary."""
        return {
            "estimate": self.estimate.to_dict(),
            "interpolation": self.interpolation.value,
            "border_mode": self.border_mode.value,
            "image": self.image.to_metadata_dict(),
        }
