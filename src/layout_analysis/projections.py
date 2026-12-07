"""From-scratch horizontal and vertical projection profiles and 1D band/valley analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from src.layout_analysis.exceptions import InvalidLayoutConfigError, InvalidLayoutInputError
from src.layout_analysis.models import ConnectedComponent


@dataclass(frozen=True)
class ProjectionProfile1D:
    """1D foreground pixel projection counts, smoothed curve, active bands, and valleys."""

    axis: Literal["horizontal", "vertical"]
    counts: np.ndarray
    smoothed: np.ndarray
    active_bands: tuple[tuple[int, int], ...]
    valleys: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        for name in ("counts", "smoothed"):
            arr = np.array(getattr(self, name), copy=True)
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)


def _validate_2d_mask(fg_mask: np.ndarray) -> np.ndarray:
    if not isinstance(fg_mask, np.ndarray) or fg_mask.ndim != 2:
        raise InvalidLayoutInputError("Projection profile requires a 2D numpy.ndarray mask.")
    if fg_mask.shape[0] <= 0 or fg_mask.shape[1] <= 0:
        raise InvalidLayoutInputError(f"Mask dimensions must be positive; got {fg_mask.shape}.")
    return fg_mask if fg_mask.dtype == np.bool_ else (fg_mask != 0)


def compute_horizontal_projection(fg_mask: np.ndarray) -> np.ndarray:
    """Sum foreground pixels along each horizontal row, returning shape ``(H,)`` ``int64``."""
    mask_bool = _validate_2d_mask(fg_mask)
    return np.sum(mask_bool, axis=1, dtype=np.int64)


def compute_vertical_projection(fg_mask: np.ndarray) -> np.ndarray:
    """Sum foreground pixels along each vertical column, returning shape ``(W,)`` ``int64``."""
    mask_bool = _validate_2d_mask(fg_mask)
    return np.sum(mask_bool, axis=0, dtype=np.int64)


def smooth_profile_1d(counts: np.ndarray, window_size: int = 3) -> np.ndarray:
    """Apply a reflect-padded 1D moving-average filter in ``float64``."""
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1 or window_size % 2 == 0:
        raise InvalidLayoutConfigError(
            f"window_size must be a positive odd integer; got {window_size!r}."
        )
    arr = np.asarray(counts, dtype=np.float64)
    if arr.ndim != 1:
        raise InvalidLayoutInputError(f"counts must be 1D; got shape={arr.shape}.")
    if window_size == 1 or arr.size <= 1:
        return arr.copy()

    pad = window_size // 2
    padded = np.pad(arr, (pad, pad), mode="reflect")
    kernel = np.full(window_size, 1.0 / float(window_size), dtype=np.float64)
    return np.convolve(padded, kernel, mode="valid")


def extract_active_bands_1d(
    values: np.ndarray,
    *,
    min_value: float = 1.0,
    merge_gap: int = 0,
    min_band_length: int = 1,
) -> tuple[tuple[int, int], ...]:
    """Extract contiguous half-open intervals ``[start, end)`` where ``values >= min_value``."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise InvalidLayoutInputError(f"values must be 1D; got shape={arr.shape}.")
    if merge_gap < 0:
        raise InvalidLayoutConfigError(f"merge_gap must be >= 0; got {merge_gap}.")
    if min_band_length < 1:
        raise InvalidLayoutConfigError(f"min_band_length must be >= 1; got {min_band_length}.")

    active = arr >= float(min_value)
    if not bool(np.any(active)):
        return ()

    padded = np.pad(active, (1, 1), mode="constant", constant_values=False)
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    raw_bands = [(int(edges[k]), int(edges[k + 1])) for k in range(0, len(edges), 2)]

    merged: list[tuple[int, int]] = [raw_bands[0]]
    for start, end in raw_bands[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= merge_gap:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))

    filtered = tuple((s, e) for s, e in merged if (e - s) >= min_band_length)
    return filtered


def extract_valleys_1d(
    active_bands: tuple[tuple[int, int], ...],
    *,
    min_valley_width: int = 1,
) -> tuple[tuple[int, int], ...]:
    """Return interior silent intervals ``[prev_end, next_start)`` between active bands."""
    if min_valley_width < 1:
        raise InvalidLayoutConfigError(f"min_valley_width must be >= 1; got {min_valley_width}.")
    if len(active_bands) < 2:
        return ()
    valleys: list[tuple[int, int]] = []
    for idx in range(len(active_bands) - 1):
        v0 = active_bands[idx][1]
        v1 = active_bands[idx + 1][0]
        if v1 - v0 >= min_valley_width:
            valleys.append((v0, v1))
    return tuple(valleys)


def build_projection_profile(
    fg_mask: np.ndarray,
    axis: Literal["horizontal", "vertical"],
    *,
    smooth_window: int = 3,
    min_value: float = 1.0,
    merge_gap: int = 0,
    min_band_length: int = 1,
    min_valley_width: int = 1,
) -> ProjectionProfile1D:
    """Compute counts, smoothed curve, active bands, and interior valleys along an axis."""
    if axis == "horizontal":
        counts = compute_horizontal_projection(fg_mask)
    elif axis == "vertical":
        counts = compute_vertical_projection(fg_mask)
    else:
        raise InvalidLayoutConfigError(f"axis must be 'horizontal' or 'vertical'; got {axis!r}.")

    smoothed = smooth_profile_1d(counts, window_size=smooth_window)
    active = extract_active_bands_1d(
        counts.astype(np.float64),
        min_value=min_value,
        merge_gap=merge_gap,
        min_band_length=min_band_length,
    )
    valleys = extract_valleys_1d(active, min_valley_width=min_valley_width)
    return ProjectionProfile1D(
        axis=axis,
        counts=counts,
        smoothed=smoothed,
        active_bands=active,
        valleys=valleys,
    )


def build_component_mask(
    page_shape: tuple[int, int],
    components: Sequence[ConnectedComponent],
    *,
    label_map: np.ndarray | None = None,
) -> np.ndarray:
    """Build a boolean foreground mask containing only the pixels of ``components``."""
    height, width = page_shape
    if not components:
        return np.zeros((height, width), dtype=bool)

    if label_map is not None:
        max_id = int(label_map.max())
        lut = np.zeros(max_id + 1, dtype=bool)
        for comp in components:
            if 0 < comp.component_id <= max_id:
                lut[comp.component_id] = True
        return lut[label_map]

    mask = np.zeros((height, width), dtype=bool)
    for comp in components:
        b = comp.bbox
        mask[b.y_min : b.y_max, b.x_min : b.x_max] = True
    return mask
