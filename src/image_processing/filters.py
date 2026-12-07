"""Algorithms 4 & 5: From-scratch 2D median filtering, Gaussian kernel, and 2D convolution."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.image_processing.exceptions import InvalidParameterError
from src.image_processing.models import (
    BorderMode,
    ImageMode,
    PreprocessingImage,
    pad_image_2d,
    round_clip_uint8,
    validate_odd_kernel_size,
    validate_positive_float,
    validate_uint8_2d,
    validate_uint8_scalar,
)

_SPATIAL_BORDER_MODES = frozenset({BorderMode.REFLECT, BorderMode.REPLICATE, BorderMode.CONSTANT})


def _validate_spatial_border(border_mode: BorderMode, fill_value: int) -> int:
    """Validate spatial border mode and constant fill value."""
    if not isinstance(border_mode, BorderMode) or border_mode not in _SPATIAL_BORDER_MODES:
        raise InvalidParameterError(
            f"border_mode must be one of REFLECT, REPLICATE, CONSTANT; got {border_mode!r}."
        )
    return validate_uint8_scalar("fill_value", fill_value)


def median_filter(
    image: np.ndarray | PreprocessingImage,
    *,
    kernel_size: int = 3,
    border_mode: BorderMode = BorderMode.REFLECT,
    fill_value: int = 255,
) -> PreprocessingImage:
    """Apply non-linear 2D median filtering on a ``GRAY`` image to suppress impulse noise.

    Uses explicit border padding, sliding ``k x k`` windows, and exact middle-order
    selection via ``np.partition`` (because ``k * k`` is always odd).
    """
    arr, wrapped = validate_uint8_2d(image, allow_binary=False, context="median_filter")
    k = validate_odd_kernel_size("kernel_size", kernel_size, min_size=3)
    fv = _validate_spatial_border(border_mode, fill_value)

    radius = k // 2
    padded = pad_image_2d(arr, radius, radius, border_mode=border_mode, fill_value=fv)
    windows = sliding_window_view(padded, (k, k))
    height, width = arr.shape
    flat_windows = windows.reshape(height, width, k * k)
    mid_idx = (k * k) // 2
    filtered = np.partition(flat_windows, mid_idx, axis=-1)[..., mid_idx].astype(np.uint8)

    return PreprocessingImage(
        data=filtered,
        mode=ImageMode.GRAY,
        color_space="GRAY",
        polarity=None,
        source_file_name=wrapped.source_file_name,
        source_sha256=wrapped.source_sha256,
        page_index=wrapped.page_index,
        warnings=wrapped.warnings,
    )


def gaussian_kernel_2d(kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Construct a normalized 2D isotropic Gaussian kernel in ``float64``."""
    k = validate_odd_kernel_size("kernel_size", kernel_size, min_size=3)
    sigma_val = validate_positive_float("sigma", sigma)
    radius = k // 2
    coords = np.arange(-radius, radius + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    raw = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma_val * sigma_val))
    return raw / float(np.sum(raw))


def _validate_convolution_kernel(kernel: np.ndarray) -> np.ndarray:
    """Validate that ``kernel`` is a finite 2D numeric array with odd positive dimensions."""
    if not isinstance(kernel, np.ndarray):
        raise InvalidParameterError(
            f"kernel must be a numpy.ndarray; got {type(kernel).__name__}."
        )
    if kernel.ndim != 2:
        raise InvalidParameterError(f"kernel must be 2D; got ndim={kernel.ndim}.")
    if kernel.dtype == np.bool_ or not np.issubdtype(kernel.dtype, np.number):
        raise InvalidParameterError(
            f"kernel must have a numeric (non-boolean) dtype; got {kernel.dtype}."
        )
    kh, kw = kernel.shape
    if kh <= 0 or kw <= 0 or kh % 2 == 0 or kw % 2 == 0:
        raise InvalidParameterError(
            f"kernel dimensions must be positive odd integers; got shape={kernel.shape}."
        )
    kernel_f64 = np.asarray(kernel, dtype=np.float64)
    if not bool(np.all(np.isfinite(kernel_f64))):
        raise InvalidParameterError("kernel must contain only finite values.")
    return kernel_f64


def convolve2d(
    image: np.ndarray | PreprocessingImage,
    kernel: np.ndarray,
    *,
    border_mode: BorderMode = BorderMode.REFLECT,
    fill_value: int = 255,
    return_float: bool = False,
) -> np.ndarray:
    """Perform true 2D discrete linear convolution (with 180-degree kernel flip) in ``float64``."""
    arr, _ = validate_uint8_2d(image, allow_binary=False, context="convolve2d")
    kernel_f64 = _validate_convolution_kernel(kernel)
    fv = _validate_spatial_border(border_mode, fill_value)

    kh, kw = kernel_f64.shape
    pad_y, pad_x = kh // 2, kw // 2
    padded = pad_image_2d(arr, pad_y, pad_x, border_mode=border_mode, fill_value=fv).astype(
        np.float64
    )

    # True discrete convolution flips the kernel by 180 degrees along both spatial axes.
    flipped = kernel_f64[::-1, ::-1]
    height, width = arr.shape
    acc = np.zeros((height, width), dtype=np.float64)

    for u in range(kh):
        for v in range(kw):
            weight = float(flipped[u, v])
            if weight != 0.0:
                acc += weight * padded[u : u + height, v : v + width]

    if return_float:
        return acc
    return round_clip_uint8(acc)


def gaussian_blur(
    image: np.ndarray | PreprocessingImage,
    *,
    kernel_size: int = 5,
    sigma: float = 1.0,
    border_mode: BorderMode = BorderMode.REFLECT,
    fill_value: int = 255,
) -> PreprocessingImage:
    """Apply linear 2D Gaussian smoothing to a continuous ``GRAY`` image."""
    arr, wrapped = validate_uint8_2d(image, allow_binary=False, context="gaussian_blur")
    kernel = gaussian_kernel_2d(kernel_size=kernel_size, sigma=sigma)
    blurred = convolve2d(
        arr,
        kernel,
        border_mode=border_mode,
        fill_value=fill_value,
        return_float=False,
    )
    return PreprocessingImage(
        data=blurred,
        mode=ImageMode.GRAY,
        color_space="GRAY",
        polarity=None,
        source_file_name=wrapped.source_file_name,
        source_sha256=wrapped.source_sha256,
        page_index=wrapped.page_index,
        warnings=wrapped.warnings,
    )
