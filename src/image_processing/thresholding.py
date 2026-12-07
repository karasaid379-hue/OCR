"""Algorithms 6 & 7: Global, Otsu (from-scratch), and local adaptive thresholding."""

from __future__ import annotations

import numpy as np

from src.image_processing.exceptions import InvalidParameterError
from src.image_processing.filters import convolve2d, gaussian_kernel_2d
from src.image_processing.histogram import compute_histogram
from src.image_processing.models import (
    AdaptiveMethod,
    BinaryPolarity,
    BorderMode,
    ImageMode,
    OtsuResult,
    PreprocessingImage,
    pad_image_2d,
    validate_finite_float,
    validate_odd_kernel_size,
    validate_positive_float,
    validate_uint8_2d,
    validate_uint8_scalar,
)

_ADAPTIVE_BORDER_MODES = frozenset({BorderMode.REFLECT, BorderMode.REPLICATE, BorderMode.CONSTANT})


def _validate_polarity(polarity: BinaryPolarity) -> BinaryPolarity:
    if not isinstance(polarity, BinaryPolarity):
        raise InvalidParameterError(
            f"polarity must be a BinaryPolarity; got {polarity!r}."
        )
    return polarity


def _ink_mask_to_binary_uint8(
    is_ink: np.ndarray,
    polarity: BinaryPolarity,
) -> np.ndarray:
    """Convert boolean ink mask into ``{0, 255}`` uint8 array according to ``polarity``."""
    if polarity == BinaryPolarity.DARK_INK_ON_LIGHT:
        return np.where(is_ink, 0, 255).astype(np.uint8)
    return np.where(is_ink, 255, 0).astype(np.uint8)


def threshold_global(
    image: np.ndarray | PreprocessingImage,
    threshold: int,
    *,
    polarity: BinaryPolarity = BinaryPolarity.DARK_INK_ON_LIGHT,
) -> PreprocessingImage:
    """Binarize a continuous ``GRAY`` image with an explicit scalar threshold in [0, 255].

    Under ``DARK_INK_ON_LIGHT`` polarity, pixels ``<= threshold`` become ink (``0``)
    and pixels ``> threshold`` become paper (``255``).
    """
    arr, wrapped = validate_uint8_2d(image, allow_binary=False, context="threshold_global")
    t = validate_uint8_scalar("threshold", threshold)
    pol = _validate_polarity(polarity)

    is_ink = arr <= t
    binary = _ink_mask_to_binary_uint8(is_ink, pol)
    return PreprocessingImage(
        data=binary,
        mode=ImageMode.BINARY,
        color_space="BINARY",
        polarity=pol,
        source_file_name=wrapped.source_file_name,
        source_sha256=wrapped.source_sha256,
        page_index=wrapped.page_index,
        warnings=wrapped.warnings,
    )


def compute_otsu_threshold(
    image: np.ndarray | PreprocessingImage,
) -> tuple[int, tuple[int, int], np.ndarray, float, float, bool]:
    """Compute Otsu's optimal global threshold from scratch via between-class variance.

    Returns ``(threshold, tied_range, between_class_variance_255, total_variance,
    separability_eta, was_constant)``.
    """
    arr, wrapped = validate_uint8_2d(image, allow_binary=False, context="compute_otsu_threshold")
    hist = compute_histogram(wrapped)
    pmf = hist.pmf

    levels = np.arange(256, dtype=np.float64)
    mu_total = float(np.sum(levels * pmf))
    total_variance = float(np.sum(((levels - mu_total) ** 2) * pmf))

    if total_variance == 0.0 or int(np.count_nonzero(hist.counts)) <= 1:
        sigma_b2_zero = np.zeros(255, dtype=np.float64)
        return 127, (127, 127), sigma_b2_zero, 0.0, 0.0, True

    w0 = np.cumsum(pmf)[:-1]
    w1 = 1.0 - w0
    mu_cum = np.cumsum(levels * pmf)[:-1]

    sigma_b2 = np.zeros(255, dtype=np.float64)
    valid = (w0 > 0.0) & (w1 > 0.0)
    sigma_b2[valid] = ((mu_total * w0[valid] - mu_cum[valid]) ** 2) / (w0[valid] * w1[valid])

    max_bcv = float(np.max(sigma_b2))
    tied_indices = np.flatnonzero(np.isclose(sigma_b2, max_bcv, rtol=1e-12, atol=1e-12))
    t_first = int(tied_indices[0])
    t_last = int(tied_indices[-1])
    t_star = (t_first + t_last) // 2
    separability = float(np.clip(max_bcv / total_variance, 0.0, 1.0))
    return t_star, (t_first, t_last), sigma_b2, total_variance, separability, False


def threshold_otsu(
    image: np.ndarray | PreprocessingImage,
    *,
    polarity: BinaryPolarity = BinaryPolarity.DARK_INK_ON_LIGHT,
) -> OtsuResult:
    """Select an automatic threshold using Otsu's method and binarize a ``GRAY`` image."""
    arr, wrapped = validate_uint8_2d(image, allow_binary=False, context="threshold_otsu")
    pol = _validate_polarity(polarity)
    t_star, tied_range, sigma_b2, total_var, separability, was_constant = compute_otsu_threshold(
        wrapped
    )
    binary_img = threshold_global(wrapped, t_star, polarity=pol)
    return OtsuResult(
        image=binary_img,
        threshold=t_star,
        tied_threshold_range=tied_range,
        between_class_variance=sigma_b2,
        total_variance=total_var,
        separability=separability,
        was_constant=was_constant,
    )


def compute_integral_image(image_float: np.ndarray) -> np.ndarray:
    """Compute a zero-bordered 2D summed-area table (shape ``(H + 1, W + 1)``) in ``float64``."""
    arr = np.asarray(image_float, dtype=np.float64)
    if arr.ndim != 2:
        raise InvalidParameterError(
            f"compute_integral_image requires a 2D array; got shape={arr.shape}."
        )
    height, width = arr.shape
    sat = np.zeros((height + 1, width + 1), dtype=np.float64)
    sat[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)
    return sat


def adaptive_threshold(
    image: np.ndarray | PreprocessingImage,
    *,
    block_size: int = 31,
    c_offset: float = 10.0,
    method: AdaptiveMethod = AdaptiveMethod.MEAN,
    sigma: float | None = None,
    border_mode: BorderMode = BorderMode.REFLECT,
    fill_value: int = 255,
    polarity: BinaryPolarity = BinaryPolarity.DARK_INK_ON_LIGHT,
) -> PreprocessingImage:
    """Binarize a ``GRAY`` image using local neighborhood thresholds ``T(y,x) = M(y,x) - C``.

    ``AdaptiveMethod.MEAN`` evaluates the local arithmetic mean in ``O(H * W)`` time
    via a 2D integral image; ``AdaptiveMethod.GAUSSIAN`` uses 2D Gaussian convolution.
    Strictly constant images map intensities ``<= 127`` to ink and ``> 127`` to paper.
    """
    arr, wrapped = validate_uint8_2d(image, allow_binary=False, context="adaptive_threshold")
    k = validate_odd_kernel_size("block_size", block_size, min_size=3)
    c_val = validate_finite_float("c_offset", c_offset)
    if not isinstance(method, AdaptiveMethod):
        raise InvalidParameterError(f"method must be an AdaptiveMethod; got {method!r}.")
    if not isinstance(border_mode, BorderMode) or border_mode not in _ADAPTIVE_BORDER_MODES:
        raise InvalidParameterError(
            f"border_mode must be REFLECT, REPLICATE, or CONSTANT; got {border_mode!r}."
        )
    fv = validate_uint8_scalar("fill_value", fill_value)
    pol = _validate_polarity(polarity)

    if sigma is not None:
        resolved_sigma = validate_positive_float("sigma", sigma)
    else:
        resolved_sigma = max(0.3 * ((k - 1) * 0.5 - 1.0) + 0.8, 0.5)

    # Degenerate constant-image safeguard: preserve all-black (<=127) vs all-white (>127).
    min_px = int(arr.min())
    max_px = int(arr.max())
    if min_px == max_px:
        is_ink = np.full(arr.shape, min_px <= 127, dtype=bool)
        return PreprocessingImage(
            data=_ink_mask_to_binary_uint8(is_ink, pol),
            mode=ImageMode.BINARY,
            color_space="BINARY",
            polarity=pol,
            source_file_name=wrapped.source_file_name,
            source_sha256=wrapped.source_sha256,
            page_index=wrapped.page_index,
            warnings=wrapped.warnings,
        )

    radius = k // 2
    if method == AdaptiveMethod.MEAN:
        padded = pad_image_2d(arr, radius, radius, border_mode=border_mode, fill_value=fv)
        sat = compute_integral_image(padded.astype(np.float64))
        local_sum = sat[k:, k:] - sat[:-k, k:] - sat[k:, :-k] + sat[:-k, :-k]
        local_ref = local_sum / float(k * k)
    else:
        kernel = gaussian_kernel_2d(kernel_size=k, sigma=resolved_sigma)
        local_ref = convolve2d(
            arr,
            kernel,
            border_mode=border_mode,
            fill_value=fv,
            return_float=True,
        )

    local_threshold = local_ref - c_val
    is_ink = arr.astype(np.float64) <= local_threshold
    binary = _ink_mask_to_binary_uint8(is_ink, pol)

    return PreprocessingImage(
        data=binary,
        mode=ImageMode.BINARY,
        color_space="BINARY",
        polarity=pol,
        source_file_name=wrapped.source_file_name,
        source_sha256=wrapped.source_sha256,
        page_index=wrapped.page_index,
        warnings=wrapped.warnings,
    )
