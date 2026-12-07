"""Algorithms 2 & 3: Intensity histogram, contrast analysis, and global histogram equalization."""

from __future__ import annotations

import numpy as np

from src.image_processing.models import (
    ContrastMetrics,
    EqualizationResult,
    HistogramResult,
    ImageMode,
    PreprocessingImage,
    round_clip_uint8,
    validate_uint8_2d,
)


def compute_histogram(image: np.ndarray | PreprocessingImage) -> HistogramResult:
    """Compute the 256-bin intensity histogram, PMF, and CDF for a 2D ``uint8`` image."""
    arr, _ = validate_uint8_2d(image, allow_binary=True, context="compute_histogram")
    counts = np.bincount(arr.ravel(), minlength=256).astype(np.int64)
    total_pixels = int(arr.size)
    pmf = counts.astype(np.float64) / float(total_pixels)
    cdf = np.cumsum(counts, dtype=np.int64)
    cdf_normalized = cdf.astype(np.float64) / float(total_pixels)
    return HistogramResult(
        counts=counts,
        pmf=pmf,
        cdf=cdf,
        cdf_normalized=cdf_normalized,
        total_pixels=total_pixels,
    )


def analyze_contrast(image: np.ndarray | PreprocessingImage) -> ContrastMetrics:
    """Compute quantitative dynamic range, spread, and Michelson contrast for a 2D image."""
    arr, _ = validate_uint8_2d(image, allow_binary=True, context="analyze_contrast")
    min_val = int(arr.min())
    max_val = int(arr.max())
    dynamic_range = max_val - min_val
    arr_f64 = arr.astype(np.float64)
    mean_val = float(np.mean(arr_f64))
    std_val = float(np.std(arr_f64))
    p5, p95 = np.percentile(arr_f64, [5.0, 95.0])
    p5_val = float(p5)
    p95_val = float(p95)
    denom = float(max_val + min_val)
    michelson = float(dynamic_range / denom) if denom > 0.0 else 0.0
    return ContrastMetrics(
        min_intensity=min_val,
        max_intensity=max_val,
        dynamic_range=dynamic_range,
        mean_intensity=mean_val,
        std_intensity=std_val,
        p5_intensity=p5_val,
        p95_intensity=p95_val,
        percentile_range_90=p95_val - p5_val,
        michelson_contrast=michelson,
        is_constant=(min_val == max_val),
    )


def equalize_histogram(image: np.ndarray | PreprocessingImage) -> EqualizationResult:
    """Apply global CDF-based histogram equalization to a continuous ``GRAY`` image.

    Returns the equalized ``GRAY`` image, the 256-entry integer Lookup Table (LUT),
    and before/after histograms and contrast descriptors. Constant images safely
    return an identity LUT without division by zero.
    """
    arr, wrapped = validate_uint8_2d(
        image, allow_binary=False, context="equalize_histogram"
    )
    hist_before = compute_histogram(wrapped)
    contrast_before = analyze_contrast(wrapped)

    if contrast_before.is_constant:
        lut = np.arange(256, dtype=np.uint8)
        out_img = PreprocessingImage(
            data=arr,
            mode=ImageMode.GRAY,
            color_space="GRAY",
            polarity=None,
            source_file_name=wrapped.source_file_name,
            source_sha256=wrapped.source_sha256,
            page_index=wrapped.page_index,
            warnings=wrapped.warnings,
        )
        return EqualizationResult(
            image=out_img,
            lut=lut,
            histogram_before=hist_before,
            histogram_after=compute_histogram(out_img),
            contrast_before=contrast_before,
            contrast_after=analyze_contrast(out_img),
            was_constant=True,
        )

    nonzero_indices = np.flatnonzero(hist_before.counts > 0)
    cdf_min = int(hist_before.cdf[nonzero_indices[0]])
    denom = float(hist_before.total_pixels - cdf_min)

    lut_float = np.zeros(256, dtype=np.float64)
    active = hist_before.cdf > 0
    lut_float[active] = ((hist_before.cdf[active].astype(np.float64) - cdf_min) / denom) * 255.0
    lut = round_clip_uint8(lut_float)

    equalized_arr = lut[arr]
    out_img = PreprocessingImage(
        data=equalized_arr,
        mode=ImageMode.GRAY,
        color_space="GRAY",
        polarity=None,
        source_file_name=wrapped.source_file_name,
        source_sha256=wrapped.source_sha256,
        page_index=wrapped.page_index,
        warnings=wrapped.warnings,
    )
    return EqualizationResult(
        image=out_img,
        lut=lut,
        histogram_before=hist_before,
        histogram_after=compute_histogram(out_img),
        contrast_before=contrast_before,
        contrast_after=analyze_contrast(out_img),
        was_constant=False,
    )
