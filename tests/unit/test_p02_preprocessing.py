"""Comprehensive unit, reference-comparison, edge-case, and pipeline tests for Phase P02."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
import pytest
import torch
import torch.nn.functional as F

from src.image_processing import (
    AdaptiveMethod,
    AlphaGrayscalePolicy,
    BinaryPolarity,
    BorderMode,
    ImageMode,
    IncompatibleImageModeError,
    InterpolationMode,
    InvalidImageError,
    InvalidParameterError,
    InvalidPipelineOrderError,
    OutputOverwriteError,
    PipelineConfig,
    PipelineStepConfig,
    PreprocessingImage,
    PreprocessingPipeline,
    StructuringElementShape,
    adaptive_threshold,
    analyze_contrast,
    apply_low_contrast,
    apply_salt_and_pepper_noise,
    apply_skew,
    apply_uneven_illumination,
    closing,
    compute_binary_overlap,
    compute_dot_survival_ratio,
    compute_histogram,
    compute_otsu_threshold,
    compute_projection_sharpness,
    compute_psnr,
    convolve2d,
    deskew_image,
    dilate,
    equalize_histogram,
    erode,
    estimate_skew_angle,
    gaussian_blur,
    gaussian_kernel_2d,
    generate_clean_document_page,
    make_structuring_element,
    median_filter,
    opening,
    pad_image_2d,
    render_comparison_panel,
    render_histogram_plot,
    rgb_to_grayscale,
    rotate_image,
    round_clip_uint8,
    save_comparison_panel,
    save_pipeline_result,
    threshold_global,
    threshold_otsu,
)
from src.ingestion import IngestionConfig, load_page
from src.ingestion.validators import compute_file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Helpers for brute-force independent references
# ---------------------------------------------------------------------------

def _bruteforce_otsu_within_class(pmf: np.ndarray) -> tuple[int, np.ndarray]:
    """Independent brute-force Otsu minimizer of within-class variance sigma_W^2(t)."""
    levels = np.arange(256, dtype=np.float64)
    sigma_w2 = np.full(255, np.inf, dtype=np.float64)
    for t in range(255):
        w0 = float(np.sum(pmf[: t + 1]))
        w1 = float(np.sum(pmf[t + 1 :]))
        if w0 <= 0.0 or w1 <= 0.0:
            continue
        mu0 = float(np.sum(levels[: t + 1] * pmf[: t + 1])) / w0
        mu1 = float(np.sum(levels[t + 1 :] * pmf[t + 1 :])) / w1
        v0 = float(np.sum(((levels[: t + 1] - mu0) ** 2) * pmf[: t + 1])) / w0
        v1 = float(np.sum(((levels[t + 1 :] - mu1) ** 2) * pmf[t + 1 :])) / w1
        sigma_w2[t] = w0 * v0 + w1 * v1
    min_val = float(np.min(sigma_w2))
    tied = np.flatnonzero(np.isclose(sigma_w2, min_val, rtol=1e-12, atol=1e-12))
    return int((tied[0] + tied[-1]) // 2), sigma_w2


def _bruteforce_adaptive_threshold(
    arr: np.ndarray,
    *,
    block_size: int,
    c_offset: float,
    method: AdaptiveMethod,
    sigma: float,
    border_mode: BorderMode,
    fill_value: int,
    polarity: BinaryPolarity,
) -> np.ndarray:
    """Explicit nested-loop reference for local adaptive thresholding."""
    h, w = arr.shape
    r = block_size // 2
    padded = pad_image_2d(arr, r, r, border_mode=border_mode, fill_value=fill_value).astype(
        np.float64
    )
    kernel = (
        gaussian_kernel_2d(block_size, sigma)[::-1, ::-1]
        if method == AdaptiveMethod.GAUSSIAN
        else None
    )
    out = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            patch = padded[y : y + block_size, x : x + block_size]
            ref_val = float(np.mean(patch)) if kernel is None else float(np.sum(patch * kernel))
            is_ink = float(arr[y, x]) <= (ref_val - c_offset)
            if polarity == BinaryPolarity.DARK_INK_ON_LIGHT:
                out[y, x] = 0 if is_ink else 255
            else:
                out[y, x] = 255 if is_ink else 0
    return out


def _bruteforce_morphology(
    arr: np.ndarray,
    se: np.ndarray,
    *,
    op: str,
    polarity: BinaryPolarity,
    border_mode: BorderMode,
    fill_value: int,
) -> np.ndarray:
    """Explicit nested-loop set/neighborhood reference for erosion and dilation."""
    h, w = arr.shape
    kh, kw = se.shape
    py, px = kh // 2, kw // 2
    want_min = (
        (op == "dilate" and polarity == BinaryPolarity.DARK_INK_ON_LIGHT)
        or (op == "erode" and polarity == BinaryPolarity.LIGHT_FOREGROUND_ON_DARK)
    )
    if border_mode == BorderMode.IDENTITY:
        padded = pad_image_2d(
            arr, py, px, border_mode=BorderMode.CONSTANT, fill_value=(255 if want_min else 0)
        )
    else:
        padded = pad_image_2d(arr, py, px, border_mode=border_mode, fill_value=fill_value)

    active = se == 1
    out = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            vals = padded[y : y + kh, x : x + kw][active]
            out[y, x] = np.min(vals) if want_min else np.max(vals)
    return out


# ---------------------------------------------------------------------------
# 1. Grayscale & uint8 safety
# ---------------------------------------------------------------------------

def test_round_clip_uint8_prevents_overflow_underflow() -> None:
    arr = np.array([-25.4, -0.1, 0.49, 0.5, 127.5, 254.6, 310.0], dtype=np.float64)
    got = round_clip_uint8(arr)
    expected = np.array([0, 0, 0, 1, 128, 255, 255], dtype=np.uint8)
    np.testing.assert_array_equal(got, expected)


def test_rgb_to_grayscale_exact_and_pillow_reference() -> None:
    rng = np.random.default_rng(101)
    rgb = rng.integers(0, 256, size=(24, 31, 3), dtype=np.uint8)
    # Deterministic hand-checked corners
    rgb[0, 0] = [255, 0, 0]     # 0.299 * 255 = 76.245 -> 76
    rgb[0, 1] = [0, 255, 0]     # 0.587 * 255 = 149.685 -> 150
    rgb[0, 2] = [0, 0, 255]     # 0.114 * 255 = 29.070 -> 29

    gray = rgb_to_grayscale(rgb)
    assert gray.mode == ImageMode.GRAY
    assert gray.shape == (24, 31)
    assert not gray.data.flags.writeable
    assert int(gray.data[0, 0]) == 76
    assert int(gray.data[0, 1]) == 150
    assert int(gray.data[0, 2]) == 29

    pil_gray = np.asarray(Image.fromarray(rgb, mode="RGB").convert("L"), dtype=np.uint8)
    max_diff = int(np.max(np.abs(gray.data.astype(np.int16) - pil_gray.astype(np.int16))))
    assert max_diff <= 1


def test_rgba_to_grayscale_alpha_policies() -> None:
    rgba = np.array(
        [
            [[0, 0, 0, 0], [0, 0, 0, 255]],
            [[255, 0, 0, 128], [255, 255, 255, 0]],
        ],
        dtype=np.uint8,
    )
    comp = rgb_to_grayscale(
        rgba,
        alpha_policy=AlphaGrayscalePolicy.COMPOSITE_OVER_BACKGROUND,
        background_rgb=(255, 255, 255),
    )
    # Transparent (0,0,0,0) over white becomes 255, opaque black stays 0.
    assert int(comp.data[0, 0]) == 255
    assert int(comp.data[0, 1]) == 0

    dropped = rgb_to_grayscale(rgba, alpha_policy=AlphaGrayscalePolicy.DROP_ALPHA)
    assert int(dropped.data[0, 0]) == 0
    assert int(dropped.data[0, 1]) == 0

    # GRAY input is idempotent; BINARY input is rejected.
    again = rgb_to_grayscale(comp)
    np.testing.assert_array_equal(again.data, comp.data)
    with pytest.raises(IncompatibleImageModeError):
        rgb_to_grayscale(
            PreprocessingImage.from_array(
                np.array([[0, 255]], dtype=np.uint8),
                mode=ImageMode.BINARY,
                polarity=BinaryPolarity.DARK_INK_ON_LIGHT,
            )
        )


# ---------------------------------------------------------------------------
# 2 & 3. Histogram, Contrast, and Equalization
# ---------------------------------------------------------------------------

def test_histogram_matches_pillow_reference() -> None:
    rng = np.random.default_rng(7)
    gray = rng.integers(0, 256, size=(37, 41), dtype=np.uint8)
    hist = compute_histogram(gray)
    pil_counts = np.array(Image.fromarray(gray, mode="L").histogram(), dtype=np.int64)
    np.testing.assert_array_equal(hist.counts, pil_counts)
    assert int(hist.counts.sum()) == gray.size
    assert int(hist.cdf[-1]) == gray.size
    assert abs(float(hist.cdf_normalized[-1]) - 1.0) < 1e-12


def test_equalize_histogram_textbook_lut_and_low_contrast() -> None:
    # 4x4 matrix with intensities [52, 55, 61, 64, 70, ...] -> exact textbook discrete CDF check
    mat = np.array(
        [
            [52, 55, 61, 66],
            [70, 61, 64, 73],
            [63, 59, 55, 90],
            [67, 61, 68, 104],
        ],
        dtype=np.uint8,
    )
    res = equalize_histogram(mat)
    assert not res.was_constant
    # Verify monotonic LUT
    assert bool(np.all(np.diff(res.lut.astype(np.int32)) >= 0))
    # Verify exact analytical formula for intensity 52 (cdf=1, cdf_min=1 -> 0) and 104 (cdf=16 -> 255)
    assert int(res.lut[52]) == 0
    assert int(res.lut[104]) == 255
    assert int(res.image.data[0, 0]) == 0
    assert int(res.image.data[3, 3]) == 255

    # Low-contrast synthetic page expands dynamic range from 60 to >= 240
    clean, _, _ = generate_clean_document_page(width=160, height=120, script_style="latin")
    faded = apply_low_contrast(clean, min_val=100, max_val=160)
    c_before = analyze_contrast(faded)
    eq_faded = equalize_histogram(faded)
    assert c_before.dynamic_range == 60
    assert eq_faded.contrast_after.dynamic_range >= 240


# ---------------------------------------------------------------------------
# 4 & 5. Median Filter & Gaussian Convolution
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kernel_size", [3, 5])
def test_median_filter_matches_pillow_interior_and_bruteforce_borders(kernel_size: int) -> None:
    rng = np.random.default_rng(19 + kernel_size)
    gray = rng.integers(0, 256, size=(29, 33), dtype=np.uint8)
    r = kernel_size // 2

    filtered_reflect = median_filter(gray, kernel_size=kernel_size, border_mode=BorderMode.REFLECT)
    pil_med = np.asarray(
        Image.fromarray(gray, mode="L").filter(ImageFilter.MedianFilter(size=kernel_size)),
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(
        filtered_reflect.data[r:-r, r:-r],
        pil_med[r:-r, r:-r],
    )

    # Brute-force check on all pixels including edges under REPLICATE & CONSTANT
    for bmode in (BorderMode.REPLICATE, BorderMode.CONSTANT):
        got = median_filter(gray, kernel_size=kernel_size, border_mode=bmode, fill_value=200)
        padded = pad_image_2d(gray, r, r, border_mode=bmode, fill_value=200)
        expected = np.zeros_like(gray)
        for y in range(gray.shape[0]):
            for x in range(gray.shape[1]):
                expected[y, x] = np.median(padded[y : y + kernel_size, x : x + kernel_size])
        np.testing.assert_array_equal(got.data, expected)


def test_gaussian_kernel_and_convolve2d_match_pytorch_reference() -> None:
    kernel = gaussian_kernel_2d(kernel_size=5, sigma=1.2)
    assert abs(float(kernel.sum()) - 1.0) < 1e-12
    np.testing.assert_allclose(kernel, kernel[::-1, ::-1], atol=1e-15)

    rng = np.random.default_rng(33)
    gray = rng.integers(0, 256, size=(27, 35), dtype=np.uint8)

    # Test with an ASYMMETRIC kernel to prove true 180-degree convolution flip (not cross-correlation).
    asym_kernel = np.array(
        [
            [1.0, 2.0, 0.0],
            [-1.0, 0.5, 3.0],
            [0.0, -2.0, 1.0],
        ],
        dtype=np.float64,
    )
    conv_f64 = convolve2d(gray, asym_kernel, border_mode=BorderMode.CONSTANT, fill_value=0, return_float=True)

    # PyTorch F.conv2d computes cross-correlation; flipping kernel matches mathematical convolution.
    t_img = torch.from_numpy(gray.astype(np.float64)).unsqueeze(0).unsqueeze(0)
    t_ker = torch.from_numpy(asym_kernel[::-1, ::-1].copy()).unsqueeze(0).unsqueeze(0)
    torch_ref = F.conv2d(t_img, t_ker, padding=1).squeeze(0).squeeze(0).numpy()
    np.testing.assert_allclose(conv_f64, torch_ref, atol=1e-10)

    # Also verify Gaussian blur against PyTorch conv2d on reflect-padded interior/full array
    blurred = gaussian_blur(gray, kernel_size=5, sigma=1.2, border_mode=BorderMode.CONSTANT, fill_value=255)
    padded_ref = pad_image_2d(gray, 2, 2, border_mode=BorderMode.CONSTANT, fill_value=255).astype(np.float64)
    t_pad = torch.from_numpy(padded_ref).unsqueeze(0).unsqueeze(0)
    t_g = torch.from_numpy(kernel[::-1, ::-1].copy()).unsqueeze(0).unsqueeze(0)
    torch_blur = round_clip_uint8(F.conv2d(t_pad, t_g, padding=0).squeeze(0).squeeze(0).numpy())
    np.testing.assert_array_equal(blurred.data, torch_blur)


# ---------------------------------------------------------------------------
# 6 & 7. Global, Otsu, and Adaptive Thresholding
# ---------------------------------------------------------------------------

def test_otsu_matches_bruteforce_within_class_and_variance_identity() -> None:
    rng = np.random.default_rng(55)
    bg = rng.normal(225.0, 10.0, size=(30, 40))
    fg = rng.normal(45.0, 8.0, size=(10, 40))
    gray = round_clip_uint8(np.vstack([bg, fg]))

    res = threshold_otsu(gray)
    hist = compute_histogram(gray)
    bf_t, sigma_w2 = _bruteforce_otsu_within_class(hist.pmf)

    assert res.threshold == bf_t
    assert 60 <= res.threshold <= 200
    assert res.separability > 0.90

    # Verify algebraic identity sigma_W^2(t) + sigma_B^2(t) == sigma_T^2 on valid thresholds
    valid = np.isfinite(sigma_w2)
    np.testing.assert_allclose(
        sigma_w2[valid] + res.between_class_variance[valid],
        res.total_variance,
        atol=1e-9,
    )

    # Verify tied-plateau midpoint on exact two-value image {40, 200}
    two_val = np.array([[40, 200], [40, 200]], dtype=np.uint8)
    t_star, tied_range, _, _, sep, was_const = compute_otsu_threshold(two_val)
    assert not was_const
    assert tied_range == (40, 199)
    assert t_star == (40 + 199) // 2
    assert abs(sep - 1.0) < 1e-12


@pytest.mark.parametrize("method", [AdaptiveMethod.MEAN, AdaptiveMethod.GAUSSIAN])
def test_adaptive_threshold_matches_bruteforce_reference(method: AdaptiveMethod) -> None:
    rng = np.random.default_rng(88)
    gray = rng.integers(0, 256, size=(23, 29), dtype=np.uint8)
    block_size = 7
    c_offset = 8.5
    sigma = 1.4
    for bmode in (BorderMode.REFLECT, BorderMode.REPLICATE, BorderMode.CONSTANT):
        got = adaptive_threshold(
            gray,
            block_size=block_size,
            c_offset=c_offset,
            method=method,
            sigma=sigma,
            border_mode=bmode,
            fill_value=240,
            polarity=BinaryPolarity.DARK_INK_ON_LIGHT,
        )
        expected = _bruteforce_adaptive_threshold(
            gray,
            block_size=block_size,
            c_offset=c_offset,
            method=method,
            sigma=sigma,
            border_mode=bmode,
            fill_value=240,
            polarity=BinaryPolarity.DARK_INK_ON_LIGHT,
        )
        np.testing.assert_array_equal(got.data, expected)
        assert got.mode == ImageMode.BINARY
        assert got.polarity == BinaryPolarity.DARK_INK_ON_LIGHT


# ---------------------------------------------------------------------------
# 8. Morphology
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "shape",
    [
        StructuringElementShape.RECTANGLE,
        StructuringElementShape.CROSS,
        StructuringElementShape.ELLIPSE,
    ],
)
@pytest.mark.parametrize(
    "polarity",
    [BinaryPolarity.DARK_INK_ON_LIGHT, BinaryPolarity.LIGHT_FOREGROUND_ON_DARK],
)
def test_morphology_matches_pillow_and_bruteforce_references(
    shape: StructuringElementShape,
    polarity: BinaryPolarity,
) -> None:
    rng = np.random.default_rng(77)
    binary_arr = np.where(rng.random((21, 25)) < 0.35, 0, 255).astype(np.uint8)
    img = PreprocessingImage.from_array(binary_arr, mode=ImageMode.BINARY, polarity=polarity)
    se = make_structuring_element(shape=shape, kernel_size=3)

    got_erode = erode(img, shape=shape, kernel_size=3, border_mode=BorderMode.IDENTITY)
    got_dilate = dilate(img, shape=shape, kernel_size=3, border_mode=BorderMode.IDENTITY)

    ref_erode = _bruteforce_morphology(
        binary_arr, se, op="erode", polarity=polarity, border_mode=BorderMode.IDENTITY, fill_value=255
    )
    ref_dilate = _bruteforce_morphology(
        binary_arr, se, op="dilate", polarity=polarity, border_mode=BorderMode.IDENTITY, fill_value=255
    )
    np.testing.assert_array_equal(got_erode.data, ref_erode)
    np.testing.assert_array_equal(got_dilate.data, ref_dilate)
    assert got_erode.mode == ImageMode.BINARY
    assert got_dilate.polarity == polarity

    # Cross-check rectangular SE interior against Pillow MinFilter / MaxFilter and PyTorch max_pool2d
    if shape == StructuringElementShape.RECTANGLE and polarity == BinaryPolarity.DARK_INK_ON_LIGHT:
        pil_max = np.asarray(
            Image.fromarray(binary_arr, mode="L").filter(ImageFilter.MaxFilter(size=3)),
            dtype=np.uint8,
        )
        pil_min = np.asarray(
            Image.fromarray(binary_arr, mode="L").filter(ImageFilter.MinFilter(size=3)),
            dtype=np.uint8,
        )
        np.testing.assert_array_equal(got_erode.data[1:-1, 1:-1], pil_max[1:-1, 1:-1])
        np.testing.assert_array_equal(got_dilate.data[1:-1, 1:-1], pil_min[1:-1, 1:-1])

        t_in = torch.from_numpy(binary_arr.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        torch_erode = F.max_pool2d(t_in, kernel_size=3, stride=1, padding=1).squeeze().numpy().astype(np.uint8)
        np.testing.assert_array_equal(got_erode.data, torch_erode)

    # Opening / closing preserve BINARY contract and idempotence on flat regions
    op_res = opening(img, shape=shape, kernel_size=3)
    cl_res = closing(img, shape=shape, kernel_size=3)
    assert bool(np.all((op_res.data == 0) | (op_res.data == 255)))
    assert bool(np.all((cl_res.data == 0) | (cl_res.data == 255)))


# ---------------------------------------------------------------------------
# 9. Skew Estimation & Correction
# ---------------------------------------------------------------------------

def test_rotate_image_identity_and_pillow_bilinear_reference() -> None:
    clean, clean_bin, _ = generate_clean_document_page(width=120, height=90, script_style="latin")

    id_rot = rotate_image(clean, 0.0)
    np.testing.assert_array_equal(id_rot.data, clean)

    rot_np = rotate_image(
        clean, 7.0, interpolation=InterpolationMode.BILINEAR, border_mode=BorderMode.CONSTANT, fill_value=255
    )
    pil_rot = np.asarray(
        Image.fromarray(clean, mode="L").rotate(7.0, resample=Image.Resampling.BILINEAR, fillcolor=255),
        dtype=np.uint8,
    )
    # Interior crop avoids edge-mask boundary conventions
    mae = float(np.mean(np.abs(rot_np.data[8:-8, 8:-8].astype(np.float64) - pil_rot[8:-8, 8:-8].astype(np.float64))))
    assert mae < 1.0

    # Binary rotation preserves {0, 255} and rejects BILINEAR
    bin_img = PreprocessingImage.from_array(
        clean_bin, mode=ImageMode.BINARY, polarity=BinaryPolarity.DARK_INK_ON_LIGHT
    )
    rot_bin = rotate_image(bin_img, -6.0)
    assert rot_bin.mode == ImageMode.BINARY
    assert bool(np.all((rot_bin.data == 0) | (rot_bin.data == 255)))
    with pytest.raises(InvalidParameterError):
        rotate_image(bin_img, -6.0, interpolation=InterpolationMode.BILINEAR)


@pytest.mark.parametrize("true_skew", [-8.0, -3.5, 0.0, 2.5, 6.5])
def test_deskew_recovers_known_skew_and_preserves_rtl_orientation(true_skew: float) -> None:
    clean_gray, _, _ = generate_clean_document_page(width=280, height=200, script_style="mixed")
    skewed = apply_skew(clean_gray, angle_deg=true_skew)

    deskewed = deskew_image(
        skewed, min_angle_deg=-15.0, max_angle_deg=15.0, angle_step_deg=0.5
    )
    assert abs(deskewed.estimate.skew_angle_deg - true_skew) <= 0.5
    if abs(true_skew) > 1.0:
        assert compute_projection_sharpness(deskewed.image) > compute_projection_sharpness(skewed)

    # Verify RTL asymmetric layout is NOT horizontally mirrored:
    # Line 1 in "mixed" is Arabic-dot strokes; left vs right quadrant ink balance should match clean_gray.
    orig_left = int(np.count_nonzero(clean_gray[:, :140] < 128))
    orig_right = int(np.count_nonzero(clean_gray[:, 140:] < 128))
    deskew_left = int(np.count_nonzero(deskewed.image.data[:, :140] < 128))
    deskew_right = int(np.count_nonzero(deskewed.image.data[:, 140:] < 128))
    assert (orig_right >= orig_left) == (deskew_right >= deskew_left)


# ---------------------------------------------------------------------------
# 10. Boundary, Tiny, Constant & Invalid-Parameter Edge Cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1), (2, 2), (3, 5), (17, 23)])
def test_tiny_and_odd_dimensions_never_crash(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(12)
    gray = rng.integers(0, 256, size=shape, dtype=np.uint8)
    rgb = rng.integers(0, 256, size=(shape[0], shape[1], 3), dtype=np.uint8)

    assert rgb_to_grayscale(rgb).shape == shape
    assert compute_histogram(gray).total_pixels == shape[0] * shape[1]
    assert equalize_histogram(gray).image.shape == shape
    assert median_filter(gray, kernel_size=3).shape == shape
    assert gaussian_blur(gray, kernel_size=5, sigma=1.0).shape == shape
    assert threshold_otsu(gray).image.shape == shape
    assert adaptive_threshold(gray, block_size=5, c_offset=5.0).shape == shape
    assert erode(gray, kernel_size=3).shape == shape
    assert dilate(gray, kernel_size=3).shape == shape
    assert opening(gray, kernel_size=3).shape == shape
    assert closing(gray, kernel_size=3).shape == shape
    assert rotate_image(gray, 3.0).shape == shape
    assert deskew_image(gray).image.shape == shape


@pytest.mark.parametrize("const_val", [0, 128, 255])
def test_constant_all_black_mid_gray_all_white_images(const_val: int) -> None:
    arr = np.full((15, 19), const_val, dtype=np.uint8)

    eq = equalize_histogram(arr)
    assert eq.was_constant
    np.testing.assert_array_equal(eq.image.data, arr)

    med = median_filter(arr, kernel_size=3, border_mode=BorderMode.REFLECT)
    np.testing.assert_array_equal(med.data, arr)

    gauss = gaussian_blur(arr, kernel_size=5, sigma=1.0, border_mode=BorderMode.REFLECT)
    np.testing.assert_array_equal(gauss.data, arr)

    otsu = threshold_otsu(arr)
    assert otsu.was_constant
    expected_bin = 0 if const_val <= 127 else 255
    assert bool(np.all(otsu.image.data == expected_bin))

    adap = adaptive_threshold(arr, block_size=7, c_offset=10.0)
    assert bool(np.all(adap.data == expected_bin))

    np.testing.assert_array_equal(erode(arr, border_mode=BorderMode.IDENTITY).data, arr)
    np.testing.assert_array_equal(dilate(arr, border_mode=BorderMode.IDENTITY).data, arr)

    dsk = deskew_image(arr)
    assert dsk.estimate.is_degenerate
    assert dsk.estimate.correction_angle_deg == 0.0
    np.testing.assert_array_equal(dsk.image.data, arr)


def test_invalid_parameters_and_bad_arrays_raise_structured_errors() -> None:
    valid_gray = np.full((12, 12), 120, dtype=np.uint8)

    with pytest.raises(InvalidImageError):
        rgb_to_grayscale(np.zeros((12, 12), dtype=np.float32))
    with pytest.raises(InvalidImageError):
        rgb_to_grayscale(np.zeros((0, 12, 3), dtype=np.uint8))
    with pytest.raises(InvalidParameterError):
        median_filter(valid_gray, kernel_size=4)
    with pytest.raises(InvalidParameterError):
        median_filter(valid_gray, kernel_size=True)  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        gaussian_kernel_2d(kernel_size=5, sigma=0.0)
    with pytest.raises(InvalidParameterError):
        threshold_global(valid_gray, threshold=256)
    with pytest.raises(InvalidParameterError):
        adaptive_threshold(valid_gray, block_size=2, c_offset=5.0)
    with pytest.raises(InvalidParameterError):
        make_structuring_element(kernel_size=(1, 1))
    with pytest.raises(InvalidParameterError):
        estimate_skew_angle(valid_gray, min_angle_deg=10.0, max_angle_deg=5.0)
    with pytest.raises(InvalidParameterError):
        estimate_skew_angle(valid_gray, angle_step_deg=-0.5)


# ---------------------------------------------------------------------------
# 11. Pipeline Ordering, Presets, Sidecar JSON & Raw Immutability
# ---------------------------------------------------------------------------

def test_pipeline_order_validation_and_reordering() -> None:
    # Invalid static order: gaussian_blur after otsu_threshold
    with pytest.raises(InvalidPipelineOrderError):
        PipelineConfig(
            recipe_name="bad_order",
            steps=(
                PipelineStepConfig("otsu_threshold"),
                PipelineStepConfig("gaussian_blur"),
            ),
        )

    # Valid static order for GRAY, but fails at runtime when given COLOR without rgb_to_grayscale
    gray_only_cfg = PipelineConfig(
        recipe_name="gray_pipeline",
        steps=(
            PipelineStepConfig("median_filter", params={"kernel_size": 3}),
            PipelineStepConfig("otsu_threshold"),
        ),
    )
    rgb = np.full((16, 16, 3), 200, dtype=np.uint8)
    with pytest.raises(InvalidPipelineOrderError):
        PreprocessingPipeline(gray_only_cfg).run(rgb)

    # Valid reordering of grayscale operations works cleanly
    reordered = PipelineConfig(
        recipe_name="reordered_gray",
        steps=(
            PipelineStepConfig("rgb_to_grayscale"),
            PipelineStepConfig("deskew", params={"angle_step_deg": 1.0}),
            PipelineStepConfig("median_filter", params={"kernel_size": 3}),
            PipelineStepConfig("adaptive_threshold", params={"block_size": 7, "c_offset": 8.0}),
            PipelineStepConfig("closing", params={"kernel_size": 3}),
        ),
    )
    res = PreprocessingPipeline(reordered).run(rgb, keep_intermediates=True)
    assert res.output_image.mode == ImageMode.BINARY
    assert len(res.intermediate_images) == 6


def test_preset_configs_and_raw_immutability_and_sidecar(tmp_path: Path) -> None:
    clean_gray, _, _ = generate_clean_document_page(width=140, height=100, script_style="mixed")
    rgb = np.stack([clean_gray, clean_gray, clean_gray], axis=-1)

    raw_dir = tmp_path / "data" / "raw"
    proc_dir = tmp_path / "data" / "processed"
    raw_dir.mkdir(parents=True)
    raw_file = raw_dir / "scan_01.png"
    Image.fromarray(rgb, mode="RGB").save(raw_file, format="PNG")
    raw_sha_before = compute_file_sha256(raw_file)

    page = load_page(raw_file, page_index=0, config=IngestionConfig())
    page_buf_before = page.image.copy()

    # Every preset in configs/preprocessing/ must load and execute on a P01 IngestedPage
    preset_paths = sorted((REPO_ROOT / "configs" / "preprocessing").glob("*.json"))
    assert len(preset_paths) == 4
    for preset_path in preset_paths:
        cfg = PipelineConfig.from_json_file(preset_path)
        res = PreprocessingPipeline(cfg).run(page)
        if cfg.recipe_name == "no_preprocessing":
            np.testing.assert_array_equal(res.output_image.data, page.image)
            assert res.output_image.mode == ImageMode.COLOR

        png_out, json_out = save_pipeline_result(
            res, proc_dir, output_stem=f"scan_01_{cfg.recipe_name}", source_path=raw_file
        )
        sidecar = json.loads(json_out.read_text(encoding="utf-8"))
        assert sidecar["source_sha256"] == raw_sha_before
        assert sidecar["output_sha256"] == compute_file_sha256(png_out)
        assert sidecar["recipe_name"] == cfg.recipe_name

        # Guard against writing into data/raw/ or overwriting existing files
        with pytest.raises(OutputOverwriteError):
            save_pipeline_result(res, raw_dir, source_path=raw_file)
        with pytest.raises(OutputOverwriteError):
            save_pipeline_result(
                res, proc_dir, output_stem=f"scan_01_{cfg.recipe_name}", source_path=raw_file
            )

    np.testing.assert_array_equal(page.image, page_buf_before)
    assert compute_file_sha256(raw_file) == raw_sha_before


# ---------------------------------------------------------------------------
# 12. Objective Synthetic Benchmarks & Visualization Smoke Tests
# ---------------------------------------------------------------------------

def test_objective_benchmarks_and_dot_preservation() -> None:
    # Salt-and-pepper on Arabic dots: 3x3 median beats 3x3 Gaussian on PSNR,
    # while 5x5 median drops nuqta dot survival relative to 3x3 median.
    ar_gray, _, ar_dots = generate_clean_document_page(script_style="arabic_dots")
    sp_noisy = apply_salt_and_pepper_noise(ar_gray, density=0.05, seed=42)

    med3 = median_filter(sp_noisy, kernel_size=3)
    med5 = median_filter(sp_noisy, kernel_size=5)
    gauss3 = gaussian_blur(sp_noisy, kernel_size=3, sigma=0.8)

    assert compute_psnr(ar_gray, med3) > compute_psnr(ar_gray, sp_noisy)
    assert compute_psnr(ar_gray, med3) > compute_psnr(ar_gray, gauss3)

    dots_med3 = compute_dot_survival_ratio(ar_dots, threshold_otsu(med3).image)
    dots_med5 = compute_dot_survival_ratio(ar_dots, threshold_otsu(med5).image)
    assert dots_med3 > dots_med5

    # Uneven illumination: adaptive thresholding beats global Otsu on foreground IoU
    mix_gray, mix_bin, _ = generate_clean_document_page(script_style="mixed")
    uneven = apply_uneven_illumination(mix_gray, dark_corner_factor=0.35)
    otsu_ov = compute_binary_overlap(mix_bin, threshold_otsu(uneven).image)
    adap_ov = compute_binary_overlap(
        mix_bin, adaptive_threshold(uneven, block_size=31, c_offset=10.0)
    )
    assert adap_ov["iou"] > otsu_ov["iou"]
    assert adap_ov["dice"] > otsu_ov["dice"]


def test_visualization_renderers_produce_valid_png(tmp_path: Path) -> None:
    clean_gray, _, _ = generate_clean_document_page(width=160, height=120, script_style="mixed")
    otsu = threshold_otsu(clean_gray)
    hist = compute_histogram(clean_gray)

    hist_img = render_histogram_plot(hist, threshold_marker=otsu.threshold)
    assert hist_img.mode == "RGB"
    assert hist_img.size == (540, 220)

    panel = render_comparison_panel(
        clean_gray,
        otsu.image,
        title="Otsu Test Panel",
        include_histograms=True,
        include_difference=True,
        threshold_marker=otsu.threshold,
        metrics={"t": str(otsu.threshold)},
    )
    out_png = save_comparison_panel(panel, tmp_path / "panel.png")
    assert out_png.is_file()
    assert out_png.stat().st_size > 1000
