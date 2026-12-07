"""Deterministic seeded synthetic document generator for Phase P02 testing and benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from src.image_processing.deskew import rotate_image
from src.image_processing.models import (
    BinaryPolarity,
    BorderMode,
    ImageMode,
    InterpolationMode,
    PreprocessingImage,
    round_clip_uint8,
)


@dataclass(frozen=True)
class SyntheticDocumentFixture:
    """Bundled synthetic document page with ground truth masks and degradation metadata."""

    name: str
    clean_gray: np.ndarray
    clean_binary_ink: np.ndarray
    degraded_image: PreprocessingImage
    dot_mask: np.ndarray
    ground_truth_params: dict[str, Any]


def _draw_rect(canvas: np.ndarray, y0: int, x0: int, y1: int, x1: int, value: int) -> None:
    h, w = canvas.shape
    ys0 = max(0, y0)
    xs0 = max(0, x0)
    ys1 = min(h, y1)
    xs1 = min(w, x1)
    if ys0 < ys1 and xs0 < xs1:
        canvas[ys0:ys1, xs0:xs1] = value


def _draw_latin_glyph(canvas: np.ndarray, top: int, left: int, kind: int, ink: int) -> int:
    """Draw deterministic crisp synthetic Latin-like glyph strokes; returns advance width."""
    k = kind % 5
    if k == 0:  # 'H'-like block
        _draw_rect(canvas, top, left, top + 16, left + 2, ink)
        _draw_rect(canvas, top, left + 8, top + 16, left + 10, ink)
        _draw_rect(canvas, top + 7, left, top + 9, left + 10, ink)
        return 13
    if k == 1:  # 'E'-like block
        _draw_rect(canvas, top, left, top + 16, left + 2, ink)
        _draw_rect(canvas, top, left, top + 2, left + 9, ink)
        _draw_rect(canvas, top + 7, left, top + 9, left + 8, ink)
        _draw_rect(canvas, top + 14, left, top + 16, left + 9, ink)
        return 12
    if k == 2:  # 'O'-like loop
        _draw_rect(canvas, top + 2, left, top + 16, left + 2, ink)
        _draw_rect(canvas, top + 2, left + 8, top + 16, left + 10, ink)
        _draw_rect(canvas, top + 2, left, top + 4, left + 10, ink)
        _draw_rect(canvas, top + 14, left, top + 16, left + 10, ink)
        return 13
    if k == 3:  # 'T'-like stem
        _draw_rect(canvas, top, left, top + 2, left + 10, ink)
        _draw_rect(canvas, top, left + 4, top + 16, left + 6, ink)
        return 13
    # 'L'-like marker (asymmetric)
    _draw_rect(canvas, top, left, top + 16, left + 2, ink)
    _draw_rect(canvas, top + 14, left, top + 16, left + 9, ink)
    return 12


def _draw_arabic_word_with_dots(
    canvas: np.ndarray,
    dot_mask: np.ndarray,
    baseline_y: int,
    right_x: int,
    kind: int,
    ink: int,
    next_dot_id: int,
) -> tuple[int, int]:
    """Draw a deterministic connected RTL Arabic/Ottoman-like stroke cluster and nuqta dots."""
    k = kind % 4
    dot_id = next_dot_id
    word_w = 24
    left_x = right_x - word_w

    # Connected horizontal baseline kashida/stem
    _draw_rect(canvas, baseline_y, left_x, baseline_y + 2, right_x, ink)

    if k == 0:
        # Tall right alif + two teeth + 2x2 dot below and 2x2 dot above
        _draw_rect(canvas, baseline_y - 12, right_x - 3, baseline_y + 2, right_x - 1, ink)
        _draw_rect(canvas, baseline_y - 5, right_x - 11, baseline_y + 2, right_x - 9, ink)
        _draw_rect(canvas, baseline_y - 6, left_x + 2, baseline_y + 2, left_x + 4, ink)
        # 2x2 nuqta below
        _draw_rect(canvas, baseline_y + 6, right_x - 11, baseline_y + 8, right_x - 9, ink)
        _draw_rect(dot_mask, baseline_y + 6, right_x - 11, baseline_y + 8, right_x - 9, dot_id)
        dot_id += 1
        # 3x3 nuqta above
        _draw_rect(canvas, baseline_y - 11, left_x + 2, baseline_y - 8, left_x + 5, ink)
        _draw_rect(dot_mask, baseline_y - 11, left_x + 2, baseline_y - 8, left_x + 5, dot_id)
        dot_id += 1
    elif k == 1:
        # Three teeth + double 2x2 dots above + short fatha-like diacritic
        for offset in (3, 10, 17):
            _draw_rect(canvas, baseline_y - 5, right_x - offset - 2, baseline_y + 2, right_x - offset, ink)
        _draw_rect(canvas, baseline_y - 10, right_x - 9, baseline_y - 8, right_x - 7, ink)
        _draw_rect(dot_mask, baseline_y - 10, right_x - 9, baseline_y - 8, right_x - 7, dot_id)
        dot_id += 1
        _draw_rect(canvas, baseline_y - 10, right_x - 14, baseline_y - 8, right_x - 12, ink)
        _draw_rect(dot_mask, baseline_y - 10, right_x - 14, baseline_y - 8, right_x - 12, dot_id)
        dot_id += 1
        # Small 4x2 diacritic above
        _draw_rect(canvas, baseline_y - 13, left_x + 2, baseline_y - 11, left_x + 6, ink)
        _draw_rect(dot_mask, baseline_y - 13, left_x + 2, baseline_y - 11, left_x + 6, dot_id)
        dot_id += 1
    elif k == 2:
        # Descender tail + loop + single 2x2 dot below
        _draw_rect(canvas, baseline_y - 6, right_x - 5, baseline_y + 2, right_x - 3, ink)
        _draw_rect(canvas, baseline_y, left_x, baseline_y + 7, left_x + 2, ink)
        _draw_rect(canvas, baseline_y + 5, left_x, baseline_y + 7, left_x + 8, ink)
        _draw_rect(canvas, baseline_y + 6, right_x - 14, baseline_y + 8, right_x - 12, ink)
        _draw_rect(dot_mask, baseline_y + 6, right_x - 14, baseline_y + 8, right_x - 12, dot_id)
        dot_id += 1
    else:
        # Tall medial lam + final hook + 3x2 dot above
        _draw_rect(canvas, baseline_y - 12, right_x - 12, baseline_y + 2, right_x - 10, ink)
        _draw_rect(canvas, baseline_y - 4, left_x, baseline_y + 2, left_x + 2, ink)
        _draw_rect(canvas, baseline_y - 10, right_x - 6, baseline_y - 8, right_x - 3, ink)
        _draw_rect(dot_mask, baseline_y - 10, right_x - 6, baseline_y - 8, right_x - 3, dot_id)
        dot_id += 1

    return left_x - 8, dot_id


def generate_clean_document_page(
    width: int = 320,
    height: int = 220,
    *,
    script_style: Literal["latin", "arabic_dots", "mixed"] = "mixed",
    paper_intensity: int = 248,
    ink_intensity: int = 18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a deterministic clean page returning ``(clean_gray, clean_binary_ink, dot_mask)``.

    ``dot_mask`` contains integer region IDs ``1..K`` for isolated ``2x2``/``3x3``
    *nuqta* dots and tiny *harakat* diacritics (and ``0`` elsewhere) so experiments
    can measure dot preservation quantitatively.
    """
    clean_gray = np.full((height, width), paper_intensity, dtype=np.uint8)
    clean_binary = np.full((height, width), 255, dtype=np.uint8)
    dot_mask = np.zeros((height, width), dtype=np.int32)

    margin_x = 24
    line_tops = [30, 74, 118, 162]
    next_dot_id = 1

    for line_idx, top in enumerate(line_tops):
        if top + 24 >= height:
            break
        use_arabic = (
            script_style == "arabic_dots"
            or (script_style == "mixed" and line_idx % 2 == 1)
        )
        if not use_arabic:
            x = margin_x
            glyph_idx = line_idx * 3
            while x + 16 < width - margin_x:
                adv = _draw_latin_glyph(clean_gray, top, x, glyph_idx, ink_intensity)
                _draw_latin_glyph(clean_binary, top, x, glyph_idx, 0)
                x += adv + (5 if glyph_idx % 4 == 3 else 1)
                glyph_idx += 1
        else:
            baseline_y = top + 12
            rx = width - margin_x
            word_idx = line_idx * 2
            temp_dot_mask = np.zeros_like(dot_mask)
            while rx - 30 >= margin_x:
                next_rx, next_dot_id = _draw_arabic_word_with_dots(
                    clean_gray,
                    dot_mask,
                    baseline_y,
                    rx,
                    word_idx,
                    ink_intensity,
                    next_dot_id,
                )
                _draw_arabic_word_with_dots(
                    clean_binary,
                    temp_dot_mask,
                    baseline_y,
                    rx,
                    word_idx,
                    0,
                    1,
                )
                rx = next_rx
                word_idx += 1

    return clean_gray, clean_binary, dot_mask


def apply_low_contrast(
    gray: np.ndarray, *, min_val: int = 105, max_val: int = 165
) -> np.ndarray:
    """Linearly compress intensities of ``gray`` into ``[min_val, max_val]``."""
    arr = gray.astype(np.float64)
    g_min = float(arr.min())
    g_max = float(arr.max())
    if g_max <= g_min:
        return np.full_like(gray, (min_val + max_val) // 2)
    norm = (arr - g_min) / (g_max - g_min)
    compressed = float(min_val) + norm * float(max_val - min_val)
    return round_clip_uint8(compressed)


def apply_salt_and_pepper_noise(
    gray: np.ndarray, *, density: float = 0.04, seed: int = 42
) -> np.ndarray:
    """Corrupt a fraction ``density`` of pixels with extreme 0 (pepper) and 255 (salt) noise."""
    rng = np.random.default_rng(seed)
    out = gray.copy()
    mask = rng.random(gray.shape)
    out[mask < (density * 0.5)] = 0
    out[(mask >= (density * 0.5)) & (mask < density)] = 255
    return out


def apply_gaussian_noise(
    gray: np.ndarray, *, sigma: float = 18.0, seed: int = 42
) -> np.ndarray:
    """Add zero-mean Gaussian sensor noise and clip/round safely back to ``uint8``."""
    rng = np.random.default_rng(seed)
    noisy = gray.astype(np.float64) + rng.normal(0.0, sigma, size=gray.shape)
    return round_clip_uint8(noisy)


def apply_uneven_illumination(
    gray: np.ndarray, *, dark_corner_factor: float = 0.35
) -> np.ndarray:
    """Multiply by a smooth 2D illumination gradient simulating book-spine shadow."""
    h, w = gray.shape
    yy = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float64)[None, :]
    illum = dark_corner_factor + (1.0 - dark_corner_factor) * (0.65 * xx + 0.35 * yy)
    return round_clip_uint8(gray.astype(np.float64) * illum)


def apply_broken_strokes_and_specks(
    binary_dark_ink: np.ndarray, *, seed: int = 42
) -> np.ndarray:
    """Inject 1-pixel vertical hairline stroke breaks and isolated 1-pixel ink specks."""
    rng = np.random.default_rng(seed)
    out = binary_dark_ink.copy()
    # Hairline 1-pixel horizontal cuts through ink every 23 columns in alternating rows.
    out[:, ::23] = 255
    # Isolated 1-pixel ink specks on paper background.
    speck_mask = (out == 255) & (rng.random(out.shape) < 0.004)
    out[speck_mask] = 0
    return out


def apply_skew(gray: np.ndarray, *, angle_deg: float = 5.5) -> np.ndarray:
    """Rotate a synthetic grayscale page by ``angle_deg`` CCW with white paper fill."""
    rotated = rotate_image(
        gray,
        angle_deg,
        interpolation=InterpolationMode.BILINEAR,
        border_mode=BorderMode.CONSTANT,
        fill_value=255,
    )
    return rotated.data.copy()


def build_synthetic_benchmark_suite(seed: int = 42) -> list[SyntheticDocumentFixture]:
    """Build the full deterministic synthetic benchmark suite for Phase P02."""
    fixtures: list[SyntheticDocumentFixture] = []

    # 1. RGB rubrication -> grayscale luminance
    latin_gray, latin_bin, latin_dots = generate_clean_document_page(script_style="latin")
    rgb_page = np.stack([latin_gray, latin_gray, latin_gray], axis=-1)
    # Colorize line 0 as red rubrication ink (185, 35, 30) where ink exists
    line0_ink = latin_bin[:55, :] == 0
    rgb_page[:55, :][line0_ink] = np.array([185, 35, 30], dtype=np.uint8)
    fixtures.append(
        SyntheticDocumentFixture(
            name="rgb_rubrication_to_gray",
            clean_gray=latin_gray,
            clean_binary_ink=latin_bin,
            degraded_image=PreprocessingImage.from_array(rgb_page, mode=ImageMode.COLOR),
            dot_mask=latin_dots,
            ground_truth_params={"script_style": "latin", "rubrication_rgb": [185, 35, 30]},
        )
    )

    # 2. Low-contrast faded scan
    faded = apply_low_contrast(latin_gray, min_val=105, max_val=165)
    fixtures.append(
        SyntheticDocumentFixture(
            name="low_contrast_faded",
            clean_gray=latin_gray,
            clean_binary_ink=latin_bin,
            degraded_image=PreprocessingImage.from_array(faded, mode=ImageMode.GRAY),
            dot_mask=latin_dots,
            ground_truth_params={"min_val": 105, "max_val": 165},
        )
    )

    # 3. Salt-and-pepper noise on Arabic/Ottoman dot page
    ar_gray, ar_bin, ar_dots = generate_clean_document_page(script_style="arabic_dots")
    sp_noisy = apply_salt_and_pepper_noise(ar_gray, density=0.04, seed=seed)
    fixtures.append(
        SyntheticDocumentFixture(
            name="salt_and_pepper_arabic_dots",
            clean_gray=ar_gray,
            clean_binary_ink=ar_bin,
            degraded_image=PreprocessingImage.from_array(sp_noisy, mode=ImageMode.GRAY),
            dot_mask=ar_dots,
            ground_truth_params={"noise_type": "salt_and_pepper", "density": 0.04, "seed": seed},
        )
    )

    # 4. Gaussian grain on mixed page
    mix_gray, mix_bin, mix_dots = generate_clean_document_page(script_style="mixed")
    gauss_noisy = apply_gaussian_noise(mix_gray, sigma=18.0, seed=seed + 1)
    fixtures.append(
        SyntheticDocumentFixture(
            name="gaussian_grain",
            clean_gray=mix_gray,
            clean_binary_ink=mix_bin,
            degraded_image=PreprocessingImage.from_array(gauss_noisy, mode=ImageMode.GRAY),
            dot_mask=mix_dots,
            ground_truth_params={"noise_type": "gaussian", "sigma": 18.0, "seed": seed + 1},
        )
    )

    # 5. Uneven illumination (book-spine shadow)
    uneven = apply_uneven_illumination(mix_gray, dark_corner_factor=0.35)
    fixtures.append(
        SyntheticDocumentFixture(
            name="uneven_illumination",
            clean_gray=mix_gray,
            clean_binary_ink=mix_bin,
            degraded_image=PreprocessingImage.from_array(uneven, mode=ImageMode.GRAY),
            dot_mask=mix_dots,
            ground_truth_params={"dark_corner_factor": 0.35},
        )
    )

    # 6. Broken binary strokes + isolated specks
    broken_bin = apply_broken_strokes_and_specks(latin_bin, seed=seed + 2)
    fixtures.append(
        SyntheticDocumentFixture(
            name="broken_strokes_and_specks",
            clean_gray=latin_gray,
            clean_binary_ink=latin_bin,
            degraded_image=PreprocessingImage.from_array(
                broken_bin,
                mode=ImageMode.BINARY,
                polarity=BinaryPolarity.DARK_INK_ON_LIGHT,
            ),
            dot_mask=latin_dots,
            ground_truth_params={"hairline_break_step": 23, "speck_prob": 0.004},
        )
    )

    # 7. Skewed multi-line page (+5.5 deg)
    skewed = apply_skew(mix_gray, angle_deg=5.5)
    fixtures.append(
        SyntheticDocumentFixture(
            name="skewed_page_pos_5_5",
            clean_gray=mix_gray,
            clean_binary_ink=mix_bin,
            degraded_image=PreprocessingImage.from_array(skewed, mode=ImageMode.GRAY),
            dot_mask=mix_dots,
            ground_truth_params={"true_skew_deg": 5.5, "expected_correction_deg": -5.5},
        )
    )

    return fixtures
