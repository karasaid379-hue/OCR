"""Separate training-time augmentation layer with strict test-set and RTL-flip safeguards."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.datasets.exceptions import AugmentationPolicyError
from src.image_processing.deskew import rotate_image
from src.image_processing.filters import gaussian_blur
from src.image_processing.models import (
    BorderMode,
    ImageMode,
    InterpolationMode,
    PreprocessingImage,
    round_clip_uint8,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUGMENTATION_DIR = _REPO_ROOT / "configs" / "augmentation"
_FORBIDDEN_SPLITS = frozenset({"val", "validation", "test", "held_out"})


@dataclass(frozen=True)
class AugmentationConfig:
    """Validated training-only augmentation policy loaded from ``configs/augmentation/``."""

    policy_id: str
    allowed_splits: tuple[str, ...]
    allow_horizontal_flip: bool
    allow_vertical_flip: bool
    fill_value: int
    small_rotation: dict[str, Any]
    contrast_brightness: dict[str, Any]
    mild_gaussian_blur: dict[str, Any]
    scan_noise: dict[str, Any]
    subtle_perspective: dict[str, Any]
    slant_shear: dict[str, Any] = field(default_factory=lambda: {"enabled": False})
    stroke_width: dict[str, Any] = field(default_factory=lambda: {"enabled": False})
    small_elastic: dict[str, Any] = field(default_factory=lambda: {"enabled": False})
    crop_margin_jitter: dict[str, Any] = field(default_factory=lambda: {"enabled": False})
    dpi_resample: dict[str, Any] = field(default_factory=lambda: {"enabled": False})
    polarity_invert: dict[str, Any] = field(default_factory=lambda: {"enabled": False})

    def __post_init__(self) -> None:
        if self.allow_horizontal_flip:
            raise AugmentationPolicyError(
                "allow_horizontal_flip=True is strictly forbidden: horizontal flipping mirrors "
                "Arabic/Ottoman letters and reverses text reading order, corrupting labels."
            )
        if self.allow_vertical_flip:
            raise AugmentationPolicyError(
                "allow_vertical_flip=True is strictly forbidden: vertical flipping corrupts character labels."
            )
        lower_splits = {s.strip().lower() for s in self.allowed_splits}
        if not lower_splits or lower_splits & _FORBIDDEN_SPLITS or lower_splits != {"train"}:
            raise AugmentationPolicyError(
                f"Augmentation allowed_splits must be ['train'] only; got {list(self.allowed_splits)}."
            )
        if isinstance(self.fill_value, bool) or not isinstance(self.fill_value, int) or not (0 <= self.fill_value <= 255):
            raise AugmentationPolicyError(f"fill_value must be an int in [0, 255]; got {self.fill_value!r}.")

    @classmethod
    def from_json_file(cls, path: str | Path) -> AugmentationConfig:
        """Load and validate an ``AugmentationConfig`` JSON file."""
        resolved = Path(path)
        if not resolved.exists():
            raise AugmentationPolicyError(f"Augmentation config file not found: '{resolved}'.")
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        if payload.get("schema_version") != "p04_augmentation_policy_v1":
            raise AugmentationPolicyError(
                f"Expected schema_version='p04_augmentation_policy_v1'; got {payload.get('schema_version')!r}."
            )
        return cls(
            policy_id=str(payload["policy_id"]),
            allowed_splits=tuple(str(s) for s in payload["allowed_splits"]),
            allow_horizontal_flip=bool(payload["allow_horizontal_flip"]),
            allow_vertical_flip=bool(payload["allow_vertical_flip"]),
            fill_value=int(payload["fill_value"]),
            small_rotation=dict(payload["small_rotation"]),
            contrast_brightness=dict(payload["contrast_brightness"]),
            mild_gaussian_blur=dict(payload["mild_gaussian_blur"]),
            scan_noise=dict(payload["scan_noise"]),
            subtle_perspective=dict(payload["subtle_perspective"]),
            slant_shear=dict(payload.get("slant_shear", {"enabled": False})),
            stroke_width=dict(payload.get("stroke_width", {"enabled": False})),
            small_elastic=dict(payload.get("small_elastic", {"enabled": False})),
            crop_margin_jitter=dict(payload.get("crop_margin_jitter", {"enabled": False})),
            dpi_resample=dict(payload.get("dpi_resample", {"enabled": False})),
            polarity_invert=dict(payload.get("polarity_invert", {"enabled": False})),
        )


@dataclass(frozen=True)
class AugmentationResult:
    """Augmented training line image and exact transform audit record."""

    image: np.ndarray
    profile_id: str
    split_name: str
    applied_transforms: tuple[dict[str, Any], ...]


def _validate_line_uint8_array(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise AugmentationPolicyError(f"image must be a numpy.ndarray; got {type(image).__name__}.")
    if image.dtype != np.uint8:
        raise AugmentationPolicyError(f"image dtype must be uint8; got {image.dtype}.")
    if image.ndim not in (2, 3) or image.shape[0] < 4 or image.shape[1] < 4:
        raise AugmentationPolicyError(f"Invalid line image shape: {image.shape}.")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise AugmentationPolicyError(f"Expected 3 or 4 color channels; got {image.shape[2]}.")
    return image


def apply_small_rotation(
    image: np.ndarray,
    angle_deg: float,
    *,
    fill_value: int = 255,
) -> np.ndarray:
    """Apply a small rotation after vertical padding so wide line ends and dots are never clipped."""
    arr = _validate_line_uint8_array(image)
    if abs(angle_deg) < 1e-9:
        return arr.copy()

    height, width = arr.shape[:2]
    pad_y = max(2, math.ceil((width / 2.0) * abs(math.sin(math.radians(angle_deg)))) + 2)

    if arr.ndim == 2:
        padded = np.pad(arr, ((pad_y, pad_y), (0, 0)), mode="constant", constant_values=fill_value)
        rotated = rotate_image(
            padded,
            angle_deg,
            interpolation=InterpolationMode.BILINEAR,
            border_mode=BorderMode.CONSTANT,
            fill_value=fill_value,
        ).data
    else:
        n_ch = arr.shape[2]
        padded = np.pad(arr, ((pad_y, pad_y), (0, 0), (0, 0)), mode="constant", constant_values=fill_value)
        wrapped = PreprocessingImage(
            data=padded,
            mode=ImageMode.COLOR,
            color_space="RGB" if n_ch == 3 else "RGBA",
        )
        rotated = rotate_image(
            wrapped,
            angle_deg,
            interpolation=InterpolationMode.BILINEAR,
            border_mode=BorderMode.CONSTANT,
            fill_value=tuple(fill_value for _ in range(n_ch)),
        ).data
    return np.ascontiguousarray(rotated[pad_y : pad_y + height, :width])


def apply_contrast_brightness(
    image: np.ndarray,
    *,
    contrast_alpha: float,
    brightness_beta: float,
) -> np.ndarray:
    """Apply linear contrast and brightness adjustment around midpoint 128 in float64."""
    arr = _validate_line_uint8_array(image)
    adjusted = contrast_alpha * (arr.astype(np.float64) - 128.0) + 128.0 + brightness_beta
    return np.ascontiguousarray(round_clip_uint8(adjusted))


def apply_mild_gaussian_blur(
    image: np.ndarray,
    *,
    kernel_size: int = 3,
    sigma: float = 0.6,
    fill_value: int = 255,
) -> np.ndarray:
    """Apply mild Phase P02 Gaussian blur per channel to preserve dot/diacritic legibility."""
    arr = _validate_line_uint8_array(image)
    if arr.ndim == 2:
        return np.ascontiguousarray(
            gaussian_blur(
                arr,
                kernel_size=kernel_size,
                sigma=sigma,
                border_mode=BorderMode.REFLECT,
                fill_value=fill_value,
            ).data
        )
    channels = [
        gaussian_blur(
            arr[:, :, c],
            kernel_size=kernel_size,
            sigma=sigma,
            border_mode=BorderMode.REFLECT,
            fill_value=fill_value,
        ).data
        for c in range(arr.shape[2])
    ]
    return np.ascontiguousarray(np.stack(channels, axis=2))


def apply_scan_noise(
    image: np.ndarray,
    *,
    noise_sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add mild zero-mean Gaussian scan grain (no dark impulse specks that mimic Arabic dots)."""
    arr = _validate_line_uint8_array(image)
    noise = rng.normal(loc=0.0, scale=float(noise_sigma), size=arr.shape)
    return np.ascontiguousarray(round_clip_uint8(arr.astype(np.float64) + noise))


def _solve_homography_matrix(
    dst_pts: np.ndarray,
    src_pts: np.ndarray,
) -> np.ndarray:
    """Solve the 3x3 projective homography mapping ``dst (x, y, 1) -> src (u, v, 1)``."""
    a_mat = np.zeros((8, 8), dtype=np.float64)
    b_vec = np.zeros((8,), dtype=np.float64)
    for idx in range(4):
        x, y = float(dst_pts[idx, 0]), float(dst_pts[idx, 1])
        u, v = float(src_pts[idx, 0]), float(src_pts[idx, 1])
        a_mat[2 * idx] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y]
        b_vec[2 * idx] = u
        a_mat[2 * idx + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y]
        b_vec[2 * idx + 1] = v
    coeffs = np.linalg.solve(a_mat, b_vec)
    return np.array(
        [
            [coeffs[0], coeffs[1], coeffs[2]],
            [coeffs[3], coeffs[4], coeffs[5]],
            [coeffs[6], coeffs[7], 1.0],
        ],
        dtype=np.float64,
    )


def apply_subtle_perspective(
    image: np.ndarray,
    *,
    max_shift_ratio: float,
    rng: np.random.Generator,
    fill_value: int = 255,
) -> np.ndarray:
    """Apply a subtle label-preserving projective warp using pure-NumPy inverse bilinear mapping."""
    arr = _validate_line_uint8_array(image)
    height, width = arr.shape[:2]
    max_dx = max(1.0, float(width) * float(max_shift_ratio))
    max_dy = max(1.0, float(height) * float(max_shift_ratio))

    dst_corners = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]],
        dtype=np.float64,
    )
    shifts = np.column_stack(
        [
            rng.uniform(-max_dx, max_dx, size=4),
            rng.uniform(-max_dy, max_dy, size=4),
        ]
    )
    src_corners = dst_corners + shifts
    homog = _solve_homography_matrix(dst_corners, src_corners)

    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    h32 = homog.astype(np.float32)
    denom = h32[2, 0] * xx + h32[2, 1] * yy + h32[2, 2]
    denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    src_x = (h32[0, 0] * xx + h32[0, 1] * yy + h32[0, 2]) / denom
    src_y = (h32[1, 0] * xx + h32[1, 1] * yy + h32[1, 2]) / denom

    inside = (src_x >= 0.0) & (src_x <= width - 1.0) & (src_y >= 0.0) & (src_y <= height - 1.0)
    cx = np.clip(src_x, 0.0, width - 1.0)
    cy = np.clip(src_y, 0.0, height - 1.0)
    x0 = np.floor(cx).astype(np.intp)
    y0 = np.floor(cy).astype(np.intp)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = (cx - x0).astype(np.float32, copy=False)
    wy = (cy - y0).astype(np.float32, copy=False)

    arr_f = arr.astype(np.float32)
    if arr.ndim == 2:
        interp = (
            (1.0 - wy) * ((1.0 - wx) * arr_f[y0, x0] + wx * arr_f[y0, x1])
            + wy * ((1.0 - wx) * arr_f[y1, x0] + wx * arr_f[y1, x1])
        )
        out = np.where(inside, interp, np.float32(fill_value))
        return np.ascontiguousarray(round_clip_uint8(out))

    wx3 = wx[:, :, None]
    wy3 = wy[:, :, None]
    interp = (
        (1.0 - wy3) * ((1.0 - wx3) * arr_f[y0, x0] + wx3 * arr_f[y0, x1])
        + wy3 * ((1.0 - wx3) * arr_f[y1, x0] + wx3 * arr_f[y1, x1])
    )
    out = np.where(inside[:, :, None], interp, np.float32(fill_value))
    return np.ascontiguousarray(round_clip_uint8(out))


def _bilinear_sample_grid(
    arr: np.ndarray,
    src_x: np.ndarray,
    src_y: np.ndarray,
    *,
    fill_value: int = 255,
) -> np.ndarray:
    """Inverse-bilinear sample ``arr`` at continuous coordinates ``(src_x, src_y)``."""
    height, width = arr.shape[:2]
    inside = (src_x >= 0.0) & (src_x <= width - 1.0) & (src_y >= 0.0) & (src_y <= height - 1.0)
    cx = np.clip(src_x, 0.0, width - 1.0)
    cy = np.clip(src_y, 0.0, height - 1.0)
    x0 = np.floor(cx).astype(np.intp)
    y0 = np.floor(cy).astype(np.intp)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = cx - x0
    wy = cy - y0

    arr_f = arr.astype(np.float64)
    if arr.ndim == 2:
        interp = (
            (1.0 - wy) * ((1.0 - wx) * arr_f[y0, x0] + wx * arr_f[y0, x1])
            + wy * ((1.0 - wx) * arr_f[y1, x0] + wx * arr_f[y1, x1])
        )
        out = np.where(inside, interp, float(fill_value))
        return np.ascontiguousarray(round_clip_uint8(out))

    wx3 = wx[:, :, None]
    wy3 = wy[:, :, None]
    interp = (
        (1.0 - wy3) * ((1.0 - wx3) * arr_f[y0, x0] + wx3 * arr_f[y0, x1])
        + wy3 * ((1.0 - wx3) * arr_f[y1, x0] + wx3 * arr_f[y1, x1])
    )
    out = np.where(inside[:, :, None], interp, float(fill_value))
    return np.ascontiguousarray(round_clip_uint8(out))


def apply_slant_shear(
    image: np.ndarray,
    shear_x: float,
    *,
    fill_value: int = 255,
) -> np.ndarray:
    """Apply a realistic handwriting horizontal slant shear without clipping endpoints or dots."""
    arr = _validate_line_uint8_array(image)
    shear = float(shear_x)
    if abs(shear) > 0.15:
        raise AugmentationPolicyError(
            f"Slant shear magnitude |shear_x|={abs(shear):.4f} exceeds label-preserving limit 0.15."
        )
    if abs(shear) < 1e-9:
        return arr.copy()

    height, width = arr.shape[:2]
    pad_x = max(2, math.ceil(abs(shear) * height * 0.5) + 2)
    if arr.ndim == 2:
        padded = np.pad(arr, ((0, 0), (pad_x, pad_x)), mode="constant", constant_values=fill_value)
    else:
        padded = np.pad(
            arr, ((0, 0), (pad_x, pad_x), (0, 0)), mode="constant", constant_values=fill_value
        )
    pw = padded.shape[1]
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(pw, dtype=np.float64),
        indexing="ij",
    )
    cy = (height - 1.0) * 0.5
    src_x = xx - shear * (yy - cy)
    src_y = yy
    warped = _bilinear_sample_grid(padded, src_x, src_y, fill_value=fill_value)
    return np.ascontiguousarray(warped[:, pad_x : pad_x + width])


def apply_stroke_width_variation(
    image: np.ndarray,
    *,
    mode: str,
    strength: float,
) -> np.ndarray:
    """Apply gentle grayscale 2x2 min/max morphological blending to simulate pen-nib width variation.

    Note: P02's ``erode``/``dilate`` require ``ImageMode.BINARY``, so grayscale line crops use
    this pure-NumPy 2x2 sliding-window min/max blend (``strength <= 0.35``) to preserve dots.
    """
    arr = _validate_line_uint8_array(image)
    if mode not in ("thicken", "thin"):
        raise AugmentationPolicyError(f"mode must be 'thicken' or 'thin'; got {mode!r}.")
    alpha = float(strength)
    if not (0.0 <= alpha <= 0.35):
        raise AugmentationPolicyError(
            f"stroke_width strength must be in [0.0, 0.35] to preserve diacritics/dots; got {alpha}."
        )
    if alpha < 1e-6:
        return arr.copy()

    def _blend_2d(chan: np.ndarray) -> np.ndarray:
        padded = np.pad(chan, ((0, 1), (0, 1)), mode="edge")
        windows = sliding_window_view(padded, (2, 2))
        morph = windows.min(axis=(2, 3)) if mode == "thicken" else windows.max(axis=(2, 3))
        blended = (1.0 - alpha) * chan.astype(np.float64) + alpha * morph.astype(np.float64)
        return round_clip_uint8(blended)

    if arr.ndim == 2:
        return np.ascontiguousarray(_blend_2d(arr))
    channels = [_blend_2d(arr[:, :, c]) for c in range(arr.shape[2])]
    return np.ascontiguousarray(np.stack(channels, axis=2))


def _separable_gaussian_smooth_2d(field: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth a 2D float64 displacement field with a separable 1D Gaussian kernel in NumPy."""
    sig = max(0.5, float(sigma))
    radius = max(1, int(math.ceil(2.5 * sig)))
    coords = np.arange(-radius, radius + 1, dtype=np.float64)
    k1d = np.exp(-(coords * coords) / (2.0 * sig * sig))
    k1d /= float(np.sum(k1d))

    pad_y = np.pad(field, ((radius, radius), (0, 0)), mode="reflect")
    win_y = sliding_window_view(pad_y, len(k1d), axis=0)
    tmp = np.tensordot(win_y, k1d, axes=([2], [0]))

    pad_x = np.pad(tmp, ((0, 0), (radius, radius)), mode="reflect")
    win_x = sliding_window_view(pad_x, len(k1d), axis=1)
    return np.tensordot(win_x, k1d, axes=([2], [0]))


def apply_small_elastic_displacement(
    image: np.ndarray,
    *,
    max_displacement_px: float,
    smoothing_sigma: float,
    rng: np.random.Generator,
    fill_value: int = 255,
) -> np.ndarray:
    """Apply a smooth low-frequency handwriting elastic warp moving strokes and dots coherently."""
    arr = _validate_line_uint8_array(image)
    max_disp = float(max_displacement_px)
    if not (0.0 <= max_disp <= 2.5):
        raise AugmentationPolicyError(
            f"max_displacement_px must be in [0.0, 2.5] to preserve letter identity; got {max_disp}."
        )
    if max_disp < 1e-6:
        return arr.copy()

    height, width = arr.shape[:2]
    dx = _separable_gaussian_smooth_2d(rng.uniform(-1.0, 1.0, size=(height, width)), smoothing_sigma)
    dy = _separable_gaussian_smooth_2d(rng.uniform(-1.0, 1.0, size=(height, width)), smoothing_sigma)

    scale = max(float(np.max(np.abs(dx))), float(np.max(np.abs(dy))), 1e-8)
    dx = (dx / scale) * max_disp
    dy = (dy / scale) * max_disp

    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    return _bilinear_sample_grid(arr, xx + dx, yy + dy, fill_value=fill_value)


def apply_crop_margin_jitter(
    image: np.ndarray,
    *,
    max_pad_px: int,
    max_crop_px: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate P03 tight or loose line bounding boxes via mild edge padding or cropping."""
    arr = _validate_line_uint8_array(image)
    h, w = arr.shape[:2]
    fill_val = int(np.median(arr[:2, :])) if arr.ndim == 2 else tuple(int(v) for v in np.median(arr[:2, :], axis=(0, 1)))

    # First decide small trim (only if plenty of vertical margin & height stays >= 18 px)
    top_d = int(rng.integers(-min(max_crop_px, max(0, (h - 18) // 2)), max_pad_px + 1))
    bot_d = int(rng.integers(-min(max_crop_px, max(0, (h - 18) // 2)), max_pad_px + 1))
    left_d = int(rng.integers(-min(max_crop_px, max(0, (w - 20) // 4)), max_pad_px + 1))
    right_d = int(rng.integers(-min(max_crop_px, max(0, (w - 20) // 4)), max_pad_px + 1))

    y0 = max(0, -top_d) if top_d < 0 else 0
    y1 = h - max(0, -bot_d) if bot_d < 0 else h
    x0 = max(0, -left_d) if left_d < 0 else 0
    x1 = w - max(0, -right_d) if right_d < 0 else w
    if y1 - y0 < 16:
        y0, y1 = 0, h
    if x1 - x0 < 16:
        x0, x1 = 0, w

    cropped = arr[y0:y1, x0:x1]
    pt = max(0, top_d)
    pb = max(0, bot_d)
    pl = max(0, left_d)
    pr = max(0, right_d)
    if pt == pb == pl == pr == 0:
        return np.ascontiguousarray(cropped)

    if cropped.ndim == 2:
        padded = np.pad(cropped, ((pt, pb), (pl, pr)), mode="edge")
        return np.ascontiguousarray(padded)
    padded = np.pad(cropped, ((pt, pb), (pl, pr), (0, 0)), mode="edge")
    return np.ascontiguousarray(padded)


def apply_dpi_resample(
    image: np.ndarray,
    *,
    scale_factor: float,
) -> np.ndarray:
    """Downscale and upsample back via bilinear grid to mimic lower-DPI scan rasterization."""
    arr = _validate_line_uint8_array(image)
    s = float(scale_factor)
    h, w = arr.shape[:2]
    low_h = max(12, int(round(h * s)))
    low_w = max(16, int(round(w * s)))
    if low_h >= h and low_w >= w:
        return arr.copy()

    from PIL import Image

    pil = Image.fromarray(arr)
    small = pil.resize((low_w, low_h), resample=Image.Resampling.BILINEAR)
    restored = small.resize((w, h), resample=Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(restored, dtype=np.uint8))


class TrainingAugmentor:
    """Applies profile-appropriate, label-preserving augmentations ONLY to the ``train`` split."""

    def __init__(self, config: AugmentationConfig) -> None:
        self.config = config

    @classmethod
    def from_policy_id(cls, policy_id: str) -> TrainingAugmentor:
        """Load a ``TrainingAugmentor`` by policy ID from ``configs/augmentation/``."""
        path = (DEFAULT_AUGMENTATION_DIR / f"{policy_id}.json").resolve()
        return cls(AugmentationConfig.from_json_file(path))

    def augment_line(
        self,
        image: np.ndarray,
        *,
        split_name: str,
        profile_id: str,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> AugmentationResult:
        """Augment a training line image without mutating the input array.

        Raises ``AugmentationPolicyError`` if ``split_name != 'train'`` or if
        ``profile_id == 'quran_mushaf_future'``.
        """
        clean_split = split_name.strip().lower()
        if clean_split != "train":
            raise AugmentationPolicyError(
                f"Augmentation is strictly forbidden on split {split_name!r}; "
                "held-out validation and test sets must never be augmented."
            )
        if profile_id == "quran_mushaf_future":
            raise AugmentationPolicyError(
                "Profile 'quran_mushaf_future' is locked from general training and augmentation."
            )

        out = _validate_line_uint8_array(image).copy()
        gen = rng if rng is not None else np.random.default_rng(seed)
        applied: list[dict[str, Any]] = []

        rot_cfg = self.config.small_rotation
        if rot_cfg.get("enabled") and float(gen.random()) < float(rot_cfg["probability"]):
            angle = float(gen.uniform(float(rot_cfg["min_angle_deg"]), float(rot_cfg["max_angle_deg"])))
            out = apply_small_rotation(out, angle, fill_value=self.config.fill_value)
            applied.append({"transform": "small_rotation", "angle_deg": round(angle, 4)})

        slant_cfg = self.config.slant_shear
        if slant_cfg.get("enabled") and float(gen.random()) < float(slant_cfg["probability"]):
            shear = float(gen.uniform(float(slant_cfg["min_shear"]), float(slant_cfg["max_shear"])))
            out = apply_slant_shear(out, shear, fill_value=self.config.fill_value)
            applied.append({"transform": "slant_shear", "shear_x": round(shear, 4)})

        elastic_cfg = self.config.small_elastic
        if elastic_cfg.get("enabled") and float(gen.random()) < float(elastic_cfg["probability"]):
            max_disp = float(elastic_cfg["max_displacement_px"])
            sm_sigma = float(elastic_cfg["smoothing_sigma"])
            out = apply_small_elastic_displacement(
                out,
                max_displacement_px=max_disp,
                smoothing_sigma=sm_sigma,
                rng=gen,
                fill_value=self.config.fill_value,
            )
            applied.append(
                {
                    "transform": "small_elastic",
                    "max_displacement_px": round(max_disp, 3),
                    "smoothing_sigma": round(sm_sigma, 2),
                }
            )

        stroke_cfg = self.config.stroke_width
        if stroke_cfg.get("enabled") and float(gen.random()) < float(stroke_cfg["probability"]):
            mode = "thicken" if float(gen.random()) < 0.5 else "thin"
            strength = float(
                gen.uniform(float(stroke_cfg["strength_min"]), float(stroke_cfg["strength_max"]))
            )
            out = apply_stroke_width_variation(out, mode=mode, strength=strength)
            applied.append(
                {"transform": "stroke_width", "mode": mode, "strength": round(strength, 4)}
            )

        persp_cfg = self.config.subtle_perspective
        if persp_cfg.get("enabled") and float(gen.random()) < float(persp_cfg["probability"]):
            ratio = float(persp_cfg["max_shift_ratio"])
            out = apply_subtle_perspective(out, max_shift_ratio=ratio, rng=gen, fill_value=self.config.fill_value)
            applied.append({"transform": "subtle_perspective", "max_shift_ratio": ratio})

        cb_cfg = self.config.contrast_brightness
        if cb_cfg.get("enabled") and float(gen.random()) < float(cb_cfg["probability"]):
            alpha = float(gen.uniform(float(cb_cfg["contrast_min"]), float(cb_cfg["contrast_max"])))
            beta = float(gen.uniform(float(cb_cfg["brightness_min"]), float(cb_cfg["brightness_max"])))
            out = apply_contrast_brightness(out, contrast_alpha=alpha, brightness_beta=beta)
            applied.append(
                {"transform": "contrast_brightness", "alpha": round(alpha, 4), "beta": round(beta, 2)}
            )

        blur_cfg = self.config.mild_gaussian_blur
        if blur_cfg.get("enabled") and float(gen.random()) < float(blur_cfg["probability"]):
            ksize = int(blur_cfg["kernel_size"])
            sigma = float(gen.uniform(float(blur_cfg["sigma_min"]), float(blur_cfg["sigma_max"])))
            out = apply_mild_gaussian_blur(out, kernel_size=ksize, sigma=sigma, fill_value=self.config.fill_value)
            applied.append({"transform": "mild_gaussian_blur", "kernel_size": ksize, "sigma": round(sigma, 4)})

        noise_cfg = self.config.scan_noise
        if noise_cfg.get("enabled") and float(gen.random()) < float(noise_cfg["probability"]):
            nsigma = float(gen.uniform(float(noise_cfg["gaussian_sigma_min"]), float(noise_cfg["gaussian_sigma_max"])))
            out = apply_scan_noise(out, noise_sigma=nsigma, rng=gen)
            applied.append({"transform": "scan_noise", "gaussian_sigma": round(nsigma, 4)})

        jitter_cfg = self.config.crop_margin_jitter
        if jitter_cfg.get("enabled") and float(gen.random()) < float(jitter_cfg["probability"]):
            max_pad = int(jitter_cfg.get("max_pad_px", 6))
            max_crop = int(jitter_cfg.get("max_crop_px", 2))
            out = apply_crop_margin_jitter(out, max_pad_px=max_pad, max_crop_px=max_crop, rng=gen)
            applied.append({"transform": "crop_margin_jitter"})

        dpi_cfg = self.config.dpi_resample
        if dpi_cfg.get("enabled") and float(gen.random()) < float(dpi_cfg["probability"]):
            scale = float(gen.uniform(float(dpi_cfg.get("min_scale", 0.58)), float(dpi_cfg.get("max_scale", 0.92))))
            out = apply_dpi_resample(out, scale_factor=scale)
            applied.append({"transform": "dpi_resample", "scale": round(scale, 3)})

        pol_cfg = self.config.polarity_invert
        if pol_cfg.get("enabled") and float(gen.random()) < float(pol_cfg["probability"]):
            out = np.ascontiguousarray(255 - out)
            applied.append({"transform": "polarity_invert"})

        return AugmentationResult(
            image=out,
            profile_id=profile_id,
            split_name=clean_split,
            applied_transforms=tuple(applied),
        )
