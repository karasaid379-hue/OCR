"""Separate training-time augmentation layer with strict test-set and RTL-flip safeguards."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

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
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    denom = homog[2, 0] * xx + homog[2, 1] * yy + homog[2, 2]
    denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
    src_x = (homog[0, 0] * xx + homog[0, 1] * yy + homog[0, 2]) / denom
    src_y = (homog[1, 0] * xx + homog[1, 1] * yy + homog[1, 2]) / denom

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

        return AugmentationResult(
            image=out,
            profile_id=profile_id,
            split_name=clean_split,
            applied_transforms=tuple(applied),
        )
