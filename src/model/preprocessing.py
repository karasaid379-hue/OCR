"""Aspect-ratio-preserving line image normalization for CRNN input (no horizontal mirroring)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src.image_processing.grayscale import BT601_WEIGHTS, rgb_to_grayscale
from src.model.config import SUPPORTED_CONTRAST_MODES
from src.model.exceptions import LinePreprocessingError


@dataclass(frozen=True)
class NormalizedLineSample:
    """Normalized line image tensor ready for variable-width CRNN collation.

    Tensor shape is ``(C, target_height, scaled_width)`` with ``float32`` values
    scaled into ``[-1.0, +1.0]``. Source image orientation is strictly preserved.
    """

    tensor: torch.Tensor
    original_height: int
    original_width: int
    scaled_width: int
    was_width_clamped: bool


def _to_numpy_hwc(image: np.ndarray | torch.Tensor) -> np.ndarray:
    """Validate and convert input ``(H, W)`` or ``(H, W, C)`` image to NumPy."""
    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu().numpy()
    elif isinstance(image, np.ndarray):
        arr = image
    else:
        raise LinePreprocessingError(
            f"image must be a numpy.ndarray or torch.Tensor; got {type(image).__name__}."
        )

    if arr.ndim == 2:
        h, w = arr.shape
        arr_hwc = arr[:, :, None]
    elif arr.ndim == 3:
        h, w, c = arr.shape
        if c not in (1, 3, 4):
            raise LinePreprocessingError(
                f"3D image must have channel count 1, 3, or 4 in (H, W, C) layout; got shape {arr.shape}."
            )
        arr_hwc = arr
    else:
        raise LinePreprocessingError(
            f"image must be 2D (H, W) or 3D (H, W, C); got shape {arr.shape}."
        )

    if h < 1 or w < 1:
        raise LinePreprocessingError(
            f"image height and width must both be >= 1; got ({h}, {w})."
        )
    return arr_hwc


def _convert_channels_and_range(arr_hwc: np.ndarray, *, in_channels: int) -> torch.Tensor:
    """Convert validated ``(H, W, C)`` array to ``(C_out, H, W)`` float32 in ``[0.0, 1.0]``."""
    if in_channels not in (1, 3):
        raise LinePreprocessingError(f"in_channels must be 1 or 3; got {in_channels!r}.")

    c_in = arr_hwc.shape[2]
    if arr_hwc.dtype == np.uint8:
        if in_channels == 1:
            if c_in == 1:
                gray_u8 = arr_hwc[:, :, 0]
            else:
                # Reuse Phase P02's from-scratch BT.601 grayscale conversion.
                gray_u8 = rgb_to_grayscale(arr_hwc).data
            float_01 = gray_u8.astype(np.float32) / 255.0
            return torch.from_numpy(float_01).unsqueeze(0)  # (1, H, W)
        # in_channels == 3
        if c_in == 1:
            rep = np.repeat(arr_hwc, 3, axis=2)
            float_01 = rep.astype(np.float32) / 255.0
        elif c_in == 3:
            float_01 = arr_hwc.astype(np.float32) / 255.0
        else:
            # Composite RGBA over white background [255, 255, 255].
            rgba = arr_hwc.astype(np.float32) / 255.0
            alpha = rgba[:, :, 3:4]
            float_01 = alpha * rgba[:, :, :3] + (1.0 - alpha)
        return torch.from_numpy(np.ascontiguousarray(float_01.transpose(2, 0, 1)))

    if not np.issubdtype(arr_hwc.dtype, np.floating):
        raise LinePreprocessingError(
            f"Unsupported image dtype {arr_hwc.dtype!r}. Expected uint8 in [0, 255] "
            "or floating point in [0.0, 1.0]."
        )

    if not np.isfinite(arr_hwc).all():
        raise LinePreprocessingError("Floating-point line image contains NaN or Inf values.")

    min_val = float(arr_hwc.min())
    max_val = float(arr_hwc.max())
    if min_val < -1e-5 or max_val > 1.0 + 1e-5:
        raise LinePreprocessingError(
            f"Floating-point line image values must lie in [0.0, 1.0]; got [{min_val:.6f}, {max_val:.6f}]."
        )

    clipped = np.clip(arr_hwc.astype(np.float32, copy=False), 0.0, 1.0)
    if in_channels == 1:
        if c_in == 1:
            gray = clipped[:, :, 0]
        else:
            rgb = clipped[:, :, :3]
            if c_in == 4:
                alpha = clipped[:, :, 3:4]
                rgb = alpha * rgb + (1.0 - alpha)
            w_r, w_g, w_b = BT601_WEIGHTS
            gray = (w_r * rgb[:, :, 0] + w_g * rgb[:, :, 1] + w_b * rgb[:, :, 2]).astype(
                np.float32
            )
        return torch.from_numpy(np.ascontiguousarray(gray)).unsqueeze(0)  # (1, H, W)

    # in_channels == 3
    if c_in == 1:
        rgb_out = np.repeat(clipped, 3, axis=2)
    elif c_in == 3:
        rgb_out = clipped
    else:
        alpha = clipped[:, :, 3:4]
        rgb_out = alpha * clipped[:, :, :3] + (1.0 - alpha)
    return torch.from_numpy(np.ascontiguousarray(rgb_out.transpose(2, 0, 1)))


def normalize_line_contrast_and_polarity(
    image_01: np.ndarray,
    *,
    min_span: float = 35.0 / 255.0,
) -> np.ndarray:
    """Normalize dark-on-light vs light-on-dark polarity and stretch P2-P98 contrast softly.

    Preserves anti-aliased edge gradients and diacritic dots without destructive binary
    thresholding. Implemented directly with NumPy statistics.
    """
    arr = np.asarray(image_01, dtype=np.float32)
    if arr.ndim == 2:
        work = arr
    elif arr.ndim == 3 and arr.shape[0] == 1:
        work = arr[0]
    else:
        # Multi-channel (C, H, W): measure luminance statistics uniformly across channels.
        work = arr.mean(axis=0)

    h, w = work.shape
    border_pad = min(2, max(1, min(h, w) // 8))
    top = work[:border_pad, :].ravel()
    bot = work[h - border_pad :, :].ravel()
    left = work[:, :border_pad].ravel()
    right = work[:, w - border_pad :].ravel()
    border_pixels = np.concatenate((top, bot, left, right))

    bg_med = float(np.median(border_pixels))
    p95 = float(np.percentile(work, 95.0))
    inverted = bg_med < 0.45 and (p95 - bg_med) > 0.12

    out = (1.0 - arr) if inverted else arr.copy()
    stats_view = (1.0 - work) if inverted else work
    p_low = float(np.percentile(stats_view, 2.0))
    p_high = float(np.percentile(stats_view, 98.0))
    span = p_high - p_low
    if span >= min_span:
        out = np.clip((out - p_low) / span, 0.0, 1.0).astype(np.float32, copy=False)
    else:
        out = np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)
    return out


def normalize_line_image(
    image: np.ndarray | torch.Tensor,
    *,
    target_height: int = 64,
    in_channels: int = 1,
    min_width: int = 16,
    max_width: int | None = 2048,
    contrast_normalization: str = "none",
) -> NormalizedLineSample:
    """Resize a line crop to ``target_height`` preserving aspect ratio and reading orientation.

    This function NEVER horizontally mirrors an image (neither for LTR nor RTL scripts).
    """
    if isinstance(target_height, bool) or not isinstance(target_height, int) or target_height < 16:
        raise LinePreprocessingError(f"target_height must be an int >= 16; got {target_height!r}.")
    if isinstance(min_width, bool) or not isinstance(min_width, int) or min_width < 16:
        raise LinePreprocessingError(f"min_width must be an int >= 16; got {min_width!r}.")
    if max_width is not None and (
        isinstance(max_width, bool) or not isinstance(max_width, int) or max_width < min_width
    ):
        raise LinePreprocessingError(
            f"max_width must be None or >= min_width ({min_width}); got {max_width!r}."
        )
    if contrast_normalization not in SUPPORTED_CONTRAST_MODES:
        raise LinePreprocessingError(
            f"Unsupported contrast_normalization={contrast_normalization!r}; "
            f"expected one of {SUPPORTED_CONTRAST_MODES!r}."
        )

    arr_hwc = _to_numpy_hwc(image)
    orig_h, orig_w = int(arr_hwc.shape[0]), int(arr_hwc.shape[1])

    chw_01 = _convert_channels_and_range(arr_hwc, in_channels=in_channels)
    if contrast_normalization == "percentile_polarity_v1":
        norm_np = normalize_line_contrast_and_polarity(chw_01.detach().cpu().numpy())
        chw_01 = torch.from_numpy(np.ascontiguousarray(norm_np))

    raw_scaled_w = int(round(orig_w * (target_height / orig_h)))
    scaled_width = max(min_width, raw_scaled_w)
    if max_width is not None:
        scaled_width = min(max_width, scaled_width)
    was_clamped = scaled_width != raw_scaled_w

    # Shape transform: (C, H_orig, W_orig) -> (1, C, H_orig, W_orig) -> (C, H_target, W_scaled)
    resized = F.interpolate(
        chw_01.unsqueeze(0),
        size=(target_height, scaled_width),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)

    # Standardize [0.0, 1.0] -> [-1.0, +1.0] where +1.0 represents light background paper.
    standardized = torch.clamp((resized - 0.5) / 0.5, min=-1.0, max=1.0).to(dtype=torch.float32)
    return NormalizedLineSample(
        tensor=standardized,
        original_height=orig_h,
        original_width=orig_w,
        scaled_width=scaled_width,
        was_width_clamped=was_clamped,
    )
