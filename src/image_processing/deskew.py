"""Algorithm 9: Projection-profile skew estimation and from-scratch geometric deskew."""

from __future__ import annotations

import math

import numpy as np

from src.image_processing.exceptions import InvalidParameterError
from src.image_processing.grayscale import rgb_to_grayscale
from src.image_processing.models import (
    BinaryPolarity,
    BorderMode,
    DeskewResult,
    ImageMode,
    InterpolationMode,
    PreprocessingImage,
    SkewEstimate,
    coerce_preprocessing_image,
    round_clip_uint8,
    validate_finite_float,
    validate_positive_float,
    validate_uint8_scalar,
)
from src.image_processing.thresholding import threshold_otsu

_ROTATION_BORDER_MODES = frozenset({BorderMode.CONSTANT, BorderMode.REPLICATE})


def _resolve_fill_value(
    wrapped: PreprocessingImage,
    fill_value: int | tuple[int, ...] | None,
) -> int | tuple[int, ...]:
    """Validate and resolve default border fill values per ImageMode/color_space."""
    if wrapped.mode == ImageMode.GRAY:
        if fill_value is None:
            return 255
        return validate_uint8_scalar("fill_value", fill_value)

    if wrapped.mode == ImageMode.BINARY:
        assert wrapped.polarity is not None
        if fill_value is None:
            return 255 if wrapped.polarity == BinaryPolarity.DARK_INK_ON_LIGHT else 0
        fv = validate_uint8_scalar("fill_value", fill_value)
        if fv not in (0, 255):
            raise InvalidParameterError(
                f"fill_value for BINARY image must be 0 or 255; got {fv}."
            )
        return fv

    # ImageMode.COLOR
    n_ch = wrapped.channel_count
    if fill_value is None:
        return tuple(255 for _ in range(n_ch))
    if isinstance(fill_value, int) and not isinstance(fill_value, bool):
        fv = validate_uint8_scalar("fill_value", fill_value)
        return tuple(fv for _ in range(n_ch))
    if isinstance(fill_value, tuple) and len(fill_value) == n_ch:
        return tuple(validate_uint8_scalar(f"fill_value[{i}]", v) for i, v in enumerate(fill_value))
    raise InvalidParameterError(
        f"fill_value for {wrapped.color_space} must be an int or {n_ch}-tuple of ints in [0, 255]; "
        f"got {fill_value!r}."
    )


def rotate_image(
    image: np.ndarray | PreprocessingImage,
    angle_deg: float,
    *,
    interpolation: InterpolationMode | None = None,
    border_mode: BorderMode = BorderMode.CONSTANT,
    fill_value: int | tuple[int, ...] | None = None,
) -> PreprocessingImage:
    """Rotate a ``COLOR``, ``GRAY``, or ``BINARY`` image counter-clockwise using inverse mapping.

    Positive ``angle_deg`` rotates visually counter-clockwise around the pixel center
    ``((W - 1) / 2, (H - 1) / 2)`` without flipping axes or altering RTL orientation.
    ``BINARY`` images strictly enforce ``InterpolationMode.NEAREST`` to preserve ``{0, 255}``.
    """
    wrapped = coerce_preprocessing_image(image)
    angle = validate_finite_float("angle_deg", angle_deg)

    if not isinstance(border_mode, BorderMode) or border_mode not in _ROTATION_BORDER_MODES:
        raise InvalidParameterError(
            f"border_mode for rotate_image must be CONSTANT or REPLICATE; got {border_mode!r}."
        )

    if interpolation is None:
        resolved_interp = (
            InterpolationMode.NEAREST
            if wrapped.mode == ImageMode.BINARY
            else InterpolationMode.BILINEAR
        )
    elif not isinstance(interpolation, InterpolationMode):
        raise InvalidParameterError(f"Invalid interpolation mode: {interpolation!r}.")
    else:
        resolved_interp = interpolation

    if wrapped.mode == ImageMode.BINARY and resolved_interp != InterpolationMode.NEAREST:
        raise InvalidParameterError(
            "BINARY images require InterpolationMode.NEAREST during rotation to preserve {0, 255}."
        )

    resolved_fill = _resolve_fill_value(wrapped, fill_value)

    if abs(angle) < 1e-12:
        return PreprocessingImage(
            data=wrapped.data,
            mode=wrapped.mode,
            color_space=wrapped.color_space,
            polarity=wrapped.polarity,
            source_file_name=wrapped.source_file_name,
            source_sha256=wrapped.source_sha256,
            page_index=wrapped.page_index,
            warnings=wrapped.warnings,
        )

    height, width = wrapped.height, wrapped.width
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    rad = math.radians(angle)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    yy_dst, xx_dst = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    dx = xx_dst - cx
    dy = yy_dst - cy

    # Inverse mapping in screen coordinates (x right, y down) for visual CCW rotation by +angle.
    x_src = cx + dx * cos_a - dy * sin_a
    y_src = cy + dx * sin_a + dy * cos_a

    if border_mode == BorderMode.REPLICATE:
        in_bounds = np.ones((height, width), dtype=bool)
        x_src = np.clip(x_src, 0.0, float(width - 1))
        y_src = np.clip(y_src, 0.0, float(height - 1))
    else:
        in_bounds = (
            (x_src >= 0.0)
            & (x_src <= float(width - 1))
            & (y_src >= 0.0)
            & (y_src <= float(height - 1))
        )

    arr = wrapped.data
    if resolved_interp == InterpolationMode.NEAREST:
        xi = np.clip(np.floor(x_src + 0.5).astype(np.intp), 0, width - 1)
        yi = np.clip(np.floor(y_src + 0.5).astype(np.intp), 0, height - 1)
        out = arr[yi, xi].copy()
    else:
        x0 = np.floor(x_src).astype(np.intp)
        y0 = np.floor(y_src).astype(np.intp)
        wx = x_src - x0.astype(np.float64)
        wy = y_src - y0.astype(np.float64)

        x0c = np.clip(x0, 0, width - 1)
        x1c = np.clip(x0 + 1, 0, width - 1)
        y0c = np.clip(y0, 0, height - 1)
        y1c = np.clip(y0 + 1, 0, height - 1)

        p00 = arr[y0c, x0c].astype(np.float64)
        p01 = arr[y0c, x1c].astype(np.float64)
        p10 = arr[y1c, x0c].astype(np.float64)
        p11 = arr[y1c, x1c].astype(np.float64)

        if arr.ndim == 3:
            wx = wx[..., None]
            wy = wy[..., None]

        blended = (
            (1.0 - wy) * (1.0 - wx) * p00
            + (1.0 - wy) * wx * p01
            + wy * (1.0 - wx) * p10
            + wy * wx * p11
        )
        out = round_clip_uint8(blended)

    if border_mode == BorderMode.CONSTANT and not bool(np.all(in_bounds)):
        if out.ndim == 2:
            out[~in_bounds] = int(resolved_fill)  # type: ignore[arg-type]
        else:
            out[~in_bounds] = np.array(resolved_fill, dtype=np.uint8)

    return PreprocessingImage(
        data=out,
        mode=wrapped.mode,
        color_space=wrapped.color_space,
        polarity=wrapped.polarity,
        source_file_name=wrapped.source_file_name,
        source_sha256=wrapped.source_sha256,
        page_index=wrapped.page_index,
        warnings=wrapped.warnings,
    )


def estimate_skew_angle(
    image: np.ndarray | PreprocessingImage,
    *,
    min_angle_deg: float = -15.0,
    max_angle_deg: float = 15.0,
    angle_step_deg: float = 0.5,
    polarity: BinaryPolarity | None = None,
    min_ink_pixels: int = 10,
    max_eval_dim: int = 1000,
) -> SkewEstimate:
    """Estimate page skew via horizontal projection-profile variance maximization.

    Reports ``skew_angle_deg`` (the detected visual tilt of text baselines) and
    ``correction_angle_deg = -skew_angle_deg`` (the rotation angle needed to
    restore horizontal lines).
    """
    wrapped = coerce_preprocessing_image(image)
    min_a = validate_finite_float("min_angle_deg", min_angle_deg)
    max_a = validate_finite_float("max_angle_deg", max_angle_deg)
    step_a = validate_positive_float("angle_step_deg", angle_step_deg)
    if min_a < -45.0 or max_a > 45.0 or min_a >= max_a:
        raise InvalidParameterError(
            f"Angle search range must satisfy -45.0 <= min_angle_deg < max_angle_deg <= 45.0; "
            f"got [{min_a}, {max_a}]."
        )
    if isinstance(min_ink_pixels, bool) or not isinstance(min_ink_pixels, int) or min_ink_pixels < 1:
        raise InvalidParameterError(
            f"min_ink_pixels must be an int >= 1; got {min_ink_pixels!r}."
        )
    if isinstance(max_eval_dim, bool) or not isinstance(max_eval_dim, int) or max_eval_dim < 16:
        raise InvalidParameterError(
            f"max_eval_dim must be an int >= 16; got {max_eval_dim!r}."
        )

    if wrapped.mode == ImageMode.BINARY:
        assert wrapped.polarity is not None
        if polarity is not None and polarity != wrapped.polarity:
            raise InvalidParameterError(
                f"Provided polarity ({polarity.value}) conflicts with BINARY polarity ({wrapped.polarity.value})."
            )
        pol = wrapped.polarity
        ink_mask = wrapped.data == (0 if pol == BinaryPolarity.DARK_INK_ON_LIGHT else 255)
    else:
        pol = polarity if polarity is not None else BinaryPolarity.DARK_INK_ON_LIGHT
        if not isinstance(pol, BinaryPolarity):
            raise InvalidParameterError(f"Invalid polarity: {pol!r}.")
        gray_img = rgb_to_grayscale(wrapped) if wrapped.mode == ImageMode.COLOR else wrapped
        otsu = threshold_otsu(gray_img, polarity=pol)
        if otsu.was_constant:
            return SkewEstimate(
                skew_angle_deg=0.0,
                correction_angle_deg=0.0,
                tested_angles_deg=(0.0,),
                projection_variances=(0.0,),
                confidence_ratio=1.0,
                ink_pixel_count=0,
                is_degenerate=True,
            )
        ink_mask = otsu.image.data == (0 if pol == BinaryPolarity.DARK_INK_ON_LIGHT else 255)

    max_side = max(ink_mask.shape)
    if max_side > max_eval_dim:
        stride = math.ceil(max_side / max_eval_dim)
        eval_mask = ink_mask[::stride, ::stride]
    else:
        eval_mask = ink_mask

    eval_h, eval_w = eval_mask.shape
    ys, xs = np.nonzero(eval_mask)
    ink_count = int(ys.size)

    if ink_count < min_ink_pixels or ink_count == eval_mask.size:
        return SkewEstimate(
            skew_angle_deg=0.0,
            correction_angle_deg=0.0,
            tested_angles_deg=(0.0,),
            projection_variances=(0.0,),
            confidence_ratio=1.0,
            ink_pixel_count=ink_count,
            is_degenerate=True,
        )

    # Candidate skew angles in [min_a, max_a]; ensure 0.0 is included when inside range.
    n_steps = int(math.floor((max_a - min_a) / step_a + 1e-9)) + 1
    candidate_skews = [round(min_a + i * step_a, 6) for i in range(n_steps)]
    candidate_skews = [a for a in candidate_skews if a <= max_a + 1e-9]
    if min_a <= 0.0 <= max_a and all(abs(a) > 1e-9 for a in candidate_skews):
        candidate_skews.append(0.0)
        candidate_skews.sort()

    cx = (eval_w - 1) / 2.0
    cy = (eval_h - 1) / 2.0
    dx = xs.astype(np.float64) - cx
    dy = ys.astype(np.float64) - cy
    n_bins = int(math.ceil(math.hypot(eval_h, eval_w))) + 2

    variances: list[float] = []
    zero_variance: float | None = None

    for skew_a in candidate_skews:
        phi = -skew_a  # Correction rotation applied to undo skew_a.
        rad = math.radians(phi)
        y_rot = cy - dx * math.sin(rad) + dy * math.cos(rad)
        y_idx = np.floor(y_rot + 0.5).astype(np.intp)
        shifted = y_idx - int(y_idx.min())
        counts = np.bincount(shifted, minlength=n_bins)[:n_bins].astype(np.float64)
        var = float(np.var(counts))
        variances.append(var)
        if abs(skew_a) < 1e-9:
            zero_variance = var

    best_idx = int(np.argmax(np.asarray(variances, dtype=np.float64)))
    best_skew = float(candidate_skews[best_idx])
    if abs(best_skew) < 1e-9:
        best_skew = 0.0
    correction = 0.0 if best_skew == 0.0 else -best_skew
    best_var = variances[best_idx]
    baseline_var = zero_variance if zero_variance is not None else variances[0]
    confidence_ratio = float(best_var / max(baseline_var, 1e-12))

    return SkewEstimate(
        skew_angle_deg=best_skew,
        correction_angle_deg=correction,
        tested_angles_deg=tuple(candidate_skews),
        projection_variances=tuple(variances),
        confidence_ratio=confidence_ratio,
        ink_pixel_count=ink_count,
        is_degenerate=False,
    )


def deskew_image(
    image: np.ndarray | PreprocessingImage,
    *,
    min_angle_deg: float = -15.0,
    max_angle_deg: float = 15.0,
    angle_step_deg: float = 0.5,
    polarity: BinaryPolarity | None = None,
    interpolation: InterpolationMode | None = None,
    border_mode: BorderMode = BorderMode.CONSTANT,
    fill_value: int | tuple[int, ...] | None = None,
    min_correction_deg: float = 0.0,
) -> DeskewResult:
    """Estimate document skew and rotate the image to align text baselines horizontally."""
    wrapped = coerce_preprocessing_image(image)
    min_corr = validate_finite_float("min_correction_deg", min_correction_deg)
    if min_corr < 0.0:
        raise InvalidParameterError(
            f"min_correction_deg must be >= 0; got {min_correction_deg}."
        )

    estimate = estimate_skew_angle(
        wrapped,
        min_angle_deg=min_angle_deg,
        max_angle_deg=max_angle_deg,
        angle_step_deg=angle_step_deg,
        polarity=polarity,
    )

    resolved_interp = (
        interpolation
        if interpolation is not None
        else (
            InterpolationMode.NEAREST
            if wrapped.mode == ImageMode.BINARY
            else InterpolationMode.BILINEAR
        )
    )

    if estimate.is_degenerate or abs(estimate.correction_angle_deg) < min_corr:
        corrected = rotate_image(
            wrapped,
            0.0,
            interpolation=resolved_interp,
            border_mode=border_mode,
            fill_value=fill_value,
        )
    else:
        corrected = rotate_image(
            wrapped,
            estimate.correction_angle_deg,
            interpolation=resolved_interp,
            border_mode=border_mode,
            fill_value=fill_value,
        )

    return DeskewResult(
        image=corrected,
        estimate=estimate,
        interpolation=resolved_interp,
        border_mode=border_mode,
    )
