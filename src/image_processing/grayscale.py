"""Algorithm 1: From-scratch RGB/RGBA to grayscale luminance conversion (ITU-R BT.601)."""

from __future__ import annotations

import numpy as np

from src.image_processing.exceptions import IncompatibleImageModeError, InvalidParameterError
from src.image_processing.models import (
    AlphaGrayscalePolicy,
    ImageMode,
    PreprocessingImage,
    coerce_preprocessing_image,
    round_clip_uint8,
    validate_uint8_scalar,
)

BT601_WEIGHTS: tuple[float, float, float] = (0.299, 0.587, 0.114)


def _validate_background_rgb(background_rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Validate an RGB background color tuple of three integers in [0, 255]."""
    if not isinstance(background_rgb, tuple) or len(background_rgb) != 3:
        raise InvalidParameterError(
            f"background_rgb must be a 3-tuple of ints in [0, 255]; got {background_rgb!r}."
        )
    return (
        validate_uint8_scalar("background_rgb[0]", background_rgb[0]),
        validate_uint8_scalar("background_rgb[1]", background_rgb[1]),
        validate_uint8_scalar("background_rgb[2]", background_rgb[2]),
    )


def rgb_to_grayscale(
    image: np.ndarray | PreprocessingImage,
    *,
    alpha_policy: AlphaGrayscalePolicy = AlphaGrayscalePolicy.COMPOSITE_OVER_BACKGROUND,
    background_rgb: tuple[int, int, int] = (255, 255, 255),
) -> PreprocessingImage:
    """Convert an RGB, RGBA, or GRAY image into single-channel ``GRAY`` luminance.

    Uses ITU-R BT.601 weights ``Y = 0.299 * R + 0.587 * G + 0.114 * B`` in
    ``float64`` precision (expecting explicit ``RGB``/``RGBA`` channel order,
    never ``BGR``), then rounds half-up and clips to ``uint8``.

    For 4-channel ``RGBA`` images, ``COMPOSITE_OVER_BACKGROUND`` blends foreground
    colors over ``background_rgb`` using ``alpha = A / 255.0`` before computing
    luminance so transparent margins do not turn black.
    """
    if not isinstance(alpha_policy, AlphaGrayscalePolicy):
        raise InvalidParameterError(
            f"alpha_policy must be an AlphaGrayscalePolicy; got {alpha_policy!r}."
        )
    bg_r, bg_g, bg_b = _validate_background_rgb(background_rgb)
    wrapped = coerce_preprocessing_image(image)

    if wrapped.mode == ImageMode.BINARY:
        raise IncompatibleImageModeError(
            "rgb_to_grayscale cannot accept a BINARY image; expected COLOR (RGB/RGBA) or GRAY."
        )

    if wrapped.mode == ImageMode.GRAY:
        return PreprocessingImage(
            data=wrapped.data,
            mode=ImageMode.GRAY,
            color_space="GRAY",
            polarity=None,
            source_file_name=wrapped.source_file_name,
            source_sha256=wrapped.source_sha256,
            page_index=wrapped.page_index,
            warnings=wrapped.warnings,
        )

    arr_f64 = wrapped.data.astype(np.float64)
    if wrapped.color_space == "RGB":
        rgb = arr_f64
    elif wrapped.color_space == "RGBA":
        rgb = arr_f64[:, :, :3]
        if alpha_policy == AlphaGrayscalePolicy.COMPOSITE_OVER_BACKGROUND:
            alpha = arr_f64[:, :, 3:4] / 255.0
            bg = np.array([bg_r, bg_g, bg_b], dtype=np.float64).reshape((1, 1, 3))
            rgb = alpha * rgb + (1.0 - alpha) * bg
    else:  # pragma: no cover
        raise IncompatibleImageModeError(f"Unexpected color_space: {wrapped.color_space!r}.")

    w_r, w_g, w_b = BT601_WEIGHTS
    luminance = w_r * rgb[:, :, 0] + w_g * rgb[:, :, 1] + w_b * rgb[:, :, 2]
    gray_u8 = round_clip_uint8(luminance)

    return PreprocessingImage(
        data=gray_u8,
        mode=ImageMode.GRAY,
        color_space="GRAY",
        polarity=None,
        source_file_name=wrapped.source_file_name,
        source_sha256=wrapped.source_sha256,
        page_index=wrapped.page_index,
        warnings=wrapped.warnings,
    )
