"""Algorithm 8: Polarity-aware morphological erosion, dilation, opening, and closing."""

from __future__ import annotations

from typing import Literal

import numpy as np

from src.image_processing.exceptions import InvalidParameterError
from src.image_processing.models import (
    BinaryPolarity,
    BorderMode,
    ImageMode,
    PreprocessingImage,
    StructuringElementShape,
    pad_image_2d,
    validate_odd_kernel_size,
    validate_uint8_2d,
    validate_uint8_scalar,
)

_MORPH_BORDER_MODES = frozenset(
    {BorderMode.IDENTITY, BorderMode.REFLECT, BorderMode.REPLICATE, BorderMode.CONSTANT}
)


def _resolve_kernel_dims(kernel_size: int | tuple[int, int]) -> tuple[int, int]:
    """Validate scalar or ``(kh, kw)`` odd structuring-element dimensions."""
    if isinstance(kernel_size, tuple):
        if len(kernel_size) != 2:
            raise InvalidParameterError(
                f"kernel_size tuple must have length 2; got {kernel_size!r}."
            )
        kh = validate_odd_kernel_size("kernel_size[0]", kernel_size[0], min_size=1)
        kw = validate_odd_kernel_size("kernel_size[1]", kernel_size[1], min_size=1)
        if kh == 1 and kw == 1:
            raise InvalidParameterError(
                "kernel_size (1, 1) is a no-op; at least one dimension must be >= 3."
            )
        return kh, kw
    k = validate_odd_kernel_size("kernel_size", kernel_size, min_size=3)
    return k, k


def make_structuring_element(
    shape: StructuringElementShape = StructuringElementShape.RECTANGLE,
    kernel_size: int | tuple[int, int] = 3,
) -> np.ndarray:
    """Build a binary ``{0, 1}`` uint8 structuring element of shape ``(kh, kw)``."""
    if not isinstance(shape, StructuringElementShape):
        raise InvalidParameterError(
            f"shape must be a StructuringElementShape; got {shape!r}."
        )
    kh, kw = _resolve_kernel_dims(kernel_size)
    ry, rx = kh // 2, kw // 2

    if shape == StructuringElementShape.RECTANGLE:
        se = np.ones((kh, kw), dtype=np.uint8)
    elif shape == StructuringElementShape.CROSS:
        se = np.zeros((kh, kw), dtype=np.uint8)
        se[ry, :] = 1
        se[:, rx] = 1
    elif shape == StructuringElementShape.ELLIPSE:
        yy, xx = np.meshgrid(
            np.arange(-ry, ry + 1, dtype=np.float64),
            np.arange(-rx, rx + 1, dtype=np.float64),
            indexing="ij",
        )
        norm_y = float(ry) if ry > 0 else 0.5
        norm_x = float(rx) if rx > 0 else 0.5
        mask = (yy / norm_y) ** 2 + (xx / norm_x) ** 2 <= 1.0 + 1e-12
        se = mask.astype(np.uint8)
    else:  # pragma: no cover
        raise InvalidParameterError(f"Unsupported structuring element shape: {shape!r}.")

    se.setflags(write=False)
    return se


def validate_structuring_element(structuring_element: np.ndarray) -> np.ndarray:
    """Validate a custom 2D binary ``{0, 1}`` structuring element with odd dimensions."""
    if not isinstance(structuring_element, np.ndarray):
        raise InvalidParameterError(
            f"structuring_element must be a numpy.ndarray; got {type(structuring_element).__name__}."
        )
    if structuring_element.ndim != 2:
        raise InvalidParameterError(
            f"structuring_element must be 2D; got ndim={structuring_element.ndim}."
        )
    kh, kw = structuring_element.shape
    if kh <= 0 or kw <= 0 or kh % 2 == 0 or kw % 2 == 0:
        raise InvalidParameterError(
            f"structuring_element must have positive odd dimensions; got {structuring_element.shape}."
        )
    if structuring_element.dtype == np.bool_:
        se_u8 = structuring_element.astype(np.uint8)
    elif np.issubdtype(structuring_element.dtype, np.integer):
        if not bool(np.all((structuring_element == 0) | (structuring_element == 1))):
            raise InvalidParameterError(
                "structuring_element values must strictly belong to {0, 1}."
            )
        se_u8 = structuring_element.astype(np.uint8)
    else:
        raise InvalidParameterError(
            f"structuring_element must have bool or integer dtype; got {structuring_element.dtype}."
        )

    if int(np.count_nonzero(se_u8)) == 0:
        raise InvalidParameterError("structuring_element must contain at least one active (1) element.")
    return se_u8


def _resolve_se_and_polarity(
    wrapped: PreprocessingImage,
    structuring_element: np.ndarray | None,
    shape: StructuringElementShape,
    kernel_size: int | tuple[int, int],
    polarity: BinaryPolarity | None,
    border_mode: BorderMode,
    fill_value: int,
) -> tuple[np.ndarray, BinaryPolarity, int]:
    """Validate structuring element, ink polarity, and boundary policy."""
    if structuring_element is not None:
        se = validate_structuring_element(structuring_element)
    else:
        se = make_structuring_element(shape=shape, kernel_size=kernel_size)

    if wrapped.mode == ImageMode.BINARY:
        assert wrapped.polarity is not None
        if polarity is not None and polarity != wrapped.polarity:
            raise InvalidParameterError(
                f"Provided polarity ({polarity.value}) conflicts with BINARY image polarity "
                f"({wrapped.polarity.value})."
            )
        resolved_polarity = wrapped.polarity
    else:
        if polarity is None:
            resolved_polarity = BinaryPolarity.DARK_INK_ON_LIGHT
        elif not isinstance(polarity, BinaryPolarity):
            raise InvalidParameterError(f"Invalid polarity: {polarity!r}.")
        else:
            resolved_polarity = polarity

    if not isinstance(border_mode, BorderMode) or border_mode not in _MORPH_BORDER_MODES:
        raise InvalidParameterError(
            f"border_mode must be IDENTITY, REFLECT, REPLICATE, or CONSTANT; got {border_mode!r}."
        )
    fv = validate_uint8_scalar("fill_value", fill_value)
    return se, resolved_polarity, fv


def _morph_extreme(
    arr: np.ndarray,
    se: np.ndarray,
    *,
    extreme: Literal["min", "max"],
    border_mode: BorderMode,
    fill_value: int,
) -> np.ndarray:
    """Compute exact morphological neighborhood min or max over active structuring-element offsets."""
    kh, kw = se.shape
    pad_y, pad_x = kh // 2, kw // 2

    if border_mode == BorderMode.IDENTITY:
        identity_fill = 255 if extreme == "min" else 0
        padded = pad_image_2d(
            arr, pad_y, pad_x, border_mode=BorderMode.CONSTANT, fill_value=identity_fill
        )
    else:
        padded = pad_image_2d(
            arr, pad_y, pad_x, border_mode=border_mode, fill_value=fill_value
        )

    height, width = arr.shape
    active_y, active_x = np.nonzero(se)
    first_y, first_x = int(active_y[0]), int(active_x[0])
    out = padded[first_y : first_y + height, first_x : first_x + width].copy()

    op = np.minimum if extreme == "min" else np.maximum
    for idx in range(1, active_y.size):
        oy = int(active_y[idx])
        ox = int(active_x[idx])
        op(out, padded[oy : oy + height, ox : ox + width], out=out)

    return out


def _wrap_morph_output(arr: np.ndarray, source: PreprocessingImage) -> PreprocessingImage:
    """Preserve original GRAY or BINARY mode and provenance after morphology."""
    return PreprocessingImage(
        data=arr,
        mode=source.mode,
        color_space=source.color_space,
        polarity=source.polarity,
        source_file_name=source.source_file_name,
        source_sha256=source.source_sha256,
        page_index=source.page_index,
        warnings=source.warnings,
    )


def erode(
    image: np.ndarray | PreprocessingImage,
    structuring_element: np.ndarray | None = None,
    *,
    shape: StructuringElementShape = StructuringElementShape.RECTANGLE,
    kernel_size: int | tuple[int, int] = 3,
    polarity: BinaryPolarity | None = None,
    border_mode: BorderMode = BorderMode.IDENTITY,
    fill_value: int = 255,
) -> PreprocessingImage:
    """Erode (shrink) foreground ink strokes relative to the image ink polarity.

    Under ``DARK_INK_ON_LIGHT`` (ink=0, paper=255), erosion corresponds to taking the
    neighborhood **maximum** so a pixel remains ink only when the full structuring
    element fits inside dark ink. Under ``LIGHT_FOREGROUND_ON_DARK``, it takes the
    neighborhood **minimum**.
    """
    arr, wrapped = validate_uint8_2d(image, allow_binary=True, context="erode")
    se, resolved_pol, fv = _resolve_se_and_polarity(
        wrapped, structuring_element, shape, kernel_size, polarity, border_mode, fill_value
    )
    extreme: Literal["min", "max"] = (
        "max" if resolved_pol == BinaryPolarity.DARK_INK_ON_LIGHT else "min"
    )
    result = _morph_extreme(arr, se, extreme=extreme, border_mode=border_mode, fill_value=fv)
    return _wrap_morph_output(result, wrapped)


def dilate(
    image: np.ndarray | PreprocessingImage,
    structuring_element: np.ndarray | None = None,
    *,
    shape: StructuringElementShape = StructuringElementShape.RECTANGLE,
    kernel_size: int | tuple[int, int] = 3,
    polarity: BinaryPolarity | None = None,
    border_mode: BorderMode = BorderMode.IDENTITY,
    fill_value: int = 255,
) -> PreprocessingImage:
    """Dilate (expand) foreground ink strokes relative to the image ink polarity.

    Under ``DARK_INK_ON_LIGHT`` (ink=0, paper=255), dilation corresponds to taking the
    neighborhood **minimum** so any touching ink pixel expands dark strokes.
    """
    arr, wrapped = validate_uint8_2d(image, allow_binary=True, context="dilate")
    se, resolved_pol, fv = _resolve_se_and_polarity(
        wrapped, structuring_element, shape, kernel_size, polarity, border_mode, fill_value
    )
    extreme: Literal["min", "max"] = (
        "min" if resolved_pol == BinaryPolarity.DARK_INK_ON_LIGHT else "max"
    )
    result = _morph_extreme(arr, se, extreme=extreme, border_mode=border_mode, fill_value=fv)
    return _wrap_morph_output(result, wrapped)


def opening(
    image: np.ndarray | PreprocessingImage,
    structuring_element: np.ndarray | None = None,
    *,
    shape: StructuringElementShape = StructuringElementShape.RECTANGLE,
    kernel_size: int | tuple[int, int] = 3,
    polarity: BinaryPolarity | None = None,
    border_mode: BorderMode = BorderMode.IDENTITY,
    fill_value: int = 255,
) -> PreprocessingImage:
    """Morphological opening (erosion followed by dilation) to remove small isolated ink specks.

    Caution: for Arabic and Ottoman text, opening with a kernel larger than a
    diacritic or ``nuqta`` dot will erase those dots.
    """
    eroded = erode(
        image,
        structuring_element=structuring_element,
        shape=shape,
        kernel_size=kernel_size,
        polarity=polarity,
        border_mode=border_mode,
        fill_value=fill_value,
    )
    return dilate(
        eroded,
        structuring_element=structuring_element,
        shape=shape,
        kernel_size=kernel_size,
        polarity=polarity,
        border_mode=border_mode,
        fill_value=fill_value,
    )


def closing(
    image: np.ndarray | PreprocessingImage,
    structuring_element: np.ndarray | None = None,
    *,
    shape: StructuringElementShape = StructuringElementShape.RECTANGLE,
    kernel_size: int | tuple[int, int] = 3,
    polarity: BinaryPolarity | None = None,
    border_mode: BorderMode = BorderMode.IDENTITY,
    fill_value: int = 255,
) -> PreprocessingImage:
    """Morphological closing (dilation followed by erosion) to bridge tiny breaks in ink strokes.

    Caution: overly large structuring elements can close small letter loops or merge
    adjacent dots into connected stems.
    """
    dilated = dilate(
        image,
        structuring_element=structuring_element,
        shape=shape,
        kernel_size=kernel_size,
        polarity=polarity,
        border_mode=border_mode,
        fill_value=fill_value,
    )
    return erode(
        dilated,
        structuring_element=structuring_element,
        shape=shape,
        kernel_size=kernel_size,
        polarity=polarity,
        border_mode=border_mode,
        fill_value=fill_value,
    )
