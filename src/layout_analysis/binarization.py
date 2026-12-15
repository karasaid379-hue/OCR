"""Binarization input policy and optional working-frame deskew preparation for Phase P03."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from src.image_processing.deskew import estimate_skew_angle, rotate_image
from src.image_processing.grayscale import rgb_to_grayscale
from src.image_processing.models import (
    AdaptiveMethod,
    BinaryPolarity,
    BorderMode,
    ImageMode,
    InterpolationMode,
    PreprocessingImage,
    coerce_preprocessing_image,
)
from src.image_processing.thresholding import (
    adaptive_threshold,
    threshold_global,
    threshold_otsu,
)
from src.layout_analysis.exceptions import InvalidLayoutInputError
from src.layout_analysis.models import (
    BinarizationPolicyMode,
    BinarizationProvenance,
    CoordinateFrame,
    CropSourcePolicy,
    LayoutConfig,
)
from src.layout_analysis.transforms import PageCoordinateTransform

if TYPE_CHECKING:
    from src.ingestion.models import IngestedPage


@dataclass(frozen=True)
class SegmentationWorkspace:
    """Prepared immutable images, foreground mask, and coordinate transform for layout analysis."""

    original_image: PreprocessingImage
    working_image: PreprocessingImage
    segmentation_mask: PreprocessingImage
    crop_source_image: PreprocessingImage
    fg_mask: np.ndarray
    coordinate_transform: PageCoordinateTransform
    binarization_provenance: BinarizationProvenance
    deskew_applied: bool
    detected_skew_deg: float
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        arr = np.array(self.fg_mask, dtype=bool, copy=True, order="C")
        arr.setflags(write=False)
        object.__setattr__(self, "fg_mask", arr)


def _coerce_input_to_preprocessing_image(
    input_data: IngestedPage | PreprocessingImage | np.ndarray,
    *,
    input_mode: ImageMode | None = None,
    polarity: BinaryPolarity | None = None,
) -> PreprocessingImage:
    """Convert supported P01/P02/NumPy inputs into an immutable ``PreprocessingImage``."""
    from src.ingestion.models import IngestedPage

    if isinstance(input_data, IngestedPage):
        return PreprocessingImage.from_ingested_page(input_data)
    if isinstance(input_data, PreprocessingImage):
        return input_data
    if isinstance(input_data, np.ndarray):
        try:
            return coerce_preprocessing_image(input_data, mode=input_mode, polarity=polarity)
        except Exception as exc:
            raise InvalidLayoutInputError(f"Invalid input image array: {exc}") from exc
    raise InvalidLayoutInputError(
        f"Expected IngestedPage, PreprocessingImage, or numpy.ndarray; got {type(input_data).__name__}."
    )


def prepare_segmentation_workspace(
    input_data: IngestedPage | PreprocessingImage | np.ndarray,
    config: LayoutConfig,
    *,
    input_mode: ImageMode | None = None,
    original_page_override: IngestedPage | PreprocessingImage | np.ndarray | None = None,
) -> SegmentationWorkspace:
    """Normalize input page, optionally deskew working frame, and build traced foreground mask."""
    working_base = _coerce_input_to_preprocessing_image(
        input_data,
        input_mode=input_mode,
        polarity=config.polarity if input_mode == ImageMode.BINARY else None,
    )

    if original_page_override is not None:
        original_image = _coerce_input_to_preprocessing_image(original_page_override)
        if original_image.shape[:2] != working_base.shape[:2]:
            raise InvalidLayoutInputError(
                f"original_page_override spatial dimensions {original_image.shape[:2]} "
                f"do not match input_data dimensions {working_base.shape[:2]}."
            )
    else:
        original_image = working_base

    warnings: list[str] = list(original_image.warnings)
    deskew_applied = False
    detected_skew_deg = 0.0

    effective_polarity = (
        working_base.polarity if working_base.mode == ImageMode.BINARY and working_base.polarity is not None else config.polarity
    )

    if config.enable_deskew:
        skew_est = estimate_skew_angle(
            working_base,
            min_angle_deg=-config.max_deskew_angle_deg,
            max_angle_deg=config.max_deskew_angle_deg,
            angle_step_deg=config.deskew_step_deg,
            polarity=effective_polarity,
        )
        detected_skew_deg = float(skew_est.skew_angle_deg)
        if not skew_est.is_degenerate and abs(skew_est.correction_angle_deg) >= config.min_deskew_angle_deg:
            interp = (
                InterpolationMode.NEAREST
                if working_base.mode == ImageMode.BINARY
                else InterpolationMode.BILINEAR
            )
            working_image = rotate_image(
                working_base,
                skew_est.correction_angle_deg,
                interpolation=interp,
                border_mode=BorderMode.CONSTANT,
            )
            coord_transform = PageCoordinateTransform.from_deskew_rotation(
                width=original_image.width,
                height=original_image.height,
                rotation_deg=skew_est.correction_angle_deg,
            )
            deskew_applied = True
        else:
            working_image = working_base
            coord_transform = PageCoordinateTransform.identity(
                width=original_image.width,
                height=original_image.height,
            )
    else:
        working_image = working_base
        coord_transform = PageCoordinateTransform.identity(
            width=original_image.width,
            height=original_image.height,
        )

    policy_used: Literal["provided_binary", "internal_otsu", "internal_adaptive", "internal_global"]
    threshold_value: int | None = None

    if working_image.mode == ImageMode.BINARY:
        segmentation_mask = working_image
        policy_used = "provided_binary"
        effective_polarity = working_image.polarity or config.polarity
    else:
        gray_img = (
            rgb_to_grayscale(working_image)
            if working_image.mode == ImageMode.COLOR
            else working_image
        )
        if config.binarization_policy in (BinarizationPolicyMode.AUTO, BinarizationPolicyMode.OTSU):
            otsu_res = threshold_otsu(gray_img, polarity=config.polarity)
            segmentation_mask = otsu_res.image
            policy_used = "internal_otsu"
            threshold_value = int(otsu_res.threshold)
            effective_polarity = config.polarity
            # In AUTO mode on dark-ink pages, recover faint/thin small characters missed by global Otsu
            # (e.g. colored/gray small text or fine diacritics alongside dark graphic headers).
            if (
                config.binarization_policy == BinarizationPolicyMode.AUTO
                and config.polarity == BinaryPolarity.DARK_INK_ON_LIGHT
                and not otsu_res.was_constant
            ):
                local_img = adaptive_threshold(
                    gray_img,
                    block_size=35,
                    c_offset=55.0,
                    method=AdaptiveMethod.MEAN,
                    polarity=config.polarity,
                )
                local_fg = local_img.data == 0
                local_ratio = float(np.count_nonzero(local_fg)) / float(max(1, local_fg.size))
                if 0.0 < local_ratio <= 0.25:
                    otsu_fg = segmentation_mask.data == 0
                    merged_fg = otsu_fg | local_fg
                    merged_bin = np.where(merged_fg, 0, 255).astype(np.uint8)
                    segmentation_mask = PreprocessingImage(
                        data=merged_bin,
                        mode=ImageMode.BINARY,
                        color_space="BINARY",
                        polarity=config.polarity,
                        source_file_name=otsu_res.image.source_file_name,
                        source_sha256=otsu_res.image.source_sha256,
                        page_index=otsu_res.image.page_index,
                        warnings=otsu_res.image.warnings,
                    )
        elif config.binarization_policy == BinarizationPolicyMode.ADAPTIVE:
            segmentation_mask = adaptive_threshold(
                gray_img,
                block_size=config.adaptive_block_size,
                c_offset=config.adaptive_c_offset,
                method=AdaptiveMethod.MEAN,
                polarity=config.polarity,
            )
            policy_used = "internal_adaptive"
            effective_polarity = config.polarity
        elif config.binarization_policy == BinarizationPolicyMode.GLOBAL:
            segmentation_mask = threshold_global(
                gray_img,
                threshold=config.global_threshold,
                polarity=config.polarity,
            )
            policy_used = "internal_global"
            threshold_value = int(config.global_threshold)
            effective_polarity = config.polarity
        else:  # pragma: no cover
            raise InvalidLayoutInputError(
                f"Unsupported binarization_policy: {config.binarization_policy!r}."
            )

    if effective_polarity == BinaryPolarity.DARK_INK_ON_LIGHT:
        fg_mask = segmentation_mask.data == 0
    else:
        fg_mask = segmentation_mask.data == 255

    ink_ratio = float(np.count_nonzero(fg_mask)) / float(fg_mask.size)
    if config.crop_source_policy == CropSourcePolicy.WORKING_CONTINUOUS:
        crop_source_image = working_image
    else:
        crop_source_image = segmentation_mask

    provenance = BinarizationProvenance(
        input_mode=working_base.mode.value,
        input_color_space=working_base.color_space,
        policy_used=policy_used,
        threshold_value=threshold_value,
        polarity=effective_polarity.value,
        ink_ratio=ink_ratio,
        crop_source_policy=config.crop_source_policy.value,
        crop_image_mode=crop_source_image.mode.value,
    )

    if ink_ratio == 0.0:
        warnings.append("empty_or_blank_page_no_foreground_ink")
    elif ink_ratio > 0.85:
        warnings.append("very_dense_foreground_ink_ratio")

    # Preserve working frame strictly matching deskew status.
    if not deskew_applied and coord_transform.working_frame != CoordinateFrame.ORIGINAL_PAGE:
        coord_transform = PageCoordinateTransform.identity(
            width=original_image.width,
            height=original_image.height,
        )

    return SegmentationWorkspace(
        original_image=original_image,
        working_image=working_image,
        segmentation_mask=segmentation_mask,
        crop_source_image=crop_source_image,
        fg_mask=fg_mask,
        coordinate_transform=coord_transform,
        binarization_provenance=provenance,
        deskew_applied=deskew_applied,
        detected_skew_deg=detected_skew_deg,
        warnings=tuple(dict.fromkeys(warnings)),
    )
