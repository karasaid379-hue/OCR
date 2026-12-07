"""Objective image-level evaluation metrics for Phase P02 preprocessing benchmarks."""

from __future__ import annotations

from collections import deque
import math

import numpy as np

from src.image_processing.exceptions import InvalidImageError
from src.image_processing.models import (
    BinaryPolarity,
    ImageMode,
    PreprocessingImage,
    coerce_preprocessing_image,
)
from src.image_processing.thresholding import threshold_otsu


def _extract_2d_array(img: np.ndarray | PreprocessingImage) -> np.ndarray:
    wrapped = coerce_preprocessing_image(img)
    if wrapped.data.ndim != 2:
        raise InvalidImageError(
            f"Evaluation metric expects a 2D image; got shape={wrapped.shape}."
        )
    return wrapped.data


def compute_mae(
    image_a: np.ndarray | PreprocessingImage,
    image_b: np.ndarray | PreprocessingImage,
) -> float:
    """Compute Mean Absolute Error between two 2D images of identical shape."""
    arr_a = _extract_2d_array(image_a)
    arr_b = _extract_2d_array(image_b)
    if arr_a.shape != arr_b.shape:
        raise InvalidImageError(
            f"Image shape mismatch: {arr_a.shape} vs {arr_b.shape}."
        )
    return float(np.mean(np.abs(arr_a.astype(np.float64) - arr_b.astype(np.float64))))


def compute_psnr(
    reference_gray: np.ndarray | PreprocessingImage,
    candidate_gray: np.ndarray | PreprocessingImage,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two 2D ``uint8`` images."""
    ref = _extract_2d_array(reference_gray)
    cand = _extract_2d_array(candidate_gray)
    if ref.shape != cand.shape:
        raise InvalidImageError(
            f"Image shape mismatch: {ref.shape} vs {cand.shape}."
        )
    diff = ref.astype(np.float64) - cand.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def compute_binary_overlap(
    reference_binary: np.ndarray | PreprocessingImage,
    candidate_binary: np.ndarray | PreprocessingImage,
    *,
    polarity: BinaryPolarity = BinaryPolarity.DARK_INK_ON_LIGHT,
) -> dict[str, float]:
    """Compute foreground ink ``iou``, ``dice``, ``precision``, and ``recall``."""
    ref = _extract_2d_array(reference_binary)
    cand = _extract_2d_array(candidate_binary)
    if ref.shape != cand.shape:
        raise InvalidImageError(
            f"Image shape mismatch: {ref.shape} vs {cand.shape}."
        )
    ink_val = 0 if polarity == BinaryPolarity.DARK_INK_ON_LIGHT else 255
    ref_ink = ref == ink_val
    cand_ink = cand == ink_val

    tp = int(np.count_nonzero(ref_ink & cand_ink))
    fp = int(np.count_nonzero((~ref_ink) & cand_ink))
    fn = int(np.count_nonzero(ref_ink & (~cand_ink)))

    union = tp + fp + fn
    iou = 1.0 if union == 0 else float(tp / union)
    dice_denom = 2 * tp + fp + fn
    dice = 1.0 if dice_denom == 0 else float((2 * tp) / dice_denom)
    precision = 1.0 if (tp + fp) == 0 else float(tp / (tp + fp))
    recall = 1.0 if (tp + fn) == 0 else float(tp / (tp + fn))

    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
    }


def _label_boolean_components(mask: np.ndarray) -> np.ndarray:
    """Assign 1..K integer IDs to 4-connected True components in a boolean mask."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    next_id = 1
    for y in range(h):
        for x in range(w):
            if mask[y, x] and labels[y, x] == 0:
                queue = deque([(y, x)])
                labels[y, x] = next_id
                while queue:
                    cy, cx = queue.popleft()
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = next_id
                            queue.append((ny, nx))
                next_id += 1
    return labels


def compute_dot_survival_ratio(
    dot_mask: np.ndarray,
    candidate_binary: np.ndarray | PreprocessingImage,
    *,
    polarity: BinaryPolarity = BinaryPolarity.DARK_INK_ON_LIGHT,
) -> float:
    """Measure the fraction of labeled synthetic *nuqta*/*harakat* dot regions retaining ink."""
    cand = _extract_2d_array(candidate_binary)
    if dot_mask.shape != cand.shape:
        raise InvalidImageError(
            f"dot_mask shape {dot_mask.shape} does not match candidate shape {cand.shape}."
        )
    if dot_mask.dtype == np.bool_:
        labeled = _label_boolean_components(dot_mask)
    else:
        labeled = dot_mask

    dot_ids = [int(i) for i in np.unique(labeled) if i > 0]
    if not dot_ids:
        return 1.0

    ink_val = 0 if polarity == BinaryPolarity.DARK_INK_ON_LIGHT else 255
    cand_ink = cand == ink_val
    survived = 0
    for dot_id in dot_ids:
        if bool(np.any(cand_ink[labeled == dot_id])):
            survived += 1
    return float(survived / len(dot_ids))


def compute_projection_sharpness(
    image: np.ndarray | PreprocessingImage,
    *,
    polarity: BinaryPolarity = BinaryPolarity.DARK_INK_ON_LIGHT,
) -> float:
    """Compute horizontal ink projection-profile variance (higher means sharper line alignment)."""
    wrapped = coerce_preprocessing_image(image)
    if wrapped.mode == ImageMode.BINARY:
        assert wrapped.polarity is not None
        ink_val = 0 if wrapped.polarity == BinaryPolarity.DARK_INK_ON_LIGHT else 255
        ink_mask = wrapped.data == ink_val
    elif wrapped.mode == ImageMode.GRAY:
        otsu = threshold_otsu(wrapped, polarity=polarity)
        ink_val = 0 if polarity == BinaryPolarity.DARK_INK_ON_LIGHT else 255
        ink_mask = otsu.image.data == ink_val
    else:
        raise InvalidImageError(
            f"compute_projection_sharpness requires GRAY or BINARY image; got {wrapped.mode.value}."
        )
    row_sums = np.sum(ink_mask, axis=1, dtype=np.float64)
    return float(np.var(row_sums))
