"""Unit tests for Phase P10 handwriting augmentation v2, determinism, and dot preservation."""

from __future__ import annotations

import numpy as np
import pytest

from src.datasets.augmentation import (
    DEFAULT_AUGMENTATION_DIR,
    AugmentationConfig,
    TrainingAugmentor,
    apply_slant_shear,
    apply_small_elastic_displacement,
    apply_stroke_width_variation,
)
from src.datasets.exceptions import AugmentationPolicyError
from src.layout_analysis.connected_components import extract_connected_components


def _make_synthetic_dotted_arabic_line() -> np.ndarray:
    """Create a 64x240 uint8 line with letter stems plus 6 clear small diacritic dots."""
    img = np.full((64, 240), 255, dtype=np.uint8)
    # Main stroke bodies
    img[28:38, 25:75] = 20
    img[20:38, 55:61] = 20
    img[28:38, 100:155] = 20
    img[28:38, 175:215] = 20
    # 6 distinct 3x3 dots (nuqta) placed above/below baseline
    for cy, cx in ((15, 35), (15, 42), (46, 120), (14, 130), (14, 138), (47, 195)):
        img[cy - 1 : cy + 2, cx - 1 : cx + 2] = 15
    return img


def test_p10_v1_and_v2_augmentation_configs_load_and_reject_flips() -> None:
    v1 = AugmentationConfig.from_json_file(
        DEFAULT_AUGMENTATION_DIR / "rtl_arabic_script_handwritten_v1.json"
    )
    assert v1.slant_shear["enabled"] is False
    assert v1.stroke_width["enabled"] is False
    assert v1.small_elastic["enabled"] is False

    v2 = AugmentationConfig.from_json_file(
        DEFAULT_AUGMENTATION_DIR / "rtl_arabic_script_handwritten_v2.json"
    )
    assert v2.allow_horizontal_flip is False
    assert v2.allow_vertical_flip is False
    assert v2.slant_shear["enabled"] is True
    assert v2.stroke_width["enabled"] is True
    assert v2.small_elastic["enabled"] is True

    with pytest.raises(AugmentationPolicyError, match="horizontal"):
        AugmentationConfig(
            policy_id="bad",
            allowed_splits=("train",),
            allow_horizontal_flip=True,
            allow_vertical_flip=False,
            fill_value=255,
            small_rotation={"enabled": False},
            contrast_brightness={"enabled": False},
            mild_gaussian_blur={"enabled": False},
            scan_noise={"enabled": False},
            subtle_perspective={"enabled": False},
        )


def test_p10_augmentation_v2_determinism_and_train_only_guard() -> None:
    aug = TrainingAugmentor.from_policy_id("rtl_arabic_script_handwritten_v2")
    img = _make_synthetic_dotted_arabic_line()

    r1 = aug.augment_line(img, split_name="train", profile_id="ottoman_handwritten", seed=123)
    r2 = aug.augment_line(img, split_name="train", profile_id="ottoman_handwritten", seed=123)
    assert np.array_equal(r1.image, r2.image)
    assert r1.applied_transforms == r2.applied_transforms

    for forbidden in ("val", "test"):
        with pytest.raises(AugmentationPolicyError, match="forbidden"):
            aug.augment_line(img, split_name=forbidden, profile_id="ottoman_handwritten", seed=123)


def test_p10_handwriting_transforms_bounds_and_dot_preservation() -> None:
    img = _make_synthetic_dotted_arabic_line()
    with pytest.raises(AugmentationPolicyError):
        apply_slant_shear(img, 0.30)
    with pytest.raises(AugmentationPolicyError):
        apply_stroke_width_variation(img, mode="thin", strength=0.80)
    with pytest.raises(AugmentationPolicyError):
        apply_small_elastic_displacement(
            img, max_displacement_px=5.0, smoothing_sigma=4.0, rng=np.random.default_rng(1)
        )

    # Check dot preservation across 100 seeded trials with v2 handwriting transforms.
    aug = TrainingAugmentor.from_policy_id("rtl_arabic_script_handwritten_v2")
    _, orig_comps = extract_connected_components(img < 140)
    orig_count = len(orig_comps)
    preserved = 0
    for s in range(100):
        out = aug.augment_line(img, split_name="train", profile_id="ottoman_handwritten", seed=s).image
        _, comps = extract_connected_components(out < 170)
        if len(comps) >= orig_count:
            preserved += 1
    assert preserved >= 99, f"Expected >=99/100 trials to preserve all dots/stems; got {preserved}/100."
