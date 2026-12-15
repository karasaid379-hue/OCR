"""RTL feature ordering, unmirrored geometry, and logical Unicode verification for Phase P11 Arabic HTR."""

from __future__ import annotations

import numpy as np
import torch

from src.datasets.augmentation import TrainingAugmentor
from src.model import (
    DEFAULT_MODELS_DIR,
    CharacterSet,
    CRNNModelConfig,
    CRNNRecognizer,
    LineBatchItem,
    collate_line_batch,
    normalize_line_image,
)
from src.unicode_text.arabic_unicode import (
    audit_arabic_combining_sequences,
    build_historical_arabic_search_variants,
)


def test_p11_ar_htr_preserves_image_orientation_and_logical_unicode_order() -> None:
    charset = CharacterSet.for_profile("ar_handwritten")
    assert charset.reading_direction == "rtl"
    assert charset.vocab_size == 90

    # Mixed Arabic HTR line: harakat, hamza variants, Maghrebi ڢ/ڧ, dotless ٮ/ٯ/ں, ھ, digits & punctuation.
    sample_text = "ڢَصْلٌ (١٢٨٥ / 1868) «رَحْمٰنُ»: ٮ ٯ ں ھ اهـ."
    audit = audit_arabic_combining_sequences(sample_text)
    assert audit.is_nfc is True
    assert audit.issues == ()

    encoded = charset.encode(sample_text, profile_id="ar_handwritten", reject_special_tokens=True)
    decoded = charset.decode_indices(encoded, reject_blank=True)
    assert decoded == sample_text

    # Physical LEFT ink bar must remain on the LEFT after normalization (never flipped).
    asym = np.full((32, 240), 255, dtype=np.uint8)
    asym[:, 8:32] = 0
    norm = normalize_line_image(asym, target_height=64, in_channels=1)
    assert float(norm.tensor[:, :, 16:64].mean()) < float(norm.tensor[:, :, -64:].mean())

    # CRNN forward pass reverses CNN width sequence for RTL without flipping the image.
    cfg = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", charset
    )
    model = CRNNRecognizer(cfg)
    model.eval()
    batch = collate_line_batch(
        [LineBatchItem(image=asym, text_raw=sample_text, line_id="l1", profile_id="ar_handwritten")],
        config=cfg,
        charset=charset,
    )
    with torch.no_grad():
        out = model(batch.images, image_widths=batch.image_widths, profile_id="ar_handwritten")
    assert out.reading_direction == "rtl"
    assert out.log_probs_time_major.shape[2] == charset.num_classes == 91


def test_p11_htr_augmentations_forbid_flips_and_search_variants_never_overwrite_raw() -> None:
    for policy_id in ("rtl_arabic_script_handwritten_v1", "rtl_arabic_script_handwritten_v2"):
        aug = TrainingAugmentor.from_policy_id(policy_id)
        assert aug.config.allow_horizontal_flip is False
        assert aug.config.allow_vertical_flip is False

        # Verify asymmetric dot-like marker stays on the left side after augmentation
        img = np.full((48, 160), 255, dtype=np.uint8)
        img[16:32, 12:28] = 0
        out = aug.augment_line(img, split_name="train", profile_id="ar_handwritten", seed=42)
        assert float(out.image[:, :50].mean()) < float(out.image[:, -50:].mean())

    raw = "ڢِي كِتَابِ أَحْمَدَ ٮ ة ى"
    forms = build_historical_arabic_search_variants(raw)
    assert forms.text_raw == raw
    assert forms.text_normalized == raw
    assert "ڢ" not in forms.text_search_historical_folded
    assert "ٮ" in forms.text_search_historical_folded  # 5-way ambiguous tooth is never guessed
    assert "ة" in forms.text_search_historical_folded
    assert "ى" in forms.text_search_historical_folded
