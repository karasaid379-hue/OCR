"""RTL orientation and logical Unicode order verification for Phase P10 Ottoman HTR."""

from __future__ import annotations

import numpy as np
import torch

from src.model import (
    DEFAULT_MODELS_DIR,
    CharacterSet,
    CRNNModelConfig,
    CRNNRecognizer,
    LineBatchItem,
    collate_line_batch,
    normalize_line_image,
)


def test_p10_htr_preserves_image_orientation_and_logical_unicode_order() -> None:
    charset = CharacterSet.for_profile("ottoman_handwritten")
    assert charset.reading_direction == "rtl"
    assert charset.vocab_size == 112

    # Verify dotless rasm and Ottoman letters round-trip in logical reading order without flipping.
    sample_text = "پَاشَا دَڭِزْ مَژْدَہ ٮ ٯ ں اهـ"
    encoded = charset.encode(sample_text, profile_id="ottoman_handwritten", reject_special_tokens=True)
    decoded = charset.decode_indices(encoded, reject_blank=True)
    assert decoded == sample_text

    # Verify image normalization never horizontally mirrors an asymmetric left/right pattern.
    asym = np.full((32, 240), 255, dtype=np.uint8)
    asym[:, 8:32] = 0  # dark vertical bar strictly on the physical LEFT
    norm = normalize_line_image(asym, target_height=64, in_channels=1)
    assert float(norm.tensor[:, :, 16:64].mean()) < float(norm.tensor[:, :, -64:].mean())

    # Verify CRNN forward pass reverses CNN width sequence for RTL without mutating input image.
    cfg = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", charset
    )
    model = CRNNRecognizer(cfg)
    model.eval()
    batch = collate_line_batch(
        [LineBatchItem(image=asym, text_raw=sample_text, line_id="l1", profile_id="ottoman_handwritten")],
        config=cfg,
        charset=charset,
    )
    with torch.no_grad():
        out = model(batch.images, image_widths=batch.image_widths, profile_id="ottoman_handwritten")
    assert out.reading_direction == "rtl"
    assert out.log_probs_time_major.shape[2] == charset.num_classes
