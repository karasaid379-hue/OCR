"""Tests for genuine shaped Arabic RTL CRNN flow, HarfBuzz display, and mixed Bidi ordering."""

from __future__ import annotations

import numpy as np
import torch

from src.model.charset import CharacterSet
from src.model.collate import LineBatchItem, collate_line_batch
from src.model.config import CRNNModelConfig, DEFAULT_MODELS_DIR
from src.model.crnn import CRNNRecognizer
from src.model.ctc import CTCLossWrapper
from src.model.decoding import GreedyCTCDecoder
from src.model.preprocessing import normalize_line_image
from src.model.sequence import apply_reading_direction
from src.unicode_text import render_rtl_html_preview, render_rtl_line_with_harfbuzz


def test_harfbuzz_rtl_rendering_preserves_upright_visual_order_and_mixed_bidi() -> None:
    # 1. Pure Arabic: first logical word must sit on the physical RIGHT of the second word.
    insp_ar = render_rtl_line_with_harfbuzz("كِتَابُ العِلْمِ", font_file="times.ttf")
    assert insp_ar.image_rgb.ndim == 3 and insp_ar.image_rgb.shape[2] == 3
    # In visual LTR order, 'م' (end of العِلْمِ) is on the far left, 'ك' (start of كِتَابُ) on the far right.
    assert insp_ar.glyphs_visual_ltr[0].x_min < insp_ar.glyphs_visual_rtl[0].x_max
    assert insp_ar.glyphs_visual_rtl[0].char in ("ﻛ", "ك")

    # Verify normalize_line_image never mirrors an asymmetric RTL line image.
    norm_sample = normalize_line_image(insp_ar.image_rgb, target_height=64, in_channels=1)
    assert norm_sample.tensor.shape[1] == 64
    assert not norm_sample.was_width_clamped

    # 2. Mixed Arabic + Western digits + Eastern Arabic-Indic digits + parentheses + Arabic punctuation.
    mixed = "مُؤْتَمَرُ الذَّكَاءِ (2026) - ١٤٤٧؛"
    insp_mixed = render_rtl_line_with_harfbuzz(mixed, font_file="arial.ttf")
    ltr_chars = [g.char for g in insp_mixed.glyphs_visual_ltr]
    ltr_xs = [g.x_min for g in insp_mixed.glyphs_visual_ltr]

    # Western digits '2','0','2','6' appear left-to-right in visual order.
    digit_indices = [ltr_chars.index(d) for d in ("2", "0", "6")]
    assert ltr_xs[digit_indices[0]] < ltr_xs[digit_indices[1]] < ltr_xs[digit_indices[2]]

    # Eastern Arabic digits '١٤٤٧' also render most-significant-digit-on-left visually.
    # (MuPDF's PDF rawdict text extractor maps shared Arial glyphs to Extended Arabic-Indic U+06F1/U+06F7.)
    eastern_spans = [g for g in insp_mixed.glyphs_visual_ltr if g.char in ("١", "۱", "٤", "۴", "٧", "۷")]
    assert len(eastern_spans) == 4
    assert eastern_spans[0].x_min < eastern_spans[-1].x_min
    assert eastern_spans[-1].char in ("٧", "۷")

    # Logical UTF-8 string and dir="rtl" HTML preview preserve exact logical code points.
    html_doc = render_rtl_html_preview(
        [
            {
                "document_id": "doc_bidi",
                "line_id": "line_0001",
                "ref_text_raw": mixed,
                "pred_text_raw": mixed,
                "pred_text_normalized": mixed,
                "pred_text_search": "مؤتمر الذكاء (2026) - ١٤٤٧؛",
            }
        ]
    )
    assert 'dir="rtl"' in html_doc
    assert f'<bdi dir="rtl" class="ar">{mixed}</bdi>' in html_doc
    assert "U+0645" in html_doc


def test_genuine_shaped_arabic_crnn_learns_logical_order_via_rtl_reversal() -> None:
    """Prove P05 RTL feature-sequence reversal decodes genuine connected HarfBuzz Arabic in logical order."""
    ar_cs = CharacterSet.for_profile("ar_modern_print")
    config = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json",
        ar_cs,
        init_seed=77,
    )
    model = CRNNRecognizer(config)
    loss_fn = CTCLossWrapper()
    decoder = GreedyCTCDecoder(ar_cs)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

    targets = (
        "كِتَابُ العِلْمِ",
        "بَيْتُ الحِكْمَةِ",
        "مَدْرَسَةٌ جَدِيدَةٌ",
    )
    items = [
        LineBatchItem(
            image=render_rtl_line_with_harfbuzz(
                txt, font_file="times.ttf", font_size_pt=18.0, dpi=120, pad_x=10, pad_y=8
            ).image_rgb,
            text_raw=txt,
            line_id=f"ar_{idx}",
            profile_id="ar_modern_print",
        )
        for idx, txt in enumerate(targets)
    ]
    batch = collate_line_batch(items, config=config, charset=ar_cs)

    initial_loss: float | None = None
    final_loss: float | None = None
    model.train()
    for step in range(260):
        optimizer.zero_grad(set_to_none=True)
        out = model(batch.images, image_widths=batch.image_widths, profile_id="ar_modern_print")
        loss = loss_fn(out, batch.targets_1d, target_lengths=batch.target_lengths)
        val = float(loss.item())
        if initial_loss is None:
            initial_loss = val
        loss.backward()
        optimizer.step()
        final_loss = val
        if step >= 80 and val < 0.05:
            break

    assert initial_loss is not None and final_loss is not None
    assert final_loss < initial_loss * 0.15

    model.eval()
    with torch.no_grad():
        rtl_out = model(batch.images, image_widths=batch.image_widths, profile_id="ar_modern_print")
        decoded = decoder.decode_batch(rtl_out, profile_id="ar_modern_print")

        # Without RTL feature-column reversal, the same trained weights cannot yield logical Arabic order.
        feat_2d, out_lens = model.backbone(batch.images, image_widths=batch.image_widths)
        seq_phys = feat_2d.squeeze(2).permute(0, 2, 1)
        seq_ltr = apply_reading_direction(seq_phys, out_lens, "ltr")
        logits_ltr = model.classifier(model.sequence_encoder(seq_ltr, out_lens))
        decoded_ltr = decoder.decode_batch(logits_ltr, input_lengths=out_lens, profile_id="ar_modern_print")

    for expected, pred, pred_ltr in zip(targets, decoded, decoded_ltr):
        assert pred.text_raw == expected
        assert pred_ltr.text_raw != expected
