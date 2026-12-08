"""RTL HarfBuzz shaping, Ottoman joining classes, search folding, and logical-order CRNN convergence tests."""

from __future__ import annotations

import torch

from src.model.charset import CharacterSet
from src.model.collate import LineBatchItem, collate_line_batch
from src.model.config import CRNNModelConfig, DEFAULT_MODELS_DIR
from src.model.crnn import CRNNRecognizer
from src.model.ctc import CTCLossWrapper
from src.model.decoding import GreedyCTCDecoder
from src.model.sequence import apply_reading_direction
from src.unicode_text import (
    build_ottoman_search_variants,
    compute_arabic_joining_positions,
    fold_ottoman_variants_for_search,
    normalize_arabic_numerals_for_search,
    render_rtl_line_with_harfbuzz,
)


def test_ottoman_joining_positions_numerals_and_non_destructive_search_variants() -> None:
    # پاشا: پ(initial), ا(final), ش(initial), ا(final)
    assert compute_arabic_joining_positions("پاشا") == ("initial", "final", "initial", "final")
    # ژورنال: ژ is right-joining -> isolated before و, و is right-joining -> isolated, ر -> isolated, ن -> initial, ا -> final, ل -> isolated
    assert compute_arabic_joining_positions("ژورنال") == (
        "isolated",
        "isolated",
        "isolated",
        "initial",
        "final",
        "isolated",
    )
    # گوزلڭ: گ(initial) و(final) ز(isolated) ل(initial) ڭ(final)
    assert compute_arabic_joining_positions("گوزلڭ") == (
        "initial",
        "final",
        "isolated",
        "initial",
        "final",
    )
    # خزینۀ: خ(initial) ز(final) ی(initial) ن(medial) ۀ(final)
    assert compute_arabic_joining_positions("خزینۀ") == (
        "initial",
        "final",
        "initial",
        "medial",
        "final",
    )

    raw = "دَوْلَتِ عَلِيَّهٔ عُثْمَانِيَّه: کُتُبْخَانَہ و اولدِى، ١٣٢٦ / ۱۳۲۶ / 1908"
    forms = build_ottoman_search_variants(raw)
    assert forms.text_raw == raw
    assert forms.text_normalized == raw
    assert "ک" in forms.text_search_diacritic_insensitive
    assert "ك" in forms.text_search_ottoman_canonical_folded
    # Phonemic Ottoman letters are never collapsed by canonical search folding.
    assert fold_ottoman_variants_for_search("پاشا چشمه ژورنال گوزلڭ") == "پاشا چشمه ژورنال گوزلڭ"
    assert normalize_arabic_numerals_for_search("١٣٢٦ / ۱۳۲۶", target="western") == "1326 / 1326"


def test_genuine_shaped_ottoman_crnn_learns_logical_order_via_rtl_reversal() -> None:
    """Prove P05 RTL feature-sequence reversal decodes shaped HarfBuzz Ottoman lines in logical Unicode order."""
    ota_cs = CharacterSet.for_profile("ottoman_print")
    config = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json",
        ota_cs,
        init_seed=77,
    )
    model = CRNNRecognizer(config)
    loss_fn = CTCLossWrapper()
    decoder = GreedyCTCDecoder(ota_cs)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

    targets = (
        "پاشا چشمهسی",
        "دولتِ علیهٔ عثمانیه",
        "گوزلڭ مکتبی",
    )
    items = [
        LineBatchItem(
            image=render_rtl_line_with_harfbuzz(
                txt, font_file="times.ttf", font_size_pt=18.0, dpi=120, pad_x=10, pad_y=8
            ).image_rgb,
            text_raw=txt,
            line_id=f"ota_{idx}",
            profile_id="ottoman_print",
        )
        for idx, txt in enumerate(targets)
    ]
    batch = collate_line_batch(items, config=config, charset=ota_cs)

    initial_loss: float | None = None
    final_loss: float | None = None
    model.train()
    for step in range(280):
        optimizer.zero_grad(set_to_none=True)
        out = model(batch.images, image_widths=batch.image_widths, profile_id="ottoman_print")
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
        rtl_out = model(batch.images, image_widths=batch.image_widths, profile_id="ottoman_print")
        decoded = decoder.decode_batch(rtl_out, profile_id="ottoman_print")

        feat_2d, out_lens = model.backbone(batch.images, image_widths=batch.image_widths)
        seq_phys = feat_2d.squeeze(2).permute(0, 2, 1)
        seq_ltr = apply_reading_direction(seq_phys, out_lens, "ltr")
        logits_ltr = model.classifier(model.sequence_encoder(seq_ltr, out_lens))
        decoded_ltr = decoder.decode_batch(logits_ltr, input_lengths=out_lens, profile_id="ottoman_print")

    for expected, pred, pred_ltr in zip(targets, decoded, decoded_ltr):
        assert pred.text_raw == expected
        assert pred_ltr.text_raw != expected
        assert not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in pred.text_raw)
