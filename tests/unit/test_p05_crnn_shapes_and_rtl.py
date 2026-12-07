"""Unit tests for CRNN tensor shapes, CPU/CUDA forward pass, padding invariance, and RTL order."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.model.charset import CharacterSet
from src.model.collate import LineBatchItem, collate_line_batch
from src.model.config import CRNNModelConfig, DEFAULT_MODELS_DIR
from src.model.crnn import CRNNRecognizer
from src.model.ctc import CTCLossWrapper
from src.model.decoding import GreedyCTCDecoder
from src.model.preprocessing import normalize_line_image
from src.model.sequence import BiLSTMEncoder, CTCLinearHead, apply_reading_direction


def test_normalize_line_image_preserves_aspect_ratio_and_never_mirrors() -> None:
    # Asymmetric image: dark vertical bar on the LEFT (cols 4..9), bright on the RIGHT.
    rgb = np.full((24, 96, 3), 255, dtype=np.uint8)
    rgb[:, 4:10, :] = [10, 20, 30]

    sample = normalize_line_image(rgb, target_height=64, in_channels=1)
    assert sample.tensor.shape == (1, 64, 256)
    assert sample.tensor.dtype == torch.float32
    assert sample.scaled_width == 256
    assert not sample.was_width_clamped

    # Left side must remain darker than right side (image orientation strictly preserved).
    left_mean = float(sample.tensor[0, :, :40].mean().item())
    right_mean = float(sample.tensor[0, :, -40:].mean().item())
    assert left_mean < right_mean


@pytest.mark.parametrize(
    ("template_name", "in_channels", "heights_and_widths"),
    [
        ("crnn_base_v1.json", 1, [(40, 20), (64, 65), (90, 180), (48, 240)]),
        ("crnn_base_v1.json", 3, [(50, 80), (64, 150)]),
        ("crnn_tiny_smoke_v1.json", 1, [(24, 24), (32, 65), (44, 160)]),
    ],
)
def test_crnn_tensor_shapes_across_image_sizes_and_widths(
    template_name: str,
    in_channels: int,
    heights_and_widths: list[tuple[int, int]],
) -> None:
    charset = CharacterSet.for_profile("tr_latin_print")
    config = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / template_name,
        charset,
        in_channels=in_channels,
        init_seed=7,
    )
    model = CRNNRecognizer(config).eval()

    items = [
        LineBatchItem(
            image=np.full((h, w, 3) if in_channels == 3 else (h, w), 220, dtype=np.uint8),
            line_id=f"s_{idx}",
            profile_id="tr_latin_print",
        )
        for idx, (h, w) in enumerate(heights_and_widths)
    ]
    batch = collate_line_batch(items, config=config, charset=charset)

    with torch.no_grad():
        out = model(batch.images, image_widths=batch.image_widths, profile_id="tr_latin_print")

    expected_t_max = int(batch.image_widths.max().item()) // 4
    assert out.logits.shape == (len(items), expected_t_max, charset.num_classes)
    assert out.log_probs_time_major.shape == (expected_t_max, len(items), charset.num_classes)
    assert torch.equal(out.output_lengths, batch.image_widths // 4)
    assert torch.isfinite(out.logits).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_crnn_forward_pass_on_cuda() -> None:
    charset = CharacterSet.for_profile("ar_modern_print")
    config = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_base_v1.json",
        charset,
        init_seed=11,
    )
    model = CRNNRecognizer(config).to("cuda").eval()
    items = [
        LineBatchItem(image=np.full((64, 160), 230, dtype=np.uint8), profile_id="ar_modern_print"),
        LineBatchItem(image=np.full((64, 96), 210, dtype=np.uint8), profile_id="ar_modern_print"),
    ]
    batch = collate_line_batch(items, config=config, charset=charset)

    with torch.no_grad():
        out = model(batch.images.to("cuda"), image_widths=batch.image_widths.to("cuda"))

    assert out.logits.device.type == "cuda"
    assert out.logits.shape == (2, 40, charset.num_classes)
    assert torch.isfinite(out.logits).all()


def test_rtl_direction_reversal_and_packed_batch_invariance() -> None:
    # Verify RTL reverses ONLY valid columns [0..T_i-1] and keeps padding [T_i..T_max-1] zeroed.
    seq = torch.zeros((2, 6, 2), dtype=torch.float32)
    seq[0, 0] = torch.tensor([1.0, 0.0])
    seq[0, 1] = torch.tensor([2.0, 0.0])
    seq[0, 2] = torch.tensor([3.0, 0.0])
    seq[0, 3:] = 999.0  # Sentinel padding that must NOT appear in valid RTL prefix!
    seq[1, :5, 0] = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
    lengths = torch.tensor([3, 5], dtype=torch.long)

    rtl_seq = apply_reading_direction(seq, lengths, "rtl")
    assert rtl_seq[0, :3, 0].tolist() == [3.0, 2.0, 1.0]
    assert rtl_seq[0, 3:, 0].tolist() == [0.0, 0.0, 0.0]
    assert rtl_seq[1, :5, 0].tolist() == [50.0, 40.0, 30.0, 20.0, 10.0]

    # Packed BiLSTM invariance: unpadded batch of 1 must match padded batch valid frames exactly.
    torch.manual_seed(99)
    encoder = BiLSTMEncoder(input_size=8, hidden_size=16, num_layers=2, dropout=0.0).eval()
    head = CTCLinearHead(input_size=32, num_classes=12).eval()

    x_short = torch.randn((1, 7, 8))
    x_padded = torch.full((2, 14, 8), 123.0)
    x_padded[0, :7] = x_short[0]
    x_padded[1, :14] = torch.randn((14, 8))

    with torch.no_grad():
        rtl_single = apply_reading_direction(x_short, torch.tensor([7]), "rtl")
        out_single = head(encoder(rtl_single, torch.tensor([7])))

        rtl_batch = apply_reading_direction(x_padded, torch.tensor([7, 14]), "rtl")
        out_batch = head(encoder(rtl_batch, torch.tensor([7, 14])))

    assert torch.allclose(out_single[0, :7], out_batch[0, :7], atol=1e-5)


def _draw_rtl_glyph_sequence(glyph_keys: str) -> np.ndarray:
    """Render an un-mirrored (32, 144) synthetic RTL line placing glyph_keys[0] on the RIGHT."""
    img = np.full((32, 144), 245, dtype=np.uint8)
    # Horizontally symmetric slots ordered right-to-left: 108..128 (right), 62..82 (middle), 16..36 (left).
    slots = [(108, 128), (62, 82), (16, 36)]
    for ch, (x0, x1) in zip(glyph_keys, slots):
        if ch == "ب":
            img[4:12, x0:x1] = 20
        elif ch == "ت":
            img[12:20, x0:x1] = 20
        elif ch == "ث":
            img[20:28, x0:x1] = 20
        else:
            raise ValueError(f"Unsupported glyph key: {ch!r}")
    return img


def test_synthetic_rtl_image_decodes_in_logical_order_without_mirroring() -> None:
    """Prove RTL feature-sequence reversal maps physical right->left glyphs to logical Unicode order."""
    ar_cs = CharacterSet.for_profile("ar_modern_print")
    config = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json",
        ar_cs,
        init_seed=123,
    )
    model = CRNNRecognizer(config)
    loss_fn = CTCLossWrapper()
    decoder = GreedyCTCDecoder(ar_cs)
    optimizer = torch.optim.Adam(model.parameters(), lr=8e-3)

    # Train on all 6 un-mirrored RTL permutations so the CNN+BiLSTM binds visual glyphs rather than time steps.
    train_texts = ("بتث", "بثت", "تبث", "تثب", "ثبت", "ثتب")
    batch = collate_line_batch(
        [
            LineBatchItem(
                image=_draw_rtl_glyph_sequence(txt),
                text_raw=txt,
                line_id=f"rtl_{i}",
                profile_id="ar_modern_print",
            )
            for i, txt in enumerate(train_texts)
        ],
        config=config,
        charset=ar_cs,
    )

    initial_loss = None
    final_loss = None
    model.train()
    for _ in range(160):
        optimizer.zero_grad(set_to_none=True)
        out = model(batch.images, image_widths=batch.image_widths, profile_id="ar_modern_print")
        loss = loss_fn(out, batch.targets_1d, target_lengths=batch.target_lengths)
        if initial_loss is None:
            initial_loss = float(loss.item())
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    assert initial_loss is not None and final_loss is not None
    assert final_loss < initial_loss * 0.15

    test_batch = collate_line_batch(
        [LineBatchItem(image=_draw_rtl_glyph_sequence("بتث"), profile_id="ar_modern_print")],
        config=config,
        charset=ar_cs,
    )
    model.eval()
    with torch.no_grad():
        rtl_out = model(
            test_batch.images, image_widths=test_batch.image_widths, profile_id="ar_modern_print"
        )
        decoded_rtl = decoder.decode_batch(rtl_out, profile_id="ar_modern_print")[0].text_raw

        # Compare against what happens if the same trained CNN features were NOT reversed (LTR order):
        feat_2d, out_lens = model.backbone(test_batch.images, image_widths=test_batch.image_widths)
        seq_phys = feat_2d.squeeze(2).permute(0, 2, 1)
        seq_no_rtl_rev = apply_reading_direction(seq_phys, out_lens, "ltr")
        logits_unreversed = model.classifier(model.sequence_encoder(seq_no_rtl_rev, out_lens))
        decoded_unreversed = decoder.decode_batch(
            logits_unreversed, input_lengths=out_lens, profile_id="ar_modern_print"
        )[0].text_raw

    assert decoded_rtl == "بتث"
    assert decoded_unreversed == "ثتب"
