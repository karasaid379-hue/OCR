"""Unit tests for Phase P05 CTC length checks, analytic loss, and greedy CTC decoding."""

from __future__ import annotations

import math

import pytest
import torch

from src.model.charset import CharacterSet
from src.model.ctc import (
    CTCLossWrapper,
    count_adjacent_repeats,
    required_ctc_time_steps,
    validate_ctc_lengths,
)
from src.model.decoding import GreedyCTCDecoder, collapse_ctc_sequence
from src.model.exceptions import CTCLengthError, ProfileMismatchError


def _make_one_hot_logits(
    sequence_ids: list[int],
    *,
    num_classes: int,
    high: float = 12.0,
    low: float = -12.0,
) -> torch.Tensor:
    """Create (1, T, C) deterministic logits peaking strongly at ``sequence_ids``."""
    t_steps = max(1, len(sequence_ids))
    logits = torch.full((1, t_steps, num_classes), low, dtype=torch.float32)
    for t, cls_idx in enumerate(sequence_ids):
        logits[0, t, cls_idx] = high
    return logits


def test_greedy_ctc_decoder_edge_cases_and_rtl_logical_order() -> None:
    tr_cs = CharacterSet.for_profile("tr_latin_print")
    tr_decoder = GreedyCTCDecoder(tr_cs)
    idx_a = tr_cs.char_to_index("a")
    idx_b = tr_cs.char_to_index("b")
    idx_sp = tr_cs.char_to_index(" ")

    # 1. Repeated characters separated by blank -> "aa"
    logits_sep = _make_one_hot_logits([idx_a, 0, idx_a], num_classes=tr_cs.num_classes)
    assert tr_decoder.decode_batch(logits_sep)[0].text_raw == "aa"

    # 2. Repeated characters WITHOUT blank -> "a"
    logits_dup = _make_one_hot_logits([idx_a, idx_a, idx_a], num_classes=tr_cs.num_classes)
    assert tr_decoder.decode_batch(logits_dup)[0].text_raw == "a"

    # 3. Blanks at start and end -> "ab"
    logits_pad_blanks = _make_one_hot_logits(
        [0, 0, idx_a, idx_a, idx_b, 0, 0], num_classes=tr_cs.num_classes
    )
    assert tr_decoder.decode_batch(logits_pad_blanks)[0].text_raw == "ab"

    # 4. All-blank and zero-length sequences -> ""
    logits_all_blank = _make_one_hot_logits([0, 0, 0, 0], num_classes=tr_cs.num_classes)
    assert tr_decoder.decode_batch(logits_all_blank)[0].text_raw == ""
    assert (
        tr_decoder.decode_batch(
            logits_sep, input_lengths=torch.tensor([0], dtype=torch.long)
        )[0].text_raw
        == ""
    )

    # Raw output must preserve double spaces without collapsing/normalizing.
    logits_raw_spaces = _make_one_hot_logits(
        [idx_a, idx_sp, 0, idx_sp, idx_b], num_classes=tr_cs.num_classes
    )
    assert tr_decoder.decode_batch(logits_raw_spaces)[0].text_raw == "a  b"

    # 5. RTL logical Unicode order, repeated Arabic letter with blank, harakat, and mixed digits/punct.
    ar_cs = CharacterSet.for_profile("ar_modern_print")
    ar_decoder = GreedyCTCDecoder(ar_cs)
    for sample in ("ممتاز", "كِتَابٌ", "سنة ١٤٤٥ هـ (2024)"):
        encoded = ar_cs.encode(sample, profile_id="ar_modern_print")
        # Insert CTC blank between every target token so adjacent duplicates survive.
        path: list[int] = [0]
        for tok in encoded:
            path.extend([tok, tok, 0])
        logits_rtl = _make_one_hot_logits(path, num_classes=ar_cs.num_classes)
        decoded = ar_decoder.decode_batch(logits_rtl, profile_id="ar_modern_print")[0]
        assert decoded.text_raw == sample
        assert decoded.token_indices == encoded
        assert decoded.reading_direction == "rtl"


def test_collapse_ctc_sequence_order_of_operations() -> None:
    assert collapse_ctc_sequence([]) == ()
    assert collapse_ctc_sequence([0, 0, 0]) == ()
    assert collapse_ctc_sequence([5, 5, 0, 5, 5, 3, 0, 3]) == (5, 5, 3, 3)


def test_ctc_loss_matches_analytic_manual_calculation() -> None:
    # 2 time steps, 2 classes {0: blank, 1: 'a'}, target y = [1].
    # Valid alignments of length 2 collapsing to [1] are: (0, 1), (1, 0), (1, 1).
    logits = torch.tensor([[[0.2, 0.8], [-0.5, 1.1]]], dtype=torch.float32)  # (1, 2, 2)
    probs = torch.softmax(logits[0], dim=-1)
    p_total = (
        float(probs[0, 0] * probs[1, 1])
        + float(probs[0, 1] * probs[1, 0])
        + float(probs[0, 1] * probs[1, 1])
    )
    expected_loss = -math.log(p_total)

    loss_fn = CTCLossWrapper()
    actual_loss = float(
        loss_fn(
            logits,
            targets_1d=torch.tensor([1], dtype=torch.long),
            input_lengths=torch.tensor([2], dtype=torch.long),
            target_lengths=torch.tensor([1], dtype=torch.long),
        ).item()
    )
    assert actual_loss == pytest.approx(expected_loss, abs=1e-6)


def test_ctc_length_guard_rejects_impossible_batches_and_blanks() -> None:
    assert count_adjacent_repeats([1, 1, 2, 2, 2]) == 3
    assert required_ctc_time_steps([4, 4]) == 3  # L=2, R=1 -> needs blank between the two 4s

    # Case 1: T < L
    with pytest.raises(CTCLengthError, match="T_min"):
        validate_ctc_lengths(
            input_lengths=torch.tensor([2]),
            targets_1d=torch.tensor([1, 2, 3]),
            target_lengths=torch.tensor([3]),
            num_classes=10,
        )

    # Case 2: L <= T < L + R (2 frames cannot spell "aa"!)
    with pytest.raises(CTCLengthError, match="adjacent_repeats R_i=1"):
        validate_ctc_lengths(
            input_lengths=torch.tensor([2]),
            targets_1d=torch.tensor([4, 4]),
            target_lengths=torch.tensor([2]),
            num_classes=10,
        )

    # Case 3: blank_index=0 in target
    with pytest.raises(CTCLengthError, match="CTC blank index"):
        validate_ctc_lengths(
            input_lengths=torch.tensor([5]),
            targets_1d=torch.tensor([1, 0, 2]),
            target_lengths=torch.tensor([3]),
            num_classes=10,
        )

    # Case 4: empty target
    with pytest.raises(CTCLengthError, match="empty target"):
        validate_ctc_lengths(
            input_lengths=torch.tensor([4]),
            targets_1d=torch.tensor([], dtype=torch.long),
            target_lengths=torch.tensor([0]),
            num_classes=10,
        )

    # Case 5: decoder profile mismatch
    ar_cs = CharacterSet.for_profile("ar_modern_print")
    ar_decoder = GreedyCTCDecoder(ar_cs)
    with pytest.raises(ProfileMismatchError):
        ar_decoder.decode_batch(
            torch.zeros((1, 4, ar_cs.num_classes)),
            profile_id="tr_latin_print",
        )
