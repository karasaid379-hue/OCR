"""CTC length validation and PyTorch CTCLoss wrapper for MIRAS OCR."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.charset import CTC_BLANK_INDEX
from src.model.crnn import CRNNForwardOutput
from src.model.exceptions import CTCLengthError


def count_adjacent_repeats(target_indices: Sequence[int]) -> int:
    """Count adjacent identical label pairs ``y[k] == y[k - 1]`` requiring a CTC blank between them."""
    repeats = 0
    for idx in range(1, len(target_indices)):
        if int(target_indices[idx]) == int(target_indices[idx - 1]):
            repeats += 1
    return repeats


def required_ctc_time_steps(target_indices: Sequence[int]) -> int:
    """Return the mathematical minimum CTC input length ``L + R`` for ``target_indices``."""
    if not target_indices:
        return 0
    return len(target_indices) + count_adjacent_repeats(target_indices)


def validate_ctc_lengths(
    *,
    input_lengths: torch.Tensor,
    targets_1d: torch.Tensor,
    target_lengths: torch.Tensor,
    num_classes: int,
    blank_index: int = CTC_BLANK_INDEX,
    max_time_steps: int | None = None,
) -> None:
    """Verify CTC invariants so impossible alignments fail fast with ``CTCLengthError``.

    Enforces:
    - Matching 1D batch shapes for ``input_lengths`` and ``target_lengths``.
    - Non-empty targets with ``sum(target_lengths) == targets_1d.numel()``.
    - No ``blank_index`` or out-of-range class indices inside ``targets_1d``.
    - For every sample ``i``: ``T_i >= L_i + R_i``, where ``R_i`` is the count of adjacent
      repeated characters (each pair requires at least one blank frame between them).
    """
    if input_lengths.ndim != 1 or target_lengths.ndim != 1:
        raise CTCLengthError(
            f"input_lengths and target_lengths must be 1D; got {tuple(input_lengths.shape)} "
            f"and {tuple(target_lengths.shape)}."
        )
    if input_lengths.shape[0] == 0 or input_lengths.shape != target_lengths.shape:
        raise CTCLengthError(
            f"Mismatched or empty batch lengths: input_lengths={tuple(input_lengths.shape)}, "
            f"target_lengths={tuple(target_lengths.shape)}."
        )
    if targets_1d.ndim != 1:
        raise CTCLengthError(
            f"targets_1d must be a 1D concatenated tensor; got shape {tuple(targets_1d.shape)}."
        )

    t_lens = [int(v) for v in target_lengths.detach().cpu().tolist()]
    i_lens = [int(v) for v in input_lengths.detach().cpu().tolist()]
    flat_targets = [int(v) for v in targets_1d.detach().cpu().tolist()]

    if sum(t_lens) != len(flat_targets):
        raise CTCLengthError(
            f"sum(target_lengths)={sum(t_lens)} does not match targets_1d.numel()={len(flat_targets)}."
        )

    for tok_pos, tok in enumerate(flat_targets):
        if tok == blank_index:
            raise CTCLengthError(
                f"CTC blank index ({blank_index}) appeared in targets_1d at position {tok_pos}."
            )
        if tok < 0 or tok >= num_classes:
            raise CTCLengthError(
                f"Target index {tok} at position {tok_pos} is outside [0, {num_classes - 1}]."
            )

    offset = 0
    for sample_idx, (t_in, t_len) in enumerate(zip(i_lens, t_lens)):
        if t_in < 1:
            raise CTCLengthError(f"Sample {sample_idx} has non-positive input_length={t_in}.")
        if max_time_steps is not None and t_in > max_time_steps:
            raise CTCLengthError(
                f"Sample {sample_idx} has input_length={t_in} > T_max={max_time_steps}."
            )
        if t_len < 1:
            raise CTCLengthError(
                f"Sample {sample_idx} has empty target (target_length={t_len}); "
                "CTC training targets must be non-empty."
            )
        sample_targets = flat_targets[offset : offset + t_len]
        offset += t_len

        repeats = count_adjacent_repeats(sample_targets)
        min_steps = t_len + repeats
        if t_in < t_len or t_in < min_steps:
            raise CTCLengthError(
                f"Sample {sample_idx} cannot fit target in CTC: input_length T_i={t_in}, "
                f"target_length L_i={t_len}, adjacent_repeats R_i={repeats}, "
                f"minimum required T_min=(L_i + R_i)={min_steps}."
            )


class CTCLossWrapper(nn.Module):
    """Transparent wrapper around ``torch.nn.CTCLoss`` enforcing length and float32 stability."""

    def __init__(
        self,
        *,
        blank_index: int = CTC_BLANK_INDEX,
        reduction: str = "mean",
        zero_infinity: bool = False,
    ) -> None:
        super().__init__()
        if blank_index != CTC_BLANK_INDEX:
            raise CTCLengthError(
                f"CTCLossWrapper requires blank_index={CTC_BLANK_INDEX}; got {blank_index!r}."
            )
        if reduction not in ("mean", "sum", "none"):
            raise CTCLengthError(f"Unsupported CTC reduction {reduction!r}.")
        self.blank_index = blank_index
        self.reduction = reduction
        self.zero_infinity = zero_infinity
        self.ctc_loss = nn.CTCLoss(
            blank=blank_index,
            reduction=reduction,
            zero_infinity=zero_infinity,
        )

    def forward(
        self,
        logits_or_output: torch.Tensor | CRNNForwardOutput,
        targets_1d: torch.Tensor,
        input_lengths: torch.Tensor | None = None,
        target_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute CTC loss from ``CRNNForwardOutput`` or batch-major logits ``(B, T_max, C)``."""
        if isinstance(logits_or_output, CRNNForwardOutput):
            logits = logits_or_output.logits
            in_lengths = (
                input_lengths if input_lengths is not None else logits_or_output.output_lengths
            )
        else:
            logits = logits_or_output
            if logits.ndim != 3:
                raise CTCLengthError(
                    f"Expected 3D batch-major logits (B, T_max, C); got shape {tuple(logits.shape)}."
                )
            if input_lengths is None:
                batch_size, max_time, _ = logits.shape
                in_lengths = torch.full(
                    (batch_size,), max_time, dtype=torch.long, device=logits.device
                )
            else:
                in_lengths = input_lengths

        if target_lengths is None:
            raise CTCLengthError("target_lengths must be provided to CTCLossWrapper.")

        _, max_time, num_classes = logits.shape
        validate_ctc_lengths(
            input_lengths=in_lengths,
            targets_1d=targets_1d,
            target_lengths=target_lengths,
            num_classes=num_classes,
            blank_index=self.blank_index,
            max_time_steps=max_time,
        )

        # Always compute log_softmax and CTCLoss in float32 even when AMP is enabled.
        log_probs_tm = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)  # (T_max, B, C)
        loss = self.ctc_loss(
            log_probs_tm,
            targets_1d.to(device=log_probs_tm.device, dtype=torch.long),
            in_lengths.to(device=log_probs_tm.device, dtype=torch.long),
            target_lengths.to(device=log_probs_tm.device, dtype=torch.long),
        )
        if not torch.isfinite(loss).all():
            raise CTCLengthError(
                "CTCLoss returned non-finite loss despite length validation."
            )
        return loss
