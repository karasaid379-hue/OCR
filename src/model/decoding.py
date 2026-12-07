"""From-scratch baseline greedy CTC decoder producing unmodified logical Unicode text."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.model.charset import CTC_BLANK_INDEX, CharacterSet
from src.model.crnn import CRNNForwardOutput
from src.model.exceptions import CTCLengthError, ProfileMismatchError


@dataclass(frozen=True)
class DecodedLine:
    """Raw greedy CTC transcription result before any normalization or post-correction."""

    text_raw: str
    token_indices: tuple[int, ...]
    raw_timestep_indices: tuple[int, ...]
    mean_confidence: float | None
    profile_id: str
    reading_direction: str
    charset_policy_id: str
    charset_version: str


def collapse_ctc_sequence(
    timestep_indices: Sequence[int],
    *,
    blank_index: int = CTC_BLANK_INDEX,
) -> tuple[int, ...]:
    """Apply the CTC collapsing map ``B``: collapse adjacent duplicates FIRST, drop blanks SECOND.

    Examples (``blank_index = 0``):
    - ``[2, 2, 0, 2]`` -> dedup ``[2, 0, 2]`` -> remove blank ``(2, 2)``
    - ``[2, 2, 2]``    -> dedup ``[2]``       -> remove blank ``(2,)``
    - ``[0, 0]``       -> dedup ``[0]``       -> remove blank ``()``
    """
    if not timestep_indices:
        return ()

    collapsed: list[int] = []
    prev_idx: int | None = None
    for raw in timestep_indices:
        idx = int(raw)
        if idx == prev_idx:
            continue
        prev_idx = idx
        if idx != blank_index:
            collapsed.append(idx)
    return tuple(collapsed)


class GreedyCTCDecoder:
    """Transparent baseline greedy CTC decoder bound to a specific ``CharacterSet``."""

    def __init__(self, charset: CharacterSet) -> None:
        self.charset = charset

    def decode_batch(
        self,
        logits_or_output: torch.Tensor | CRNNForwardOutput,
        input_lengths: torch.Tensor | None = None,
        *,
        profile_id: str | None = None,
    ) -> tuple[DecodedLine, ...]:
        """Decode batch-major logits ``(B, T_max, C)`` or ``CRNNForwardOutput`` into ``DecodedLine``s."""
        if isinstance(logits_or_output, CRNNForwardOutput):
            logits = logits_or_output.logits
            lengths = (
                input_lengths if input_lengths is not None else logits_or_output.output_lengths
            )
            effective_profile = (
                profile_id if profile_id is not None else logits_or_output.profile_id
            )
        else:
            logits = logits_or_output
            if logits.ndim != 3:
                raise CTCLengthError(
                    f"GreedyCTCDecoder expects 3D logits (B, T_max, C); got shape {tuple(logits.shape)}."
                )
            batch_size, max_time, _ = logits.shape
            lengths = (
                input_lengths
                if input_lengths is not None
                else torch.full((batch_size,), max_time, dtype=torch.long, device=logits.device)
            )
            effective_profile = profile_id

        if effective_profile is not None:
            self.charset.validate_profile(effective_profile)

        if logits.ndim != 3:
            raise CTCLengthError(
                f"GreedyCTCDecoder expects 3D logits (B, T_max, C); got shape {tuple(logits.shape)}."
            )
        batch_size, max_time, num_classes = logits.shape
        if num_classes != self.charset.num_classes:
            raise ProfileMismatchError(
                f"Logits class dimension {num_classes} does not match charset.num_classes="
                f"{self.charset.num_classes} for profile '{self.charset.profile_id}'."
            )
        if lengths.shape != (batch_size,):
            raise CTCLengthError(
                f"input_lengths must have shape ({batch_size},); got {tuple(lengths.shape)}."
            )

        results: list[DecodedLine] = []
        with torch.no_grad():
            for sample_idx in range(batch_size):
                valid_len = int(lengths[sample_idx].item())
                if valid_len < 0 or valid_len > max_time:
                    raise CTCLengthError(
                        f"Sample {sample_idx} has invalid input_length={valid_len} for T_max={max_time}."
                    )
                if valid_len == 0:
                    results.append(
                        DecodedLine(
                            text_raw="",
                            token_indices=(),
                            raw_timestep_indices=(),
                            mean_confidence=None,
                            profile_id=self.charset.profile_id,
                            reading_direction=self.charset.reading_direction,
                            charset_policy_id=self.charset.charset_policy_id,
                            charset_version=self.charset.charset_version,
                        )
                    )
                    continue

                probs = F.softmax(logits[sample_idx, :valid_len, :].float(), dim=-1)  # (T_i, C)
                max_probs, best_ids = probs.max(dim=-1)
                raw_ids = tuple(int(v) for v in best_ids.detach().cpu().tolist())
                collapsed_ids = collapse_ctc_sequence(
                    raw_ids, blank_index=self.charset.blank_index
                )
                text_raw = self.charset.decode_indices(collapsed_ids, reject_blank=True)
                mean_conf = float(max_probs.mean().item())

                results.append(
                    DecodedLine(
                        text_raw=text_raw,
                        token_indices=collapsed_ids,
                        raw_timestep_indices=raw_ids,
                        mean_confidence=mean_conf,
                        profile_id=self.charset.profile_id,
                        reading_direction=self.charset.reading_direction,
                        charset_policy_id=self.charset.charset_policy_id,
                        charset_version=self.charset.charset_version,
                    )
                )

        return tuple(results)
