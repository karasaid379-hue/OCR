"""From-scratch baseline greedy CTC decoder producing unmodified logical Unicode text."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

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


def _compute_nonblank_span_confidence(
    raw_ids: Sequence[int],
    max_probs: Sequence[float],
    *,
    blank_index: int,
) -> float:
    """Compute mean peak probability across emitted non-blank CTC character spans.

    Prevents high-probability ``<CTC_BLANK>`` background frames from artificially inflating
    line confidence scores. Returns ``0.0`` when only blanks were emitted.
    """
    span_peaks: list[float] = []
    prev_idx: int | None = None
    current_peak: float | None = None

    for idx_raw, prob_raw in zip(raw_ids, max_probs):
        idx = int(idx_raw)
        prob = float(prob_raw)
        if idx == prev_idx:
            if idx != blank_index and current_peak is not None and prob > current_peak:
                current_peak = prob
            continue
        if current_peak is not None:
            span_peaks.append(current_peak)
            current_peak = None
        prev_idx = idx
        if idx != blank_index:
            current_peak = prob

    if current_peak is not None:
        span_peaks.append(current_peak)

    if not span_peaks:
        return 0.0
    return float(max(0.0, min(1.0, sum(span_peaks) / len(span_peaks))))


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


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
                raw_probs = [float(v) for v in max_probs.detach().cpu().tolist()]
                collapsed_ids = collapse_ctc_sequence(
                    raw_ids, blank_index=self.charset.blank_index
                )
                text_raw = self.charset.decode_indices(collapsed_ids, reject_blank=True)
                mean_conf = _compute_nonblank_span_confidence(
                    raw_ids,
                    raw_probs,
                    blank_index=self.charset.blank_index,
                )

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


class PrefixBeamSearchCTCDecoder:
    """From-scratch log-space CTC Prefix Beam Search decoder (Master Plan Section 10.6)."""

    def __init__(
        self,
        charset: CharacterSet,
        *,
        beam_width: int = 8,
        top_k_per_step: int = 12,
    ) -> None:
        if isinstance(beam_width, bool) or not isinstance(beam_width, int) or beam_width < 1:
            raise CTCLengthError(f"beam_width must be an int >= 1; got {beam_width!r}.")
        if (
            isinstance(top_k_per_step, bool)
            or not isinstance(top_k_per_step, int)
            or top_k_per_step < 1
        ):
            raise CTCLengthError(f"top_k_per_step must be an int >= 1; got {top_k_per_step!r}.")
        self.charset = charset
        self.beam_width = beam_width
        self.top_k_per_step = top_k_per_step

    def _decode_single_log_probs(
        self, log_probs_tc: torch.Tensor
    ) -> tuple[tuple[int, ...], tuple[int, ...], float]:
        """Run CTC prefix beam search on ``(T_i, C)`` log-probabilities."""
        blank = self.charset.blank_index
        t_steps, num_classes = log_probs_tc.shape
        k = min(self.top_k_per_step, num_classes)

        raw_argmax = log_probs_tc.argmax(dim=-1).detach().cpu().tolist()
        raw_ids = tuple(int(v) for v in raw_argmax)

        # beams[prefix] = (log_p_blank, log_p_non_blank)
        beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}
        top_vals, top_idxs = torch.topk(log_probs_tc, k=k, dim=-1)
        top_vals_cpu = top_vals.detach().cpu().tolist()
        top_idxs_cpu = top_idxs.detach().cpu().tolist()
        blank_col_cpu = log_probs_tc[:, blank].detach().cpu().tolist()

        for t in range(t_steps):
            lp_blank_step = float(blank_col_cpu[t])
            next_beams: dict[tuple[int, ...], list[float]] = {}

            def _ensure(pref: tuple[int, ...]) -> list[float]:
                entry = next_beams.get(pref)
                if entry is None:
                    entry = [-math.inf, -math.inf]
                    next_beams[pref] = entry
                return entry

            for prefix, (p_b, p_nb) in beams.items():
                p_tot = _log_add(p_b, p_nb)
                # 1. Extend with blank -> prefix stays unchanged
                nb_entry = _ensure(prefix)
                nb_entry[0] = _log_add(nb_entry[0], p_tot + lp_blank_step)

                # 2. Extend with top-k characters
                last_ch = prefix[-1] if prefix else None
                for c_idx, lp_c in zip(top_idxs_cpu[t], top_vals_cpu[t]):
                    c = int(c_idx)
                    if c == blank:
                        continue
                    lp = float(lp_c)
                    if c == last_ch:
                        # Same token without intervening blank keeps prefix (only from p_nb)
                        same_entry = _ensure(prefix)
                        same_entry[1] = _log_add(same_entry[1], p_nb + lp)
                        # Same token AFTER blank appends a duplicate character (only from p_b)
                        dup_pref = prefix + (c,)
                        dup_entry = _ensure(dup_pref)
                        dup_entry[1] = _log_add(dup_entry[1], p_b + lp)
                    else:
                        ext_pref = prefix + (c,)
                        ext_entry = _ensure(ext_pref)
                        ext_entry[1] = _log_add(ext_entry[1], p_tot + lp)

            # Prune to top beam_width prefixes by total log probability
            scored = sorted(
                next_beams.items(),
                key=lambda kv: _log_add(kv[1][0], kv[1][1]),
                reverse=True,
            )[: self.beam_width]
            beams = {pref: (vals[0], vals[1]) for pref, vals in scored}

        best_prefix, (best_pb, best_pnb) = max(
            beams.items(), key=lambda kv: _log_add(kv[1][0], kv[1][1])
        )
        best_log_prob = _log_add(best_pb, best_pnb)
        if not best_prefix:
            conf = 0.0
        else:
            conf = float(max(0.0, min(1.0, math.exp(best_log_prob / len(best_prefix)))))
        return best_prefix, raw_ids, conf

    def decode_batch(
        self,
        logits_or_output: torch.Tensor | CRNNForwardOutput,
        input_lengths: torch.Tensor | None = None,
        *,
        profile_id: str | None = None,
    ) -> tuple[DecodedLine, ...]:
        """Decode batch-major logits ``(B, T_max, C)`` or ``CRNNForwardOutput`` via beam search."""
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
                    f"PrefixBeamSearchCTCDecoder expects 3D logits (B, T_max, C); got shape {tuple(logits.shape)}."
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
                f"PrefixBeamSearchCTCDecoder expects 3D logits (B, T_max, C); got shape {tuple(logits.shape)}."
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

                log_probs_tc = F.log_softmax(logits[sample_idx, :valid_len, :].float(), dim=-1)
                best_prefix, raw_ids, conf = self._decode_single_log_probs(log_probs_tc)
                text_raw = self.charset.decode_indices(best_prefix, reject_blank=True)
                results.append(
                    DecodedLine(
                        text_raw=text_raw,
                        token_indices=best_prefix,
                        raw_timestep_indices=raw_ids,
                        mean_confidence=conf,
                        profile_id=self.charset.profile_id,
                        reading_direction=self.charset.reading_direction,
                        charset_policy_id=self.charset.charset_policy_id,
                        charset_version=self.charset.charset_version,
                    )
                )
        return tuple(results)
