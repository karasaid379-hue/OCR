"""Profile-aware LTR/RTL feature ordering, packed BiLSTM encoder, and CTC linear head."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.model.exceptions import ModelConfigError, ProfileMismatchError


def apply_reading_direction(
    features: torch.Tensor,
    input_lengths: torch.Tensor,
    reading_direction: str,
) -> torch.Tensor:
    """Order horizontal CNN columns according to ``reading_direction`` without mirroring images.

    Args:
        features: Tensor of shape ``(B, T_max, D)`` where index ``0`` is the physical left edge
            and index ``T_i - 1`` is the physical right edge of sample ``i``.
        input_lengths: 1D tensor of shape ``(B,)`` containing valid frame counts ``T_i``.
        reading_direction: ``"ltr"`` keeps ``[0 .. T_i - 1]`` left-to-right; ``"rtl"`` reverses
            ONLY the valid prefix ``[T_i - 1 .. 0]`` per sample so padding stays at ``[T_i .. T_max - 1]``.
    """
    if features.ndim != 3:
        raise ModelConfigError(
            f"apply_reading_direction expects 3D tensor (B, T_max, D); got shape {tuple(features.shape)}."
        )
    if reading_direction not in ("ltr", "rtl"):
        raise ProfileMismatchError(
            f"Unsupported reading_direction {reading_direction!r}; expected 'ltr' or 'rtl'."
        )

    batch_size, max_time, _ = features.shape
    lengths = input_lengths.to(device=features.device, dtype=torch.long)
    if lengths.shape != (batch_size,):
        raise ModelConfigError(
            f"input_lengths must have shape ({batch_size},); got {tuple(lengths.shape)}."
        )
    if (lengths < 1).any() or (lengths > max_time).any():
        raise ModelConfigError(
            f"input_lengths must lie in [1, {max_time}]; got min={int(lengths.min())}, max={int(lengths.max())}."
        )

    time_idx = torch.arange(max_time, device=features.device, dtype=torch.long).unsqueeze(0)  # (1, T_max)
    valid_mask = time_idx < lengths.unsqueeze(1)  # (B, T_max)
    mask_f = valid_mask.unsqueeze(-1).to(dtype=features.dtype)  # (B, T_max, 1)

    if reading_direction == "ltr":
        return features * mask_f

    # For RTL: map valid step t -> (T_i - 1 - t) so t=0 reads the physical right edge first.
    rtl_indices = torch.where(valid_mask, lengths.unsqueeze(1) - 1 - time_idx, time_idx)  # (B, T_max)
    gathered = torch.gather(
        features,
        dim=1,
        index=rtl_indices.unsqueeze(-1).expand_as(features),
    )
    return gathered * mask_f


class BiLSTMEncoder(nn.Module):
    """Packed multi-layer Bidirectional LSTM sequence contextualizer."""

    def __init__(
        self,
        *,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if input_size < 1 or hidden_size < 16 or num_layers < 1:
            raise ModelConfigError(
                f"Invalid BiLSTMEncoder params: input_size={input_size}, "
                f"hidden_size={hidden_size}, num_layers={num_layers}."
            )
        effective_dropout = float(dropout) if num_layers > 1 else 0.0
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = 2 * hidden_size
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=effective_dropout,
        )

    def forward(self, features: torch.Tensor, input_lengths: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, T_max, input_size)`` -> ``(B, T_max, 2 * hidden_size)`` respecting lengths."""
        batch_size, max_time, feat_dim = features.shape
        if feat_dim != self.input_size:
            raise ModelConfigError(
                f"BiLSTMEncoder expected feature dim {self.input_size}; got {feat_dim}."
            )

        # pack_padded_sequence prevents padded frames from influencing the backward LSTM direction.
        lengths_cpu = input_lengths.detach().to(device="cpu", dtype=torch.int64)
        packed = pack_padded_sequence(
            features,
            lengths=lengths_cpu,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        padded_out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=max_time,
        )
        # Zero out padding tail explicitly for deterministic downstream logits inspection.
        time_idx = torch.arange(max_time, device=padded_out.device).unsqueeze(0)  # (1, T_max)
        valid_mask = (time_idx < input_lengths.to(device=padded_out.device).unsqueeze(1)).unsqueeze(-1)
        return padded_out * valid_mask.to(dtype=padded_out.dtype)


class CTCLinearHead(nn.Module):
    """Linear projection from BiLSTM hidden states to per-timestep CTC character logits."""

    def __init__(self, *, input_size: int, num_classes: int) -> None:
        super().__init__()
        if num_classes < 2:
            raise ModelConfigError(f"CTCLinearHead requires num_classes >= 2; got {num_classes}.")
        self.projection = nn.Linear(input_size, num_classes)

    def forward(self, sequence_features: torch.Tensor) -> torch.Tensor:
        """Project ``(B, T_max, D)`` -> ``(B, T_max, num_classes)``."""
        return self.projection(sequence_features)
