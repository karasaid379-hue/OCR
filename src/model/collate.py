"""Variable-width line batch padding and CTC target collation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from src.model.backbone import compute_cnn_output_lengths
from src.model.charset import CharacterSet
from src.model.config import CRNNModelConfig
from src.model.ctc import validate_ctc_lengths
from src.model.exceptions import LinePreprocessingError, ProfileMismatchError
from src.model.preprocessing import normalize_line_image


@dataclass(frozen=True)
class LineBatchItem:
    """Single line image paired with optional ground-truth transcription or encoded indices."""

    image: np.ndarray | torch.Tensor
    text_raw: str | None = None
    target_indices: tuple[int, ...] | None = None
    line_id: str | None = None
    profile_id: str | None = None


@dataclass(frozen=True)
class CollatedLineBatch:
    """Padded batch of normalized line crops and optional concatenated CTC targets."""

    images: torch.Tensor
    image_widths: torch.Tensor
    cnn_output_lengths: torch.Tensor
    targets_1d: torch.Tensor | None
    target_lengths: torch.Tensor | None
    texts_raw: tuple[str, ...] | None
    line_ids: tuple[str | None, ...]
    profile_id: str


def collate_line_batch(
    items: Sequence[LineBatchItem],
    *,
    config: CRNNModelConfig,
    charset: CharacterSet | None = None,
    pad_value: float = 1.0,
    validate_ctc: bool = True,
) -> CollatedLineBatch:
    """Normalize and right-pad variable-width line images into a training/inference batch.

    Padding is always added on the physical RIGHT edge (``[:, w_i:] = pad_value``) without
    mirroring RTL images; RTL sequence ordering happens later on valid CNN columns only.
    """
    if not items:
        raise LinePreprocessingError("Cannot collate an empty batch of LineBatchItem.")

    if charset is not None:
        config.validate_against_charset(charset)

    normalized_tensors: list[torch.Tensor] = []
    widths: list[int] = []
    line_ids: list[str | None] = []
    has_targets = [
        (item.text_raw is not None or item.target_indices is not None) for item in items
    ]
    if any(has_targets) and not all(has_targets):
        raise LinePreprocessingError(
            "Batch mixes labeled and unlabeled LineBatchItem records; either all items must "
            "provide ground-truth targets or none."
        )
    include_targets = all(has_targets)

    target_sequences: list[tuple[int, ...]] = []
    raw_texts: list[str] = []

    for idx, item in enumerate(items):
        if item.profile_id is not None and item.profile_id != config.profile_id:
            raise ProfileMismatchError(
                f"Batch item[{idx}] profile_id={item.profile_id!r} conflicts with model config "
                f"profile_id={config.profile_id!r}."
            )

        sample = normalize_line_image(
            item.image,
            target_height=config.input_height,
            in_channels=config.in_channels,
            min_width=config.min_image_width,
            max_width=config.max_image_width,
            contrast_normalization=config.contrast_normalization,
        )
        normalized_tensors.append(sample.tensor)
        widths.append(sample.scaled_width)
        line_ids.append(item.line_id)

        if include_targets:
            if item.target_indices is not None and item.text_raw is not None:
                if charset is not None:
                    expected = charset.encode(item.text_raw, profile_id=config.profile_id)
                    if tuple(item.target_indices) != expected:
                        raise LinePreprocessingError(
                            f"Batch item[{idx}] target_indices do not match text_raw encoding."
                        )
                seq = tuple(int(v) for v in item.target_indices)
                raw_texts.append(item.text_raw)
            elif item.text_raw is not None:
                if charset is None:
                    raise LinePreprocessingError(
                        "CharacterSet is required to encode LineBatchItem.text_raw."
                    )
                seq = charset.encode(item.text_raw, profile_id=config.profile_id)
                raw_texts.append(item.text_raw)
            else:
                seq = tuple(int(v) for v in (item.target_indices or ()))
                if charset is not None:
                    raw_texts.append(charset.decode_indices(seq, reject_blank=True))
            target_sequences.append(seq)

    batch_size = len(items)
    max_width = max(widths)
    images = torch.full(
        (batch_size, config.in_channels, config.input_height, max_width),
        fill_value=float(pad_value),
        dtype=torch.float32,
    )
    for b_idx, (tensor, w_i) in enumerate(zip(normalized_tensors, widths)):
        # Shape: (C, H, w_i) placed at physical left [0 .. w_i - 1]; [w_i .. W_max - 1] is padding.
        images[b_idx, :, :, :w_i] = tensor

    image_widths = torch.tensor(widths, dtype=torch.long)
    cnn_output_lengths = compute_cnn_output_lengths(image_widths)

    targets_1d: torch.Tensor | None = None
    target_lengths: torch.Tensor | None = None
    texts_out: tuple[str, ...] | None = None

    if include_targets:
        flat_targets: list[int] = []
        lengths_list: list[int] = []
        for seq in target_sequences:
            flat_targets.extend(seq)
            lengths_list.append(len(seq))

        targets_1d = torch.tensor(flat_targets, dtype=torch.long)
        target_lengths = torch.tensor(lengths_list, dtype=torch.long)
        texts_out = tuple(raw_texts) if len(raw_texts) == batch_size else None

        if validate_ctc:
            validate_ctc_lengths(
                input_lengths=cnn_output_lengths,
                targets_1d=targets_1d,
                target_lengths=target_lengths,
                num_classes=config.num_classes,
                blank_index=config.blank_index,
                max_time_steps=int(cnn_output_lengths.max().item()),
            )

    return CollatedLineBatch(
        images=images,
        image_widths=image_widths,
        cnn_output_lengths=cnn_output_lengths,
        targets_1d=targets_1d,
        target_lengths=target_lengths,
        texts_raw=texts_out,
        line_ids=tuple(line_ids),
        profile_id=config.profile_id,
    )
