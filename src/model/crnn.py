"""End-to-end profile-aware CRNN + BiLSTM + CTC recognition network (random init only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.datasets.profiles import ProfileRegistry
from src.model.backbone import CRNNBackboneCNN, CRNNResidualBackboneCNN
from src.model.config import CRNNModelConfig
from src.model.exceptions import ProfileMismatchError
from src.model.sequence import BiLSTMEncoder, CTCLinearHead, apply_reading_direction


@dataclass(frozen=True)
class CRNNForwardOutput:
    """Outputs of a CRNN forward pass in both batch-major and CTC time-major shapes."""

    logits: torch.Tensor
    log_probs_time_major: torch.Tensor
    output_lengths: torch.Tensor
    profile_id: str
    reading_direction: str


class CRNNRecognizer(nn.Module):
    """From-scratch profile-aware CRNN (2D CNN -> Direction Handler -> BiLSTM -> Linear CTC Head)."""

    def __init__(
        self,
        config: CRNNModelConfig,
        *,
        registry: ProfileRegistry | None = None,
    ) -> None:
        super().__init__()
        config.validate_against_registry(registry=registry)
        self.config = config

        if config.architecture_name == "crnn_res_bilstm_ctc_v2":
            self.backbone: CRNNBackboneCNN | CRNNResidualBackboneCNN = CRNNResidualBackboneCNN(
                in_channels=config.in_channels,
                input_height=config.input_height,
                cnn_channels=config.cnn_channels,
            )
        else:
            self.backbone = CRNNBackboneCNN(
                in_channels=config.in_channels,
                input_height=config.input_height,
                cnn_channels=config.cnn_channels,
            )
        self.sequence_encoder = BiLSTMEncoder(
            input_size=self.backbone.out_channels,
            hidden_size=config.lstm_hidden_size,
            num_layers=config.lstm_layers,
            dropout=config.lstm_dropout,
        )
        self.classifier = CTCLinearHead(
            input_size=self.sequence_encoder.output_size,
            num_classes=config.num_classes,
        )

        self._initialize_random_weights(seed=config.init_seed)

    def _initialize_random_weights(self, *, seed: int) -> None:
        """Deterministically initialize all model parameters from scratch (never pretrained)."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))

        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(
                        module.weight, mode="fan_out", nonlinearity="relu", generator=gen
                    )
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                    if module.weight is not None:
                        nn.init.ones_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.LSTM):
                    hidden = module.hidden_size
                    for name, param in module.named_parameters():
                        if "weight_ih" in name or "weight_hh" in name:
                            nn.init.xavier_uniform_(param, generator=gen)
                        elif "bias" in name:
                            nn.init.zeros_(param)
                            # Standard LSTM forget-gate bias initialization (+1.0) aids early gradient flow.
                            param[hidden : 2 * hidden].fill_(1.0)
                elif isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight, generator=gen)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    def forward(
        self,
        images: torch.Tensor,
        image_widths: torch.Tensor | None = None,
        *,
        profile_id: str | None = None,
    ) -> CRNNForwardOutput:
        """Run forward pass on ``(B, C, H, W_max)`` returning logits and CTC log-probabilities."""
        if profile_id is not None and profile_id != self.config.profile_id:
            raise ProfileMismatchError(
                f"CRNNRecognizer is bound to profile '{self.config.profile_id}', "
                f"cannot run on {profile_id!r}."
            )

        # 1. 2D CNN feature extraction: (B, C, H, W_max) -> (B, C_cnn, 1, T_max)
        feat_2d, output_lengths = self.backbone(images, image_widths=image_widths)

        # 2. Collapse height=1 and move width axis to sequence time: (B, C_cnn, 1, T_max) -> (B, T_max, C_cnn)
        seq_physical = feat_2d.squeeze(2).permute(0, 2, 1)

        # 3. Profile reading-direction ordering (RTL reverses valid columns [0..T_i-1] only): (B, T_max, C_cnn)
        seq_logical = apply_reading_direction(
            seq_physical,
            output_lengths,
            self.config.reading_direction,
        )

        # 4. Packed BiLSTM sequence modeling: (B, T_max, C_cnn) -> (B, T_max, 2 * lstm_hidden_size)
        contextual = self.sequence_encoder(seq_logical, output_lengths)

        # 5. Linear CTC classification head: (B, T_max, 2 * H_lstm) -> (B, T_max, num_classes)
        logits = self.classifier(contextual)

        # 6. Float32 log-softmax transposed to time-major (T_max, B, num_classes) for torch.nn.CTCLoss
        log_probs_time_major = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)

        return CRNNForwardOutput(
            logits=logits,
            log_probs_time_major=log_probs_time_major,
            output_lengths=output_lengths,
            profile_id=self.config.profile_id,
            reading_direction=self.config.reading_direction,
        )

    def count_parameters(self) -> dict[str, int]:
        """Return exact parameter counts broken down by architectural stage."""
        def _count(mod: nn.Module, *, only_trainable: bool = False) -> int:
            return sum(
                p.numel()
                for p in mod.parameters()
                if not only_trainable or p.requires_grad
            )

        total = _count(self)
        trainable = _count(self, only_trainable=True)
        return {
            "backbone": _count(self.backbone),
            "sequence_encoder": _count(self.sequence_encoder),
            "classifier": _count(self.classifier),
            "total_parameters": total,
            "trainable_parameters": trainable,
            "non_trainable_parameters": total - trainable,
        }

    def architecture_summary(self) -> dict[str, Any]:
        """Return a structured summary of config, initialization metadata, and parameter counts."""
        return {
            "model_version": self.config.model_version,
            "architecture_name": self.config.architecture_name,
            "profile_id": self.config.profile_id,
            "reading_direction": self.config.reading_direction,
            "charset_policy_id": self.config.charset_policy_id,
            "charset_version": self.config.charset_version,
            "init_seed": self.config.init_seed,
            "pretrained_ocr_weights_used": False,
            "parameter_counts": self.count_parameters(),
        }
