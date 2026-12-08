"""Structured exceptions for MIRAS OCR Phase P06 training."""

from __future__ import annotations


class TrainingError(Exception):
    """Base exception for Phase P06 training configuration, validation, and execution."""


class TrainingConfigError(TrainingError):
    """Raised when a training configuration fails validation or violates split isolation."""


class DatasetValidationFailureError(TrainingError):
    """Raised when a manifest fails pre-training dataset validation."""


class TrainingOutOfMemoryError(TrainingError):
    """Raised with actionable remediation steps when CPU or GPU memory is exhausted."""

    def __init__(
        self,
        *,
        batch_size: int,
        device: str,
        epoch: int,
        step: int,
        original_error: str,
    ) -> None:
        self.batch_size = batch_size
        self.device = device
        self.epoch = epoch
        self.step = step
        self.original_error = original_error
        suggested_bs = max(1, batch_size // 2)
        message = (
            f"Out of memory during training at epoch={epoch}, step={step} on device='{device}' "
            f"(batch_size={batch_size}). MIRAS OCR does NOT silently shrink line images or skip "
            "examples. Remediation options:\n"
            f"  1. Reduce --batch-size (e.g., from {batch_size} to {suggested_bs}).\n"
            "  2. Enable mixed precision ('use_amp': true) if running on CUDA.\n"
            "  3. Close other GPU-memory-intensive processes or switch to --device cpu for tiny runs.\n"
            f"Original runtime error: {original_error}"
        )
        super().__init__(message)
