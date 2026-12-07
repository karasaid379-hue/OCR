"""Configurable single training step with optional gradient clipping and mixed precision."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from src.model.collate import CollatedLineBatch
from src.model.crnn import CRNNRecognizer
from src.model.ctc import CTCLossWrapper
from src.model.exceptions import CTCLengthError, ModelConfigError, ProfileMismatchError


@dataclass(frozen=True)
class StepExecutionConfig:
    """Execution controls for a single recognition forward/loss/backward step."""

    grad_clip_max_norm: float | None = None
    use_amp: bool = False

    def __post_init__(self) -> None:
        if self.grad_clip_max_norm is not None:
            if (
                isinstance(self.grad_clip_max_norm, bool)
                or not isinstance(self.grad_clip_max_norm, (int, float))
                or not math.isfinite(float(self.grad_clip_max_norm))
                or float(self.grad_clip_max_norm) <= 0.0
            ):
                raise ModelConfigError(
                    f"grad_clip_max_norm must be None or a positive finite float; got {self.grad_clip_max_norm!r}."
                )
        if not isinstance(self.use_amp, bool):
            raise ModelConfigError(f"use_amp must be a bool; got {self.use_amp!r}.")


@dataclass(frozen=True)
class StepExecutionResult:
    """Measured outputs and gradient norm diagnostics from a single training step."""

    loss: float
    grad_norm_before_clip: float
    grad_norm_after_clip: float
    used_amp: bool
    output_lengths: tuple[int, ...]


def _compute_global_grad_norm(model: torch.nn.Module) -> float:
    """Compute the global L2 norm across all gradients currently populated on ``model``."""
    sq_sum = 0.0
    for param in model.parameters():
        if param.grad is not None:
            grad_norm = float(param.grad.detach().float().norm(2).item())
            sq_sum += grad_norm * grad_norm
    return math.sqrt(sq_sum)


def execute_recognition_train_step(
    *,
    model: CRNNRecognizer,
    batch: CollatedLineBatch,
    loss_fn: CTCLossWrapper,
    optimizer: torch.optim.Optimizer,
    step_config: StepExecutionConfig = StepExecutionConfig(),
    grad_scaler: torch.amp.GradScaler | None = None,
) -> StepExecutionResult:
    """Run one forward + CTC loss + backward + optimizer step on ``batch``."""
    if batch.profile_id != model.config.profile_id:
        raise ProfileMismatchError(
            f"Batch profile '{batch.profile_id}' does not match model profile "
            f"'{model.config.profile_id}'."
        )
    if batch.targets_1d is None or batch.target_lengths is None:
        raise CTCLengthError("Training step requires a labeled CollatedLineBatch with targets.")

    device = next(model.parameters()).device
    images = batch.images.to(device=device)
    image_widths = batch.image_widths.to(device=device)
    targets_1d = batch.targets_1d.to(device=device)
    target_lengths = batch.target_lengths.to(device=device)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=step_config.use_amp):
        output = model(images, image_widths=image_widths, profile_id=batch.profile_id)
        loss = loss_fn(
            output,
            targets_1d=targets_1d,
            target_lengths=target_lengths,
        )

    use_scaler = (
        grad_scaler is not None
        and step_config.use_amp
        and device.type == "cuda"
        and grad_scaler.is_enabled()
    )
    if use_scaler:
        assert grad_scaler is not None
        grad_scaler.scale(loss).backward()
        grad_scaler.unscale_(optimizer)
    else:
        loss.backward()

    params_with_grad = [p for p in model.parameters() if p.grad is not None]
    if step_config.grad_clip_max_norm is not None:
        grad_norm_before = float(
            torch.nn.utils.clip_grad_norm_(
                params_with_grad, float(step_config.grad_clip_max_norm)
            ).item()
        )
        grad_norm_after = _compute_global_grad_norm(model)
    else:
        grad_norm_before = _compute_global_grad_norm(model)
        grad_norm_after = grad_norm_before

    if use_scaler:
        assert grad_scaler is not None
        grad_scaler.step(optimizer)
        grad_scaler.update()
    else:
        optimizer.step()

    return StepExecutionResult(
        loss=float(loss.detach().item()),
        grad_norm_before_clip=grad_norm_before,
        grad_norm_after_clip=grad_norm_after,
        used_amp=step_config.use_amp,
        output_lengths=tuple(int(v) for v in output.output_lengths.detach().cpu().tolist()),
    )
