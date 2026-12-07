"""End-to-end Phase P05 architecture smoke test across LTR and RTL profiles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.model import (
    DEFAULT_MODELS_DIR,
    CharacterSet,
    CRNNModelConfig,
    CRNNRecognizer,
    CTCLossWrapper,
    GreedyCTCDecoder,
    LineBatchItem,
    StepExecutionConfig,
    collate_line_batch,
    execute_recognition_train_step,
    load_model_checkpoint,
    save_model_checkpoint,
)


def _render_distinct_synthetic_line(height: int, width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = np.full((height, width), 248, dtype=np.uint8)
    for x in range(6, width - 10, 14):
        top = int(rng.integers(4, max(5, height // 2)))
        bot = int(rng.integers(height // 2 + 2, height - 3))
        canvas[top:bot, x : x + 6] = 15
    return canvas


@pytest.mark.parametrize(
    ("profile_id", "target_a", "target_b"),
    [
        ("tr_latin_print", "İlim", "Hikmet"),
        ("ar_modern_print", "كتاب", "ممتاز"),
        ("ottoman_print", "پاشا", "گوزل"),
    ],
)
def test_end_to_end_p05_architecture_smoke(
    tmp_path: Path,
    profile_id: str,
    target_a: str,
    target_b: str,
) -> None:
    charset = CharacterSet.for_profile(profile_id)
    config = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json",
        charset,
        init_seed=101,
    )
    model = CRNNRecognizer(config)
    loss_fn = CTCLossWrapper()
    decoder = GreedyCTCDecoder(charset)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)

    batch = collate_line_batch(
        [
            LineBatchItem(
                image=_render_distinct_synthetic_line(40, 140, seed=1),
                text_raw=target_a,
                line_id="line_a",
                profile_id=profile_id,
            ),
            LineBatchItem(
                image=_render_distinct_synthetic_line(44, 180, seed=2),
                text_raw=target_b,
                line_id="line_b",
                profile_id=profile_id,
            ),
        ],
        config=config,
        charset=charset,
    )

    losses: list[float] = []
    for _ in range(5):
        step = execute_recognition_train_step(
            model=model,
            batch=batch,
            loss_fn=loss_fn,
            optimizer=optimizer,
            step_config=StepExecutionConfig(grad_clip_max_norm=5.0, use_amp=False),
        )
        losses.append(step.loss)

    assert all(np.isfinite(v) for v in losses)
    assert losses[-1] < losses[0]

    model.eval()
    with torch.no_grad():
        fwd = model(batch.images, image_widths=batch.image_widths, profile_id=profile_id)
        decoded = decoder.decode_batch(fwd, profile_id=profile_id)
    assert len(decoded) == 2
    assert all(item.profile_id == profile_id for item in decoded)

    ckpt_file = save_model_checkpoint(
        tmp_path / f"{profile_id}_smoke.pt",
        model=model,
        charset=charset,
        optimizer=optimizer,
        training_metadata={"smoke_steps": 5, "final_loss": losses[-1]},
    )
    reloaded = load_model_checkpoint(
        ckpt_file,
        expected_profile_id=profile_id,
        expected_charset=charset,
    )
    reloaded.model.eval()
    with torch.no_grad():
        reloaded_fwd = reloaded.model(
            batch.images, image_widths=batch.image_widths, profile_id=profile_id
        )
    assert torch.equal(fwd.logits, reloaded_fwd.logits)
