"""Unit tests for gradients, determinism, clipping/AMP options, and safe versioned checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.model.charset import CharacterSet
from src.model.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    load_model_checkpoint,
    save_model_checkpoint,
)
from src.model.collate import LineBatchItem, collate_line_batch
from src.model.config import CRNNModelConfig, DEFAULT_MODELS_DIR
from src.model.crnn import CRNNRecognizer
from src.model.ctc import CTCLossWrapper
from src.model.exceptions import CheckpointCompatibilityError, ProfileMismatchError
from src.model.train_step import StepExecutionConfig, execute_recognition_train_step


def _synthetic_batch(profile_id: str, text: str, config: CRNNModelConfig, charset: CharacterSet):
    rng = np.random.default_rng(77)
    img = rng.integers(180, 250, size=(config.input_height, 128), dtype=np.uint8)
    img[8:24, 16:96] = 30
    return collate_line_batch(
        [LineBatchItem(image=img, text_raw=text, line_id="grad_line", profile_id=profile_id)],
        config=config,
        charset=charset,
    )


def test_backpropagation_populates_finite_nonzero_gradients_everywhere() -> None:
    charset = CharacterSet.for_profile("tr_latin_print")
    config = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", charset, init_seed=42
    )
    model = CRNNRecognizer(config).train()
    loss_fn = CTCLossWrapper()
    batch = _synthetic_batch("tr_latin_print", "abc", config, charset)

    out = model(batch.images, image_widths=batch.image_widths, profile_id="tr_latin_print")
    loss = loss_fn(out, batch.targets_1d, target_lengths=batch.target_lengths)
    loss.backward()

    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert len(trainable) > 0
    for name, param in trainable:
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert float(param.grad.abs().sum().item()) > 0.0, f"Zero gradient on {name}"


def test_seeded_initialization_and_cpu_forward_determinism() -> None:
    charset = CharacterSet.for_profile("ottoman_print")
    cfg_a = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", charset, init_seed=2026
    )
    cfg_b = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", charset, init_seed=2026
    )
    cfg_diff = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", charset, init_seed=9999
    )

    m1 = CRNNRecognizer(cfg_a).eval()
    m2 = CRNNRecognizer(cfg_b).eval()
    m3 = CRNNRecognizer(cfg_diff).eval()

    for (_, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert torch.equal(p1, p2)

    batch = _synthetic_batch("ottoman_print", "پاشا", cfg_a, charset)
    with torch.no_grad():
        logits1 = m1(batch.images, image_widths=batch.image_widths).logits
        logits2 = m2(batch.images, image_widths=batch.image_widths).logits
        logits3 = m3(batch.images, image_widths=batch.image_widths).logits

    assert float((logits1 - logits2).abs().max().item()) == 0.0
    assert float((logits1 - logits3).abs().max().item()) > 0.0


def test_optional_grad_clipping_and_amp_execution() -> None:
    charset = CharacterSet.for_profile("tr_latin_print")
    config = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", charset, init_seed=17
    )
    model = CRNNRecognizer(config)
    loss_fn = CTCLossWrapper()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    batch = _synthetic_batch("tr_latin_print", "Merhaba", config, charset)

    # Tight grad clip norm must cap global L2 gradient norm.
    res_clip = execute_recognition_train_step(
        model=model,
        batch=batch,
        loss_fn=loss_fn,
        optimizer=optimizer,
        step_config=StepExecutionConfig(grad_clip_max_norm=0.05, use_amp=False),
    )
    assert res_clip.grad_norm_before_clip > 0.05
    assert res_clip.grad_norm_after_clip <= 0.05 + 1e-5
    assert not res_clip.used_amp

    # Configurable mixed precision (CPU bfloat16 or CUDA float16 when available).
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
    res_amp = execute_recognition_train_step(
        model=model,
        batch=batch,
        loss_fn=loss_fn,
        optimizer=optimizer,
        step_config=StepExecutionConfig(grad_clip_max_norm=1.0, use_amp=True),
        grad_scaler=scaler,
    )
    assert res_amp.used_amp
    assert np.isfinite(res_amp.loss)


def test_versioned_checkpoint_round_trip_and_compatibility_guards(tmp_path: Path) -> None:
    ar_charset = CharacterSet.for_profile("ar_modern_print")
    tr_charset = CharacterSet.for_profile("tr_latin_print")
    config = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", ar_charset, init_seed=55
    )
    model = CRNNRecognizer(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = _synthetic_batch("ar_modern_print", "سلام", config, ar_charset)

    execute_recognition_train_step(
        model=model,
        batch=batch,
        loss_fn=CTCLossWrapper(),
        optimizer=optimizer,
    )

    ckpt_path = tmp_path / "ar_modern_test.pt"
    save_model_checkpoint(
        ckpt_path,
        model=model,
        charset=ar_charset,
        optimizer=optimizer,
        training_metadata={"epoch": 0, "step": 1},
    )

    loaded = load_model_checkpoint(
        ckpt_path,
        map_location="cpu",
        expected_profile_id="ar_modern_print",
        expected_charset=ar_charset,
    )
    assert loaded.checkpoint_format_version == CHECKPOINT_FORMAT_VERSION
    assert loaded.config == config
    assert loaded.charset.charset_sha256 == ar_charset.charset_sha256
    assert loaded.training_metadata == {"epoch": 0, "step": 1}
    assert loaded.optimizer_state_dict is not None

    model.eval()
    loaded.model.eval()
    with torch.no_grad():
        orig_logits = model(batch.images, image_widths=batch.image_widths).logits
        reloaded_logits = loaded.model(batch.images, image_widths=batch.image_widths).logits
    assert torch.equal(orig_logits, reloaded_logits)

    # Mismatched expected profile fails loudly.
    with pytest.raises(ProfileMismatchError):
        load_model_checkpoint(ckpt_path, expected_profile_id="tr_latin_print")

    # Mismatched expected charset fails loudly.
    with pytest.raises(ProfileMismatchError):
        load_model_checkpoint(ckpt_path, expected_charset=tr_charset)

    # Tampered charset version/hash fails loudly.
    tampered_dict = ar_charset.to_dict()
    tampered_dict["charset_version"] = "ar_modern_print_v999.0.0"
    tampered_cs = CharacterSet.from_dict(tampered_dict)
    with pytest.raises(CheckpointCompatibilityError, match="incompatible"):
        load_model_checkpoint(ckpt_path, expected_charset=tampered_cs)
