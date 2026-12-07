"""CLI architecture smoke test for MIRAS OCR Phase P05 (no pretrained weights)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.model import (  # noqa: E402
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


def _make_synthetic_line(height: int, width: int, seed: int) -> np.ndarray:
    """Create a deterministic synthetic grayscale line image (dark ink bars on white paper)."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width), 245, dtype=np.uint8)
    for x in range(8, width - 8, 12):
        bar_h = int(rng.integers(8, max(9, height - 10)))
        y0 = max(2, (height - bar_h) // 2)
        img[y0 : y0 + bar_h, x : min(width - 2, x + 5)] = 25
    return img


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    return torch.device("cpu")


def run_profile_smoke(
    *,
    profile_id: str,
    target_text: str,
    template_path: Path,
    device: torch.device,
) -> dict[str, object]:
    """Run a full Phase P05 smoke cycle for ``profile_id`` inside a temporary directory."""
    charset = CharacterSet.for_profile(profile_id)
    config = CRNNModelConfig.from_template_and_charset(template_path, charset, init_seed=42)
    model = CRNNRecognizer(config).to(device)
    loss_fn = CTCLossWrapper()
    decoder = GreedyCTCDecoder(charset)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    items = [
        LineBatchItem(
            image=_make_synthetic_line(config.input_height, 192, seed=101),
            text_raw=target_text,
            line_id=f"{profile_id}_line_01",
            profile_id=profile_id,
        ),
        LineBatchItem(
            image=_make_synthetic_line(config.input_height, 144, seed=202),
            text_raw=target_text[: max(1, len(target_text) // 2)],
            line_id=f"{profile_id}_line_02",
            profile_id=profile_id,
        ),
    ]
    batch = collate_line_batch(items, config=config, charset=charset)

    model.eval()
    with torch.no_grad():
        eval_out = model(
            batch.images.to(device),
            image_widths=batch.image_widths.to(device),
            profile_id=profile_id,
        )
        decoded = decoder.decode_batch(eval_out, profile_id=profile_id)

    step_res = execute_recognition_train_step(
        model=model,
        batch=batch,
        loss_fn=loss_fn,
        optimizer=optimizer,
        step_config=StepExecutionConfig(grad_clip_max_norm=5.0, use_amp=False),
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / f"{profile_id}_smoke.pt"
        save_model_checkpoint(
            ckpt_path,
            model=model,
            charset=charset,
            optimizer=optimizer,
            training_metadata={"smoke_test": True, "step_loss": step_res.loss},
        )
        loaded = load_model_checkpoint(
            ckpt_path,
            map_location="cpu",
            expected_profile_id=profile_id,
            expected_charset=charset,
        )
        model_cpu = model.to("cpu").eval()
        loaded.model.eval()
        with torch.no_grad():
            orig_logits = model_cpu(batch.images, image_widths=batch.image_widths).logits
            reloaded_logits = loaded.model(batch.images, image_widths=batch.image_widths).logits
            max_diff = float((orig_logits - reloaded_logits).abs().max().item())
        if max_diff > 1e-6:
            raise AssertionError(
                f"Reloaded checkpoint logit mismatch for '{profile_id}': max_diff={max_diff}"
            )

    params = model.count_parameters()
    return {
        "profile_id": profile_id,
        "direction": config.reading_direction,
        "device": str(device),
        "logits_shape": list(eval_out.logits.shape),
        "output_lengths": list(step_res.output_lengths),
        "step_loss": round(step_res.loss, 4),
        "grad_norm_after_clip": round(step_res.grad_norm_after_clip, 4),
        "decoded_sample_0_len": len(decoded[0].text_raw),
        "total_parameters": params["total_parameters"],
        "checkpoint_max_logit_diff": max_diff,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="MIRAS OCR Phase P05 CRNN architecture smoke test (random init only)."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in LTR and RTL smoke checks across tr_latin_print, ar_modern_print, and ottoman_print.",
    )
    parser.add_argument(
        "--profile",
        default="tr_latin_print",
        help="Single profile ID to run when --self-test is not set.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json",
        help="Path to CRNN model architecture template JSON.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device.",
    )
    args = parser.parse_args(argv)
    device = _resolve_device(args.device)

    sample_targets = {
        "tr_latin_print": "İlim ve Hikmet",
        "ar_modern_print": "كِتَابٌ مُفِيدٌ",
        "ottoman_print": "پاشا چشمهسی",
        "ottoman_handwritten": "گوزل خط",
        "ar_historical_print": "باب العلم",
        "ar_handwritten": "بسم الله",
    }

    if args.self_test:
        for pid in ("tr_latin_print", "ar_modern_print", "ottoman_print"):
            summary = run_profile_smoke(
                profile_id=pid,
                target_text=sample_targets[pid],
                template_path=args.config,
                device=device,
            )
            print(
                f"[PASS] {summary['profile_id']} ({summary['direction']}) on {summary['device']} | "
                f"logits={summary['logits_shape']} | loss={summary['step_loss']} | "
                f"params={summary['total_parameters']} | ckpt_diff={summary['checkpoint_max_logit_diff']}"
            )
        return 0

    target = sample_targets.get(args.profile, "abc")
    summary = run_profile_smoke(
        profile_id=args.profile,
        target_text=target,
        template_path=args.config,
        device=device,
    )
    print(f"[PASS] {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
