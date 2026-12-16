"""Reproducible CLI to train a profile-bound CRNN model from random initialization (P06)."""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import replace
import gc
import logging
from pathlib import Path
import sys
import tempfile

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.augmentation import TrainingAugmentor  # noqa: E402
from src.datasets.line_dataset import ManifestLineDataset, load_preprocessing_recipe  # noqa: E402
from src.datasets.tr_synthetic_corpus import prepare_tr_synthetic_experiment  # noqa: E402
from src.datasets.validation import validate_split_manifest_for_training  # noqa: E402
from src.model import CharacterSet, CRNNModelConfig  # noqa: E402
from src.training import (  # noqa: E402
    DEFAULT_TRAINING_CONFIGS_DIR,
    CRNNLineTrainer,
    TrainingConfig,
)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    return torch.device("cpu")


def run_training_from_args(
    *,
    config_path: Path,
    manifest_path: Path,
    data_root: Path | None,
    output_dir: Path,
    device_name: str,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    recipe_override: str | None = None,
    allow_page_split: bool = False,
    verbose: bool = True,
):
    """Validate manifest, construct train/val datasets (never loading test), and run training."""
    tcfg = TrainingConfig.from_json_file(config_path)
    if epochs_override is not None:
        tcfg = replace(tcfg, epochs=epochs_override)
    if batch_size_override is not None:
        tcfg = replace(tcfg, batch_size=batch_size_override)
    if recipe_override is not None:
        tcfg = replace(tcfg, preprocessing_recipe=recipe_override)

    device = _resolve_device(device_name)
    if tcfg.charset_path:
        cpath = Path(tcfg.charset_path)
        if not cpath.is_absolute():
            cpath = (REPO_ROOT / cpath).resolve()
        charset = CharacterSet.from_json_file(cpath)
    else:
        charset = CharacterSet.for_profile(tcfg.profile_id)
    model_template = Path(tcfg.model_template_path)
    if not model_template.is_absolute():
        model_template = (REPO_ROOT / model_template).resolve()
    mcfg = CRNNModelConfig.from_template_and_charset(
        model_template,
        charset,
        init_seed=tcfg.random_seed,
    )

    report, resolved_splits = validate_split_manifest_for_training(
        manifest_path,
        data_root=data_root,
        expected_profile_id=tcfg.profile_id,
        charset=charset,
        model_config=mcfg,
        require_document_split=not allow_page_split,
    )

    prep_pipeline = load_preprocessing_recipe(tcfg.preprocessing_recipe)
    augmentor = (
        TrainingAugmentor.from_policy_id(tcfg.augmentation_policy_id)
        if tcfg.use_augmentation and tcfg.augmentation_policy_id
        else None
    )

    # Notice: resolved_splits['test'] is intentionally NEVER passed into ManifestLineDataset or CRNNLineTrainer.
    train_ds = ManifestLineDataset(
        split_name="train",
        records=resolved_splits["train"],
        charset=charset,
        model_config=mcfg,
        preprocessing_pipeline=prep_pipeline,
        augmentor=augmentor,
        base_seed=tcfg.random_seed,
        disallow_width_clamping=tcfg.disallow_width_clamping,
    )
    val_ds = ManifestLineDataset(
        split_name="val",
        records=resolved_splits["val"],
        charset=charset,
        model_config=mcfg,
        preprocessing_pipeline=prep_pipeline,
        augmentor=None,
        base_seed=tcfg.random_seed,
        disallow_width_clamping=tcfg.disallow_width_clamping,
    )

    trainer = CRNNLineTrainer(
        training_config=tcfg,
        model_config=mcfg,
        train_dataset=train_ds,
        val_dataset=val_ds,
        validation_report=report,
        device=device,
    )
    return trainer.fit(output_dir, verbose=verbose)


def run_self_test() -> int:
    """Run a quick 3-epoch smoke training run in a temp directory."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "exp"
        art = prepare_tr_synthetic_experiment(
            root, num_documents=4, pages_per_document=1, lines_per_page=4, seed=42
        )
        res = run_training_from_args(
            config_path=DEFAULT_TRAINING_CONFIGS_DIR / "tr_latin_print_smoke_v1.json",
            manifest_path=art.manifest_path,
            data_root=root,
            output_dir=Path(tmp) / "run",
            device_name="auto",
            epochs_override=3,
            verbose=False,
        )
        assert res.best_checkpoint_path.exists()
        assert res.metrics_csv_path.exists()
        assert res.run_metadata_path.exists()
        assert res.epochs_completed == 3
    print(
        f"[PASS] Phase P06 training CLI self-test passed "
        f"(epochs=3, best_epoch={res.best_epoch}, best_val_loss={res.best_val_loss:.4f})."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="Train MIRAS OCR CRNN from random initialization (P06).")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_TRAINING_CONFIGS_DIR / "tr_latin_print_baseline_v1.json",
        help="Path to p06_training_config_v1 JSON.",
    )
    parser.add_argument("--manifest", type=Path, help="Path to p04_dataset_split_manifest_v1 JSON.")
    parser.add_argument("--registry", type=Path, default=None, help="Optional source registry CSV path (for CLI provenance parity).")
    parser.add_argument("--data-root", type=Path, default=None, help="Base directory for manifest relative paths.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/p06_runs/tr_latin_baseline_v1"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size override.")
    parser.add_argument("--preprocessing-recipe", type=str, default=None, help="Optional preprocessing override.")
    parser.add_argument("--allow-page-split", action="store_true", help="Allow page-level prototype split.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in smoke training self-test.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.manifest:
        parser.error("--manifest is required unless --self-test is passed.")

    res = run_training_from_args(
        config_path=args.config,
        manifest_path=args.manifest,
        data_root=args.data_root,
        output_dir=args.output_dir,
        device_name=args.device,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        recipe_override=args.preprocessing_recipe,
        allow_page_split=args.allow_page_split,
        verbose=True,
    )
    print(
        f"[DONE] Training finished | best_epoch={res.best_epoch} | "
        f"best_val_cer={res.best_val_cer:.4f} | best_val_wer={res.best_val_wer:.4f} | "
        f"best_val_loss={res.best_val_loss:.4f} | checkpoint={res.best_checkpoint_path}"
    )
    return 0


def _clean_exit_after_cuda_cli(exit_code: int) -> None:
    """Avoid Windows PyTorch cuDNN LSTM DLL_PROCESS_DETACH crash on process teardown.

    On Windows with PyTorch 2.14.1+cu130, cuDNN ``nn.LSTM`` backward contexts can trigger
    ``0xC0000409`` during native C++ atexit/DLL teardown *after* Python ``main()`` has
    already saved checkpoints and returned ``0``. Flushing streams, draining CUDA, and
    exiting cleanly here preserves all outputs and avoids altering model math or in-process tests.
    """
    logging.shutdown()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    if sys.platform == "win32" and torch.cuda.is_initialized():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        # Windows ExitProcess/os._exit still invokes cuDNN DLL_PROCESS_DETACH, which triggers
        # 0xC0000409 on PyTorch 2.14.1+cu130 LSTM contexts; TerminateProcess after full flush avoids it.
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k32.TerminateProcess.restype = ctypes.c_int
        k32.TerminateProcess(k32.GetCurrentProcess(), int(exit_code))
    raise SystemExit(exit_code)


if __name__ == "__main__":
    _clean_exit_after_cuda_cli(main())
