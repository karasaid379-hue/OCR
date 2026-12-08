"""Unit tests for Phase P06 training loop, test-split isolation, checkpointing, and OOM guard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from src.datasets import (
    ManifestLineDataset,
    prepare_tr_synthetic_experiment,
    validate_split_manifest_for_training,
)
from src.model import DEFAULT_MODELS_DIR, CharacterSet, CRNNModelConfig, load_model_checkpoint
from src.training import (
    DEFAULT_TRAINING_CONFIGS_DIR,
    CRNNLineTrainer,
    TrainingConfig,
    TrainingConfigError,
    TrainingOutOfMemoryError,
)
import src.training.trainer as trainer_mod


def test_training_config_forbids_test_selection_metrics() -> None:
    base = json.loads(
        (DEFAULT_TRAINING_CONFIGS_DIR / "tr_latin_print_smoke_v1.json").read_text(encoding="utf-8")
    )
    for bad_metric in ("test_cer", "test_loss", "test_wer"):
        bad = dict(base, selection_metric=bad_metric)
        with pytest.raises(TrainingConfigError, match="forbidden"):
            TrainingConfig.from_dict(bad)


def test_trainer_reduces_loss_saves_reproducible_checkpoint_and_handles_oom(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exp_dir = tmp_path / "exp"
    art = prepare_tr_synthetic_experiment(
        exp_dir, num_documents=4, pages_per_document=1, lines_per_page=4, seed=42
    )
    tcfg = TrainingConfig.from_json_file(DEFAULT_TRAINING_CONFIGS_DIR / "tr_latin_print_smoke_v1.json")
    charset = CharacterSet.for_profile("tr_latin_print")
    mcfg = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", charset, init_seed=tcfg.random_seed
    )
    report, splits = validate_split_manifest_for_training(
        art.manifest_path, data_root=exp_dir, expected_profile_id="tr_latin_print", charset=charset, model_config=mcfg
    )

    train_ds = ManifestLineDataset(
        split_name="train", records=splits["train"], charset=charset, model_config=mcfg
    )
    val_ds = ManifestLineDataset(
        split_name="val", records=splits["val"], charset=charset, model_config=mcfg
    )
    test_ds = ManifestLineDataset(
        split_name="test", records=splits["test"], charset=charset, model_config=mcfg
    )

    # Trainer must refuse test split if someone mistakenly passes it as val_dataset
    with pytest.raises(TrainingConfigError):
        CRNNLineTrainer(
            training_config=tcfg,
            model_config=mcfg,
            train_dataset=train_ds,
            val_dataset=test_ds,
            validation_report=report,
            device=torch.device("cpu"),
        )

    # Run a 4-epoch smoke training on CPU
    short_cfg = TrainingConfig.from_dict(dict(tcfg.to_dict(), epochs=4, early_stopping_patience=4))
    trainer = CRNNLineTrainer(
        training_config=short_cfg,
        model_config=mcfg,
        train_dataset=train_ds,
        val_dataset=val_ds,
        validation_report=report,
        device=torch.device("cpu"),
    )
    run_dir = tmp_path / "run"
    result = trainer.fit(run_dir, verbose=False)

    assert result.best_checkpoint_path.exists()
    assert result.last_checkpoint_path.exists()
    assert result.metrics_csv_path.exists()
    assert result.metrics_jsonl_path.exists()
    assert result.run_metadata_path.exists()
    assert result.history[-1].train_loss < result.history[0].train_loss

    meta = json.loads(result.run_metadata_path.read_text(encoding="utf-8"))
    assert meta["pretrained_ocr_weights_used"] is False
    assert meta["random_seed"] == short_cfg.random_seed
    assert meta["dataset"]["manifest_content_sha256"] == report.manifest_content_sha256

    loaded = load_model_checkpoint(
        result.best_checkpoint_path,
        map_location="cpu",
        expected_profile_id="tr_latin_print",
        expected_charset=charset,
    )
    assert loaded.training_metadata["best_epoch"] == result.best_epoch

    # Simulate an out-of-memory error inside execute_recognition_train_step and verify actionable guidance
    def _boom(**kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory (simulated).")

    monkeypatch.setattr(trainer_mod, "execute_recognition_train_step", _boom)
    with pytest.raises(TrainingOutOfMemoryError) as exc_info:
        trainer.fit(tmp_path / "run_oom", verbose=False)
    msg = str(exc_info.value)
    assert "batch_size" in msg
    assert "does NOT silently shrink line images or skip" in msg
