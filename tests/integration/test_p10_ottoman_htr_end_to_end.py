"""End-to-end Phase P10 integration test: synthetic 4-writer corpus -> split -> train -> diagnostics -> eval."""

from __future__ import annotations

import torch

from scripts.evaluate_line_ocr import evaluate_checkpoint_on_manifest
from scripts.train_line_ocr import run_training_from_args
from src.datasets import (
    prepare_ottoman_htr_synthetic_experiment,
    validate_split_manifest_for_training,
)
from src.model import DEFAULT_MODELS_DIR, CharacterSet, CRNNModelConfig
from src.training import DEFAULT_TRAINING_CONFIGS_DIR, analyze_htr_training_run


def test_p10_ottoman_htr_end_to_end_pipeline_validation(tmp_path) -> None:
    exp_dir = tmp_path / "p10_exp"
    art = prepare_ottoman_htr_synthetic_experiment(
        exp_dir,
        num_writers=4,
        docs_per_writer=1,
        pages_per_document=1,
        lines_per_page=4,
        seed=42,
    )
    assert art.line_count == 16

    charset = CharacterSet.for_profile("ottoman_handwritten")
    mcfg = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", charset
    )
    val_report, splits = validate_split_manifest_for_training(
        art.manifest_path,
        data_root=exp_dir,
        expected_profile_id="ottoman_handwritten",
        charset=charset,
        model_config=mcfg,
        document_metadata_path=art.document_metadata_path,
    )
    assert val_report.excluded_records_count == 10
    assert val_report.ottoman_htr_metadata_summary["distinct_writers"] == 4
    assert len(splits["train"]) > 0 and len(splits["val"]) > 0 and len(splits["test"]) > 0

    run_dir = tmp_path / "run"
    train_res = run_training_from_args(
        config_path=DEFAULT_TRAINING_CONFIGS_DIR / "ottoman_htr_smoke_v1.json",
        manifest_path=art.manifest_path,
        data_root=exp_dir,
        output_dir=run_dir,
        device_name="cpu",
        epochs_override=2,
        verbose=False,
    )
    assert train_res.best_checkpoint_path.exists()

    diag_dir = tmp_path / "diag"
    diag = analyze_htr_training_run(run_dir, art.manifest_path, output_dir=diag_dir)
    assert diag["instability"]["epochs_completed"] == 2
    assert (diag_dir / "training_diagnostics_report.md").exists()

    eval_dir = tmp_path / "eval"
    rep = evaluate_checkpoint_on_manifest(
        checkpoint_path=train_res.best_checkpoint_path,
        manifest_path=art.manifest_path,
        data_root=exp_dir,
        document_metadata_path=art.document_metadata_path,
        htr_line_metadata_path=art.line_metadata_path,
        writer_split_audit_path=art.writer_split_audit_path,
        split_name="test",
        primary_recipe="no_preprocessing",
        compare_recipes=[],
        device=torch.device("cpu"),
        output_dir=eval_dir,
    )
    assert rep["is_ottoman_htr"] is True
    assert rep["is_ottoman_print"] is False
    assert (eval_dir / "htr_writer_stratified_report.md").exists()
    assert (eval_dir / "htr_ambiguity_gallery.md").exists()
    err_md = (eval_dir / "error_analysis_report.md").read_text(encoding="utf-8")
    assert "Phase P10 Ottoman Turkish Handwritten (HTR)" in err_md
    assert "SYNTHETIC PSEUDO-HANDWRITING" in err_md
