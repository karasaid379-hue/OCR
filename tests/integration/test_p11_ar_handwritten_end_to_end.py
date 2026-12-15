"""End-to-end Phase P11 integration test: synthetic Arabic HTR corpus -> random-init CRNN -> eval & report."""

from __future__ import annotations

import json
from pathlib import Path

from src.datasets.ar_htr_synthetic_corpus import prepare_ar_htr_synthetic_experiment
from src.recognition import LineRecognizer, recognize_page_image
from src.training import analyze_htr_training_run
from scripts.evaluate_line_ocr import evaluate_checkpoint_on_manifest
from scripts.train_line_ocr import run_training_from_args


def test_p11_ar_handwritten_end_to_end_pipeline(tmp_path: Path) -> None:
    exp_dir = tmp_path / "p11_exp"
    art = prepare_ar_htr_synthetic_experiment(
        exp_dir,
        num_writers=5,
        docs_per_writer=1,
        pages_per_document=1,
        lines_per_page=4,
        seed=42,
    )
    assert art.clipped_crop_count == 0

    run_dir = tmp_path / "p11_run"
    train_res = run_training_from_args(
        config_path=Path("configs/training/ar_htr_smoke_v1.json"),
        manifest_path=art.manifest_path,
        data_root=exp_dir,
        output_dir=run_dir,
        device_name="cpu",
        epochs_override=2,
        verbose=False,
    )
    assert train_res.best_checkpoint_path.exists()
    run_meta = json.loads(train_res.run_metadata_path.read_text(encoding="utf-8"))
    assert run_meta["pretrained_ocr_weights_used"] is False

    rep_dir = tmp_path / "p11_reports"
    report = evaluate_checkpoint_on_manifest(
        checkpoint_path=train_res.best_checkpoint_path,
        manifest_path=art.manifest_path,
        data_root=exp_dir,
        document_metadata_path=art.document_metadata_path,
        htr_line_metadata_path=art.line_metadata_path,
        writer_split_audit_path=art.writer_split_audit_path,
        split_name="test",
        primary_recipe="no_preprocessing",
        compare_recipes=["no_preprocessing", "ar_htr_line_grayscale_contrast"],
        device=__import__("torch").device("cpu"),
        output_dir=rep_dir,
    )
    assert report["is_ar_htr"] is True
    assert report["provenance"]["pretrained_ocr_weights_used"] is False
    assert (rep_dir / "evaluation_report.json").exists()
    assert (rep_dir / "error_analysis_report.md").exists()
    assert (rep_dir / "ar_htr_analysis.json").exists()
    assert (rep_dir / "ar_htr_stratified_report.md").exists()
    assert (rep_dir / "ar_htr_dispute_and_failure_gallery.md").exists()
    assert (rep_dir / "rtl_predictions_preview.html").exists()

    diag = analyze_htr_training_run(
        run_dir=run_dir,
        manifest_path=art.manifest_path,
        evaluation_report_path=rep_dir / "evaluation_report.json",
        output_dir=rep_dir,
    )
    assert diag["profile_id"] == "ar_handwritten"
    assert (rep_dir / "training_diagnostics_report.md").exists()

    # Single-line and full-page inference smoke check
    rec = LineRecognizer.from_checkpoint(
        train_res.best_checkpoint_path,
        device="cpu",
        expected_profile_id="ar_handwritten",
    )
    first_page = sorted((exp_dir / "pages").glob("*.png"))[0]
    page_out = recognize_page_image(first_page, rec)
    assert rec.config.reading_direction == "rtl"
    assert page_out["profile_id"] == "ar_handwritten"
    assert page_out["layout_config_name"] == "arabic_ottoman_rtl_conservative"
    assert page_out["line_count"] >= 1
