"""End-to-end Phase P09 integration test & P06/P07/P08 non-regression verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.compare_ottoman_vs_arabic_profiles import run_controlled_ottoman_vs_arabic_comparison
from scripts.evaluate_line_ocr import evaluate_checkpoint_on_manifest
from scripts.predict_line_ocr import main as predict_main
from scripts.train_line_ocr import run_training_from_args
from src.datasets import prepare_ottoman_synthetic_experiment, validate_split_manifest_for_training
from src.layout_analysis.models import LayoutConfig, ReadingDirection
from src.model import (
    DEFAULT_MODELS_DIR,
    CharacterSet,
    CRNNModelConfig,
    CRNNRecognizer,
    ProfileMismatchError,
    save_model_checkpoint,
)
from src.recognition import LineRecognizer, recognize_page_image
from src.training import DEFAULT_TRAINING_CONFIGS_DIR


def test_p09_ottoman_print_end_to_end_and_non_regression(tmp_path: Path) -> None:
    exp_dir = tmp_path / "ota_exp"
    art = prepare_ottoman_synthetic_experiment(
        exp_dir, num_documents=5, pages_per_document=1, lines_per_page=4, seed=42
    )
    ota_cs = CharacterSet.for_profile("ottoman_print")
    mcfg = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", ota_cs
    )
    val_report, splits = validate_split_manifest_for_training(
        art.manifest_path,
        data_root=exp_dir,
        expected_profile_id="ottoman_print",
        charset=ota_cs,
        model_config=mcfg,
        document_metadata_path=art.document_metadata_path,
    )
    assert val_report.total_lines == 20
    assert val_report.excluded_records_count >= 5
    assert "ottoman_persian_specific_letters" in val_report.arabic_char_group_counts
    assert val_report.ottoman_metadata_summary["document_count"] == 5
    assert len(splits["test"]) >= 4

    run_dir = tmp_path / "ota_run"
    train_res = run_training_from_args(
        config_path=DEFAULT_TRAINING_CONFIGS_DIR / "ottoman_print_smoke_v1.json",
        manifest_path=art.manifest_path,
        data_root=exp_dir,
        output_dir=run_dir,
        device_name="cpu",
        epochs_override=3,
        verbose=False,
    )
    assert train_res.best_checkpoint_path.exists()
    meta = json.loads(train_res.run_metadata_path.read_text(encoding="utf-8"))
    assert meta["pretrained_ocr_weights_used"] is False
    assert meta["model_config"]["profile_id"] == "ottoman_print"
    assert meta["training_config"]["profile_id"] == "ottoman_print"

    # Line & full RTL page CLI inference using arabic_ottoman_rtl_conservative layout.
    test_rec = splits["test"][0]
    line_pred_json = tmp_path / "ota_line_pred.json"
    rc_line = predict_main(
        [
            "--checkpoint",
            str(train_res.best_checkpoint_path),
            "--profile",
            "ottoman_print",
            "--image",
            str(test_rec.resolved_image_path),
            "--device",
            "cpu",
            "--output-json",
            str(line_pred_json),
        ]
    )
    assert rc_line == 0
    line_payload = json.loads(line_pred_json.read_text(encoding="utf-8"))
    assert line_payload["profile_id"] == "ottoman_print"
    assert not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in line_payload["text_raw"])

    test_page_path = exp_dir / test_rec.entry["page_image_rel_path"]
    page_pred_json = tmp_path / "ota_page_pred.json"
    rc_page = predict_main(
        [
            "--checkpoint",
            str(train_res.best_checkpoint_path),
            "--profile",
            "ottoman_print",
            "--page-image",
            str(test_page_path),
            "--device",
            "cpu",
            "--output-json",
            str(page_pred_json),
        ]
    )
    assert rc_page == 0
    page_payload = json.loads(page_pred_json.read_text(encoding="utf-8"))
    assert page_payload["profile_id"] == "ottoman_print"
    assert page_payload["layout_config_name"] == "arabic_ottoman_rtl_conservative"
    assert page_payload["line_count"] == 4

    # Full stratified evaluation + recipe comparison + Ottoman specialist gallery + HTML preview.
    rep_dir = tmp_path / "ota_reports"
    ev_report = evaluate_checkpoint_on_manifest(
        checkpoint_path=train_res.best_checkpoint_path,
        manifest_path=art.manifest_path,
        data_root=exp_dir,
        document_metadata_path=art.document_metadata_path,
        split_name="test",
        primary_recipe="no_preprocessing",
        compare_recipes=[
            "no_preprocessing",
            "ottoman_print_line_grayscale_contrast",
            "ottoman_print_line_adaptive_binarize",
        ],
        device=torch.device("cpu"),
        output_dir=rep_dir,
    )
    assert (rep_dir / "evaluation_report.json").exists()
    assert (rep_dir / "error_analysis_report.md").exists()
    assert (rep_dir / "human_reviewed_ottoman_error_gallery.md").exists()
    assert (rep_dir / "rtl_predictions_preview.html").exists()
    assert ev_report["is_ottoman_print"] is True
    assert "by_printing_period" in ev_report["grouped_raw_metrics"]
    assert "by_orthographic_pointing_regime" in ev_report["grouped_raw_metrics"]
    assert "ottoman_specialist_analysis" in ev_report

    # Controlled comparison against tiny modern & historical Arabic checkpoints.
    mod_cs = CharacterSet.for_profile("ar_modern_print")
    mod_cfg = CRNNModelConfig.from_template_and_charset(DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", mod_cs)
    mod_ckpt = tmp_path / "mod_tiny.pt"
    save_model_checkpoint(mod_ckpt, model=CRNNRecognizer(mod_cfg), charset=mod_cs)

    hist_cs = CharacterSet.for_profile("ar_historical_print")
    hist_cfg = CRNNModelConfig.from_template_and_charset(DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", hist_cs)
    hist_ckpt = tmp_path / "hist_tiny.pt"
    save_model_checkpoint(hist_ckpt, model=CRNNRecognizer(hist_cfg), charset=hist_cs)

    cmp_dir = tmp_path / "controlled_cmp"
    cmp_rep = run_controlled_ottoman_vs_arabic_comparison(
        ottoman_checkpoint=train_res.best_checkpoint_path,
        modern_arabic_checkpoint=mod_ckpt,
        historical_arabic_checkpoint=hist_ckpt,
        ottoman_manifest=art.manifest_path,
        data_root=exp_dir,
        document_metadata_path=art.document_metadata_path,
        split_name="test",
        device=torch.device("cpu"),
        output_dir=cmp_dir,
    )
    assert (cmp_dir / "controlled_ottoman_vs_arabic_report.md").exists()
    assert cmp_rep["evaluated_line_count"] == len(splits["test"])
    assert "ar_historical_print" in cmp_rep["models"]

    # Non-regression checks: Ottoman recognizer rejects LTR layout; Arabic & Turkish charsets remain isolated.
    ota_recognizer = LineRecognizer.from_checkpoint(
        train_res.best_checkpoint_path,
        device="cpu",
        expected_profile_id="ottoman_print",
    )
    with pytest.raises(ProfileMismatchError):
        recognize_page_image(
            test_page_path,
            ota_recognizer,
            layout_config=LayoutConfig(
                config_name="wrong_ltr",
                profile_id="tr_latin_print",
                reading_direction=ReadingDirection.LTR,
            ),
        )
    tr_cs = CharacterSet.for_profile("tr_latin_print")
    assert tr_cs.reading_direction == "ltr"
    assert tr_cs.contains_char("İ") and not tr_cs.contains_char("پ")
    assert not mod_cs.contains_char("پ") and not mod_cs.contains_char("ڭ")
    assert not hist_cs.contains_char("پ") and not hist_cs.contains_char("ڭ")
