"""End-to-end Phase P06 integration test: dataset -> validation -> train -> reload -> infer -> evaluate."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

from scripts.evaluate_line_ocr import evaluate_checkpoint_on_manifest
from scripts.predict_line_ocr import main as predict_main
from scripts.train_line_ocr import run_training_from_args
from src.datasets import prepare_tr_synthetic_experiment, validate_split_manifest_for_training
from src.model import DEFAULT_MODELS_DIR, CharacterSet, CRNNModelConfig
from src.training import DEFAULT_TRAINING_CONFIGS_DIR


def test_p06_tr_latin_end_to_end_pipeline(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp"
    art = prepare_tr_synthetic_experiment(
        exp_dir, num_documents=5, pages_per_document=1, lines_per_page=4, seed=42
    )
    charset = CharacterSet.for_profile("tr_latin_print")
    mcfg = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", charset
    )
    val_report, splits = validate_split_manifest_for_training(
        art.manifest_path,
        data_root=exp_dir,
        expected_profile_id="tr_latin_print",
        charset=charset,
        model_config=mcfg,
    )
    assert val_report.total_lines == 20
    assert len(splits["test"]) >= 4

    run_dir = tmp_path / "run"
    train_res = run_training_from_args(
        config_path=DEFAULT_TRAINING_CONFIGS_DIR / "tr_latin_print_smoke_v1.json",
        manifest_path=art.manifest_path,
        data_root=exp_dir,
        output_dir=run_dir,
        device_name="cpu",
        epochs_override=3,
        verbose=False,
    )
    assert train_res.best_checkpoint_path.exists()

    # Run predict_line_ocr CLI on a held-out test line crop and a held-out test page
    test_rec = splits["test"][0]
    line_pred_json = tmp_path / "line_pred.json"
    rc_line = predict_main(
        [
            "--checkpoint",
            str(train_res.best_checkpoint_path),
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
    assert line_payload["profile_id"] == "tr_latin_print"

    test_page_path = exp_dir / test_rec.entry["page_image_rel_path"]
    page_pred_json = tmp_path / "page_pred.json"
    rc_page = predict_main(
        [
            "--checkpoint",
            str(train_res.best_checkpoint_path),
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
    assert page_payload["line_count"] == 4
    assert all(len(ln["bbox"]) == 4 for ln in page_payload["lines"])

    # Run evaluation + recipe comparison on held-out test split
    rep_dir = tmp_path / "reports"
    ev_report = evaluate_checkpoint_on_manifest(
        checkpoint_path=train_res.best_checkpoint_path,
        manifest_path=art.manifest_path,
        data_root=exp_dir,
        document_metadata_path=art.document_metadata_path,
        split_name="test",
        primary_recipe="no_preprocessing",
        compare_recipes=["no_preprocessing", "tr_latin_line_clean", "tr_latin_line_otsu"],
        device=torch.device("cpu"),
        output_dir=rep_dir,
    )
    assert (rep_dir / "evaluation_report.json").exists()
    assert (rep_dir / "error_analysis_report.md").exists()
    assert ev_report["evaluation"]["overall"]["raw"]["line_count"] == len(splits["test"])
    assert ev_report["page_segmentation_comparison"]["line_count_delta"] == 0
    assert set(ev_report["grouped_raw_metrics"]["by_preprocessing_recipe"].keys()) == {
        "no_preprocessing",
        "tr_latin_line_clean",
        "tr_latin_line_otsu",
    }
