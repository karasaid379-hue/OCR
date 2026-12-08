"""Unit tests for Phase P08 6-axis historical stratification, policy error gallery, and comparison."""

from __future__ import annotations

from pathlib import Path

import torch

from src.datasets.ar_historical_synthetic_corpus import prepare_ar_historical_synthetic_experiment
from src.evaluation import (
    build_error_analysis_report,
    build_evaluated_line_sample,
    build_historical_error_gallery,
    classify_historical_line_against_policy,
    evaluate_line_predictions,
    render_controlled_comparison_markdown,
    render_error_analysis_markdown,
    render_historical_error_gallery_markdown,
    run_controlled_historical_vs_modern_comparison,
)
from src.model import DEFAULT_MODELS_DIR, CharacterSet, CRNNModelConfig, CRNNRecognizer, save_model_checkpoint


def test_historical_6_axis_stratification_and_policy_error_gallery() -> None:
    s_exact = build_evaluated_line_sample(
        line_id="l1",
        document_id="d1",
        source_id="src_bulaq",
        page_id="p1",
        profile_id="ar_historical_print",
        ref_text_raw="هٰذَا كِتَابٌ٭",
        pred_text_raw="هٰذَا كِتَابٌ٭",
        normalization_policy_id="ar_historical_norm_v1",
        font_style="historical_bulaq_naskh",
        scan_quality="clean_archival_300dpi",
        printing_period="19th_c_early_movable_type_1820_1880",
        printing_region="cairo_bulaq",
        damage_level="low",
        diacritics_status="present",
    )
    s_nfc = build_evaluated_line_sample(
        line_id="l2",
        document_id="d1",
        source_id="src_bulaq",
        page_id="p1",
        profile_id="ar_historical_print",
        ref_text_raw="مُحَم\u0651\u064eدٌ",
        pred_text_raw="مُحَم\u064e\u0651دٌ",
        normalization_policy_id="ar_historical_norm_v1",
        font_style="historical_bulaq_naskh",
        scan_quality="clean_archival_300dpi",
        printing_period="19th_c_early_movable_type_1820_1880",
        printing_region="cairo_bulaq",
        damage_level="low",
        diacritics_status="present",
    )
    s_diac = build_evaluated_line_sample(
        line_id="l3",
        document_id="d2",
        source_id="src_litho",
        page_id="p2",
        profile_id="ar_historical_print",
        ref_text_raw="كَتَبَ كـتـابًا",
        pred_text_raw="كتب كتابا",
        normalization_policy_id="ar_historical_norm_v1",
        font_style="lithograph_dense_naskh",
        scan_quality="aged_yellowed_foxing",
        printing_period="late_19th_c_lithograph_1870_1910",
        printing_region="cairo_istanbul_lithograph",
        damage_level="moderate",
        diacritics_status="present",
    )
    s_variant = build_evaluated_line_sample(
        line_id="l4",
        document_id="d3",
        source_id="src_maghreb",
        page_id="p3",
        profile_id="ar_historical_print",
        ref_text_raw="الڢصل و ٮَ",
        pred_text_raw="الفصل و بَ",
        normalization_policy_id="ar_historical_norm_v1",
        font_style="maghrebi_early_print",
        scan_quality="ink_bleed_and_damaged_impression",
        printing_period="late_19th_c_maghrebi_print_1880_1920",
        printing_region="fez_maghreb",
        damage_level="severe",
        diacritics_status="partial",
    )
    s_err = build_evaluated_line_sample(
        line_id="l5",
        document_id="d3",
        source_id="src_maghreb",
        page_id="p3",
        profile_id="ar_historical_print",
        ref_text_raw="العلم القديم",
        pred_text_raw="الملم الجديد",
        normalization_policy_id="ar_historical_norm_v1",
        font_style="maghrebi_early_print",
        scan_quality="ink_bleed_and_damaged_impression",
        printing_period="late_19th_c_maghrebi_print_1880_1920",
        printing_region="fez_maghreb",
        damage_level="severe",
        diacritics_status="absent",
    )

    assert classify_historical_line_against_policy(s_exact)[0] == "exact_diplomatic_match"
    assert classify_historical_line_against_policy(s_nfc)[0] == "policy_compliant_nfc_or_spacing_equivalence"
    assert classify_historical_line_against_policy(s_diac)[0] == "diacritic_or_tatweel_difference_only"
    assert classify_historical_line_against_policy(s_variant)[0] == "historical_orthographic_or_archaic_variant_confusion"
    assert classify_historical_line_against_policy(s_err)[0] == "true_visual_recognition_error"

    samples = [s_exact, s_nfc, s_diac, s_variant, s_err]
    ev = evaluate_line_predictions(samples, normalization_policy_id="ar_historical_norm_v1")
    assert "search_historical_archaic_folded" in ev["arabic_tokenization_diagnostics"]

    report = build_error_analysis_report(
        samples, split_name="test", normalization_policy_id="ar_historical_norm_v1"
    )
    grouped = report["grouped_raw_metrics"]
    assert set(grouped["by_printing_period"].keys()) == {
        "19th_c_early_movable_type_1820_1880",
        "late_19th_c_lithograph_1870_1910",
        "late_19th_c_maghrebi_print_1880_1920",
    }
    assert set(grouped["by_damage_level"].keys()) == {"low", "moderate", "severe"}
    assert set(grouped["by_diacritic_density"].keys()) == {
        "unvocalized_0.00",
        "sparse_0.01_to_0.25",
        "dense_gt_0.25",
    }
    assert "ar_historical_print_v1" in report["root_cause_analysis"]["charset_problems"]["assessment"]

    md = render_error_analysis_markdown(report)
    assert "Phase P08 Historical Arabic" in md
    assert "Error Breakdown by Printing Period" in md
    assert "Error Breakdown by Damage Level" in md
    assert "Error Breakdown by Diacritic Density" in md

    gallery = build_historical_error_gallery(samples)
    assert gallery["category_counts"]["historical_orthographic_or_archaic_variant_confusion"] == 1
    gallery_md = render_historical_error_gallery_markdown(gallery, split_name="test")
    assert "Historical Orthographic & Archaic Variant Confusions" in gallery_md


def test_controlled_comparison_handles_modern_oov_archaic_chars_cleanly(tmp_path: Path) -> None:
    exp_dir = tmp_path / "hist_exp"
    art = prepare_ar_historical_synthetic_experiment(
        exp_dir, num_documents=4, pages_per_document=1, lines_per_page=4, seed=42
    )
    hist_cs = CharacterSet.for_profile("ar_historical_print")
    hist_cfg = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", hist_cs
    )
    hist_ckpt = tmp_path / "hist.pt"
    save_model_checkpoint(hist_ckpt, model=CRNNRecognizer(hist_cfg), charset=hist_cs)

    mod_cs = CharacterSet.for_profile("ar_modern_print")
    mod_cfg = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", mod_cs
    )
    mod_ckpt = tmp_path / "mod.pt"
    save_model_checkpoint(mod_ckpt, model=CRNNRecognizer(mod_cfg), charset=mod_cs)

    rep_dir = tmp_path / "cmp"
    report = run_controlled_historical_vs_modern_comparison(
        historical_checkpoint=hist_ckpt,
        modern_checkpoint=mod_ckpt,
        historical_manifest=art.manifest_path,
        data_root=exp_dir,
        document_metadata_path=art.document_metadata_path,
        split_name="test",
        device=torch.device("cpu"),
        output_dir=rep_dir,
    )
    assert set(report["archaic_chars_absent_from_modern_vocab"]) == {"ٮ", "ٯ", "ڢ", "ڧ", "٭"}
    assert "ar_historical_print" in report["models"]
    assert "ar_modern_print" in report["models"]
    md = render_controlled_comparison_markdown(report)
    assert "Isolating Vocabulary Boundary" in md
    assert (rep_dir / "controlled_comparison_report.json").exists()
    assert (rep_dir / "controlled_comparison_report.md").exists()
    assert (rep_dir / "controlled_comparison_rtl_preview.html").exists()
