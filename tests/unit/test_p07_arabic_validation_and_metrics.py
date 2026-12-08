"""Unit tests for Phase P07 Arabic dataset validation, diacritic metrics, and Arabic error analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.datasets import prepare_ar_synthetic_experiment, validate_split_manifest_for_training
from src.evaluation import (
    build_error_analysis_report,
    build_evaluated_line_sample,
    evaluate_line_predictions,
    render_error_analysis_markdown,
    tokenize_words_arabic_punctuation_detached,
)
from src.model import (
    DEFAULT_MODELS_DIR,
    CharacterSet,
    CRNNModelConfig,
    ProfileMismatchError,
    ProfileNotTrainableError,
    UnknownCharacterError,
)


def test_arabic_dataset_validation_audits_diacritics_nfc_and_rejects_foreign_chars(
    tmp_path: Path,
) -> None:
    exp_dir = tmp_path / "ar_exp"
    art = prepare_ar_synthetic_experiment(
        exp_dir, num_documents=4, pages_per_document=1, lines_per_page=4, seed=42
    )
    ar_cs = CharacterSet.for_profile("ar_modern_print")
    mcfg = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_base_v1.json", ar_cs
    )

    report, splits = validate_split_manifest_for_training(
        art.manifest_path,
        data_root=exp_dir,
        expected_profile_id="ar_modern_print",
        charset=ar_cs,
        model_config=mcfg,
    )
    assert report.profile_id == "ar_modern_print"
    assert report.reading_direction == "rtl"
    assert report.total_lines == 16
    assert report.excluded_records_count >= 1
    assert sum(len(v) for v in splits.values()) == 16
    assert "hamza_and_alef_variants" in report.arabic_char_group_counts
    assert "harakat_diacritics" in report.arabic_char_group_counts
    assert report.unicode_combining_audit["non_nfc_lines"] == 0
    assert report.diacritics_distribution["metadata_mismatch_count"] == 0

    base_manifest = json.loads(art.manifest_path.read_text(encoding="utf-8"))

    # 1. Wrong profile mismatch (Turkish expected against Arabic manifest)
    with pytest.raises(ProfileMismatchError):
        validate_split_manifest_for_training(
            art.manifest_path, data_root=exp_dir, expected_profile_id="tr_latin_print"
        )

    # 2. Specialist Quran profile remains blocked
    with pytest.raises(ProfileNotTrainableError):
        CharacterSet.for_profile("quran_mushaf_future")

    # 3. Ottoman/Persian character 'پ' rejected in ar_modern_print
    bad_ota = json.loads(json.dumps(base_manifest))
    bad_ota["splits"]["train"][0]["text_raw"] = "پاشا"
    bad_ota_path = tmp_path / "bad_ota.json"
    bad_ota_path.write_text(json.dumps(bad_ota, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(UnknownCharacterError):
        validate_split_manifest_for_training(
            bad_ota_path, data_root=exp_dir, expected_profile_id="ar_modern_print", charset=ar_cs, model_config=mcfg
        )

    # 4. Non-NFC combining order (shadda before fatha) and diacritics_status mismatch emit warnings without mutating text_raw
    warn_man = json.loads(json.dumps(base_manifest))
    warn_man["splits"]["train"][0]["text_raw"] = "\u0645\u064f\u062d\u064e\u0645\u0651\u064e\u062f\u064c"  # shadda before fatha
    warn_man["splits"]["train"][0]["diacritics_status"] = "absent"
    warn_path = tmp_path / "warn_nfc.json"
    warn_path.write_text(json.dumps(warn_man, ensure_ascii=False), encoding="utf-8")
    warn_rep, _ = validate_split_manifest_for_training(
        warn_path, data_root=exp_dir, expected_profile_id="ar_modern_print", charset=ar_cs, model_config=mcfg
    )
    assert warn_rep.unicode_combining_audit["non_nfc_lines"] == 1
    assert warn_rep.unicode_combining_audit["shadda_before_vowel_lines"] == 1
    assert warn_rep.diacritics_distribution["metadata_mismatch_count"] >= 1
    assert any("non-NFC" in w for w in warn_rep.warnings)


def test_arabic_evaluation_separates_raw_vs_search_and_classifies_errors() -> None:
    # Sample 1: Dot confusion (ب->ت), hamza confusion (أ->ا), and dropped haraka; search matches alef/diacritics differently.
    s1 = build_evaluated_line_sample(
        line_id="l1",
        document_id="doc_ar_1",
        source_id="src_ar",
        page_id="p1",
        profile_id="ar_modern_print",
        ref_text_raw="كَتَبَ أَحْمَدُ",
        pred_text_raw="كتت احمد",
        normalization_policy_id="ar_standard_norm_v1",
        diacritics_status="present",
    )
    assert s1.raw_metrics.cer > (s1.search_metrics.cer if s1.search_metrics else 0.0)

    # Sample 2: Combining-order mismatch ONLY (non-NFC reference shadda+fatha vs NFC prediction fatha+shadda).
    s2 = build_evaluated_line_sample(
        line_id="l2",
        document_id="doc_ar_1",
        source_id="src_ar",
        page_id="p1",
        profile_id="ar_modern_print",
        ref_text_raw="مُحَم\u0651\u064eدٌ",
        pred_text_raw="مُحَم\u064e\u0651دٌ",
        normalization_policy_id="ar_standard_norm_v1",
        diacritics_status="present",
    )
    assert not s2.raw_metrics.exact_match
    assert s2.normalized_metrics.exact_match

    # Sample 3: Preserve ة vs ه and ى vs ي strictly in BOTH raw and search metrics!
    s3 = build_evaluated_line_sample(
        line_id="l3",
        document_id="doc_ar_2",
        source_id="src_ar",
        page_id="p2",
        profile_id="ar_modern_print",
        ref_text_raw="مَدْرَسَةٌ عَلَى سَلْمَى",
        pred_text_raw="مَدْرَسَهٌ عَلِي سَلْمَي",
        normalization_policy_id="ar_standard_norm_v1",
        diacritics_status="present",
    )
    assert s3.search_metrics is not None
    assert s3.search_metrics.cer > 0.0  # ة!=ه and ى!=ي never silently collapsed!

    ev = evaluate_line_predictions([s1, s2, s3], normalization_policy_id="ar_standard_norm_v1")
    assert "search_diacritic_insensitive" in ev["overall"]
    assert ev["overall"]["raw"]["micro_cer"] > ev["overall"]["search_diacritic_insensitive"]["micro_cer"]
    assert (
        ev["arabic_tokenization_diagnostics"]["alef_and_diacritic_insensitive_search"]["micro_cer"]
        <= ev["overall"]["search_diacritic_insensitive"]["micro_cer"]
    )
    assert tokenize_words_arabic_punctuation_detached("«العِلْمُ»، نَعَمْ؟") == (
        "«",
        "العِلْمُ",
        "»",
        "،",
        "نَعَمْ",
        "؟",
    )

    report = build_error_analysis_report(
        [s1, s2, s3], split_name="test", normalization_policy_id="ar_standard_norm_v1"
    )
    ar = report["arabic_error_analysis"]
    assert ar["model_vs_annotation_inconsistency"]["non_nfc_reference_lines"] == 1
    assert ar["model_vs_annotation_inconsistency"]["combining_order_or_space_only_mismatches"] == 1
    assert len(ar["dot_confusions"]) >= 1
    assert ar["joining_position_error_rates"]["medial"]["ref_count"] > 0

    md = render_error_analysis_markdown(report)
    assert "Phase P07 Arabic" in md
    assert "Joining-Position Error Rates" in md
    assert "Model Errors vs. Ground-Truth / Annotation Inconsistencies" in md
