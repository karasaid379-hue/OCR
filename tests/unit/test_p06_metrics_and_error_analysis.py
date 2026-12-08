"""Unit tests for Phase P06 from-scratch CER/WER metrics and grouped error analysis."""

from __future__ import annotations

import pytest

from src.evaluation import (
    build_error_analysis_report,
    build_evaluated_line_sample,
    compute_edit_alignment,
    compute_line_metrics,
    evaluate_line_predictions,
    render_error_analysis_markdown,
)


def test_wagner_fischer_alignment_invariants_and_edge_cases() -> None:
    # Exact match
    al_eq = compute_edit_alignment(tuple("İlim"), tuple("İlim"))
    assert al_eq.distance == 0
    assert al_eq.substitutions == 0
    assert al_eq.deletions == 0
    assert al_eq.insertions == 0
    assert al_eq.matches == 4

    # Known hand-calculated example: "kitap" (5) -> "kıtaplar" (8): 1 sub (i->ı), 3 ins (l,a,r) => d=4
    al_ins = compute_edit_alignment(tuple("kitap"), tuple("kıtaplar"))
    assert al_ins.distance == 4
    assert al_ins.substitutions == 1
    assert al_ins.deletions == 0
    assert al_ins.insertions == 3
    assert al_ins.matches == 4
    assert al_ins.substitutions + al_ins.deletions + al_ins.matches == al_ins.ref_length
    assert al_ins.substitutions + al_ins.insertions + al_ins.matches == al_ins.hyp_length
    assert al_ins.substitutions + al_ins.deletions + al_ins.insertions == al_ins.distance

    # Deletions + substitutions: "İstanbul" (8) -> "stanbl" (6): 2 del (İ, u)
    al_del = compute_edit_alignment(tuple("İstanbul"), tuple("stanbl"))
    assert al_del.distance == 2
    assert al_del.deletions == 2
    assert al_del.substitutions == 0
    assert al_del.insertions == 0
    assert al_del.matches == 6

    # CER > 1.0 when insertions exceed reference length: "ab" -> "abcdef" => 4/2 = 2.0
    m_gt1 = compute_line_metrics("ab", "abcdef")
    assert m_gt1.cer == pytest.approx(2.0)
    assert not m_gt1.exact_match

    # Empty reference edge case
    m_empty = compute_line_metrics("", "")
    assert m_empty.cer == 0.0
    assert m_empty.wer == 0.0
    assert m_empty.exact_match


def test_turkish_dotted_dotless_i_and_raw_vs_normalized_separation() -> None:
    # Confusing İ/I or ı/i or ş/s must NEVER be forgiven in raw or tr_latin_norm_v1 metrics.
    sample_tr = build_evaluated_line_sample(
        line_id="l1",
        document_id="doc_a",
        source_id="src_1",
        page_id="p1",
        profile_id="tr_latin_print",
        ref_text_raw="İlim  ve  Işık",
        pred_text_raw="Ilim ve Iştk",
        font_style="arial",
        scan_quality="clean_300dpi",
        measured_contrast_range=220.0,
    )
    assert not sample_tr.raw_metrics.exact_match
    # Raw has extra double spaces in ref vs single spaces in pred; norm collapses whitespace while preserving İ vs I and ı vs t.
    assert sample_tr.ref_text_normalized == "İlim ve Işık"
    assert sample_tr.pred_text_normalized == "Ilim ve Iştk"
    assert sample_tr.normalized_metrics.char_alignment.substitutions == 2  # İ->I, ı->t
    assert sample_tr.normalized_metrics.cer == pytest.approx(2 / 12)
    assert sample_tr.raw_metrics.cer > sample_tr.normalized_metrics.cer

    # NFD combining acute/dotless vs NFC canonical Turkish must normalize identically in normalized view only
    sample_nfc = build_evaluated_line_sample(
        line_id="l2",
        document_id="doc_b",
        source_id="src_2",
        page_id="p2",
        profile_id="tr_latin_print",
        ref_text_raw="İlim",
        pred_text_raw="I\u0307lim",  # NFD 'I' + combining dot above
        font_style="times",
        scan_quality="degraded_low_contrast_blur",
        measured_contrast_range=95.0,
    )
    assert not sample_nfc.raw_metrics.exact_match
    assert sample_nfc.normalized_metrics.exact_match

    ev = evaluate_line_predictions([sample_tr, sample_nfc])
    assert "doc_a" in ev["per_document"] and "doc_b" in ev["per_document"]
    assert "src_1" in ev["per_source"] and "src_2" in ev["per_source"]
    assert ev["overall"]["raw"]["micro_cer"] > ev["overall"]["normalized"]["micro_cer"]

    report = build_error_analysis_report([sample_tr, sample_nfc], split_name="test")
    conf_pairs = {(c["ref"], c["pred"]): c["count"] for c in report["character_errors"]["turkish_specific_confusions"]}
    assert conf_pairs[("İ", "I")] >= 1
    assert "clean_300dpi" in report["grouped_raw_metrics"]["by_scan_quality"]
    assert "degraded_low_contrast_blur" in report["grouped_raw_metrics"]["by_scan_quality"]
    md = render_error_analysis_markdown(report)
    assert "Turkish-Specific & Character-Level Confusions" in md
    assert "Per-Document & Per-Source Results" in md
