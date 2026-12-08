"""Unit tests for Phase P10 HTR evaluation, error typing, banners, redaction, and P09 label fix."""

from __future__ import annotations

from src.evaluation import (
    REDACTED_PLACEHOLDER,
    build_error_analysis_report,
    build_evaluated_line_sample,
    build_htr_ambiguity_gallery,
    build_htr_stratified_report,
    classify_htr_line_error_type,
    render_error_analysis_markdown,
    render_htr_ambiguity_gallery_markdown,
    render_htr_stratified_markdown,
)


def _sample(
    *,
    line_id: str,
    writer_id: str = "writer_01",
    legibility: str = "clear",
    confidence: str = "high",
    ref: str = "مکتوب عثمانى",
    pred: str = "مکتوب عثمانى",
    acl: str = "public_open",
    doc_type: str = "mektup",
    abbrev: bool = False,
):
    return build_evaluated_line_sample(
        line_id=line_id,
        document_id="doc_01",
        source_id="src_01",
        page_id="page_01",
        profile_id="ottoman_handwritten",
        ref_text_raw=ref,
        pred_text_raw=pred,
        normalization_policy_id="ottoman_norm_v1",
        writer_id=writer_id,
        handwriting_style="ottoman_rika",
        document_type=doc_type,
        legibility=legibility,
        transcription_confidence=confidence,
        contains_abbreviation=abbrev,
        access_control_policy=acl,
    )


def test_p10_htr_report_never_mislabels_phase_p09_and_stratifies_properly() -> None:
    samples = [
        _sample(line_id="l1", writer_id="writer_01", legibility="clear", confidence="high", ref="مکتوب اول", pred="مکتوب اول"),
        _sample(line_id="l2", writer_id="writer_01", legibility="clear", confidence="high", ref="دولت علیہ", pred="دولت علبہ", doc_type="arzuhal"),
        _sample(line_id="l3", writer_id="writer_02", legibility="difficult", confidence="medium", ref="تذکرۀ رسمی", pred="تذکره رسی", abbrev=True),
        _sample(line_id="l4", writer_id="writer_02", legibility="partly_legible", confidence="low", ref="[[UNCERTAIN:سلام]]", pred="سلام"),
    ]
    assert classify_htr_line_error_type(samples[0])[0] == "exact_match"
    assert classify_htr_line_error_type(samples[1])[0] == "recognition_error"
    assert classify_htr_line_error_type(samples[2])[0] == "ambiguous_handwriting"
    assert classify_htr_line_error_type(samples[3])[0] == "uncertain_ground_truth"

    audit = {
        "writer_regime": "writer_seen_document_disjoint",
        "is_writer_disjoint": False,
        "banner_text": "WRITER-SEEN SPLIT WARNING: writer_01 overlaps.",
        "experiment_kind": "synthetic_pseudo_handwriting_pipeline_validation_not_real_htr",
    }
    report = build_error_analysis_report(
        samples,
        split_name="test",
        normalization_policy_id="ottoman_norm_v1",
        writer_split_audit=audit,
        experiment_kind="synthetic_pseudo_handwriting_pipeline_validation_not_real_htr",
    )
    assert report["is_ottoman_htr"] is True
    assert report["is_ottoman_print"] is False
    md = render_error_analysis_markdown(report)
    assert "Phase P10 Ottoman Turkish Handwritten (HTR)" in md
    assert "Phase P09 Ottoman Turkish Printed (Matbu)" not in md
    assert "WRITER-SEEN" in md
    assert "SYNTHETIC PSEUDO-HANDWRITING" in md

    strat = build_htr_stratified_report(samples, writer_split_audit=audit)
    assert set(strat["stratified_metrics"]["by_writer"]) == {"writer_01", "writer_02"}
    assert set(strat["stratified_metrics"]["by_legibility"]) == {"clear", "partly_legible", "difficult"}
    assert set(strat["stratified_metrics"]["by_document_type"]) == {"arzuhal", "mektup"}
    strat_md = render_htr_stratified_markdown(strat, split_name="test")
    assert "WRITER-SEEN" in strat_md

    gal = build_htr_ambiguity_gallery(samples, writer_split_audit=audit)
    assert gal["review_state"] == "awaiting_human_review"
    gal_md = render_htr_ambiguity_gallery_markdown(gal, split_name="test")
    assert "awaiting_human_review" in gal_md
    assert "human-reviewed" not in gal_md.lower()


def test_p10_private_source_redaction_strips_text_and_paths() -> None:
    priv_samples = [
        _sample(
            line_id="l_priv",
            writer_id="writer_priv_01",
            ref="سرى خاص جدا",
            pred="سرى خاص",
            acl="private_access_controlled",
        )
    ]
    report = build_error_analysis_report(priv_samples, normalization_policy_id="ottoman_norm_v1")
    for ex in report["examples"]["incorrect_examples"]:
        assert ex["ref_text_raw"] == REDACTED_PLACEHOLDER
        assert ex["pred_text_raw"] == REDACTED_PLACEHOLDER
    assert report["examples"]["correct_word_examples"] == []

    gal = build_htr_ambiguity_gallery(
        priv_samples, crop_paths_by_line={("doc_01", "page_01", "l_priv"): "crops/secret.png"}
    )
    entry = gal["entries_by_category"]["recognition_error"][0]
    assert entry["ref_text_raw"] == REDACTED_PLACEHOLDER
    assert entry["pred_text_raw"] == REDACTED_PLACEHOLDER
    assert entry["crop_rel_path"] == REDACTED_PLACEHOLDER
    assert "سرى خاص" not in render_htr_ambiguity_gallery_markdown(gal)
