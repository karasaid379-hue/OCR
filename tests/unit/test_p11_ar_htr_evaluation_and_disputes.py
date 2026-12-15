"""Unit tests for Phase P11 Arabic HTR stratified evaluation, metrics separation, and disputed GT review."""

from __future__ import annotations

from src.evaluation import (
    REDACTED_PLACEHOLDER,
    build_ar_htr_dispute_and_failure_gallery,
    build_ar_htr_stratified_report,
    build_error_analysis_report,
    build_evaluated_line_sample,
    classify_ar_htr_line_error_type,
    render_ar_htr_dispute_gallery_markdown,
    render_ar_htr_stratified_markdown,
    render_error_analysis_markdown,
)


def _sample(
    line_id: str,
    *,
    writer_id: str = "writer_01",
    style: str = "ar_naskh",
    source_id: str = "src_naskh",
    tradition: str = "mashriqi_naskh_codex",
    scan_quality: str = "clean_300dpi",
    ref: str = "كِتَابُ الْعِلْمِ",
    pred: str = "كِتَابُ الْعِلْمِ",
    legibility: str = "clear",
    conf: str = "high",
    dispute_status: str = "none",
    cands: tuple[str, ...] = (),
    acl: str = "public_open",
):
    return build_evaluated_line_sample(
        line_id=line_id,
        document_id=f"doc_{writer_id}",
        source_id=source_id,
        page_id=f"page_{writer_id}",
        profile_id="ar_handwritten",
        ref_text_raw=ref,
        pred_text_raw=pred,
        normalization_policy_id="ar_historical_norm_v1",
        confidence=0.88,
        font_style=style,
        scan_quality=scan_quality,
        diacritics_status="present",
        writer_id=writer_id,
        handwriting_style=style,
        source_tradition=tradition,
        manuscript_type="codex_treatise",
        document_type="codex_treatise",
        legibility=legibility,
        transcription_confidence=conf,
        dispute_status=dispute_status,
        disputed_candidate_readings=cands,
        access_control_policy=acl,
    )


def test_p11_metrics_separate_raw_diacritic_sensitive_vs_search_and_breakdowns() -> None:
    samples = [
        # Exact match
        _sample("l1", writer_id="writer_01", style="ar_naskh", scan_quality="clean_300dpi"),
        # Diacritic-only difference (raw CER > 0, search CER == 0)
        _sample(
            "l2",
            writer_id="writer_02",
            style="ar_naskh",
            scan_quality="aged_parchment",
            ref="فَصْلٌ فِي الْعِلْمِ",
            pred="فصل في العلم",
        ),
        # Maghrebi pointing difference (raw > 0, historical-folded search == 0)
        _sample(
            "l3",
            writer_id="writer_03",
            style="ar_maghrebi",
            source_id="src_maghrebi",
            tradition="maghrebi_codex",
            scan_quality="faded_ink",
            ref="ڢَصْلٌ ڢِي الْڢِقْهِ",
            pred="فصل في الفقه",
            legibility="partly_legible",
            conf="medium",
        ),
        # Disputed GT line
        _sample(
            "l4",
            writer_id="writer_04",
            style="ar_ruqah",
            source_id="src_ruqah",
            tradition="epistolary_ruqah",
            ref="ڢي سَنَةِ ١٣١٠ اهـ.",
            pred="في سنة ١٣١٠ اهـ.",
            dispute_status="disputed_pending_adjudication",
            cands=("ڢي سَنَةِ ١٣١٠ اهـ.", "في سَنَةِ ١٣١٠ اهـ."),
        ),
    ]

    report = build_error_analysis_report(
        samples,
        split_name="test",
        normalization_policy_id="ar_historical_norm_v1",
        experiment_kind="real_ar_htr_test",
    )
    assert report["is_ar_htr"] is True
    assert report["is_historical_arabic"] is False

    ev = report["evaluation"]
    assert ev["overall"]["raw"]["micro_cer"] > ev["overall"]["search_diacritic_insensitive"]["micro_cer"]
    assert (
        ev["arabic_tokenization_diagnostics"]["search_historical_archaic_folded"]["micro_cer"]
        < ev["overall"]["raw"]["micro_cer"]
    )
    assert "ar_htr_diplomatic_v1" in ev["metrics_definition"]["raw_metric_policy"]

    grouped = report["grouped_raw_metrics"]
    for axis in (
        "by_writer",
        "by_handwriting_style",
        "by_source_tradition",
        "by_scan_quality",
        "by_line_length",
        "by_legibility",
        "by_manuscript_type",
        "by_dispute_status",
    ):
        assert axis in grouped and len(grouped[axis]) >= 1

    strat = build_ar_htr_stratified_report(samples, experiment_kind="real_ar_htr_test")
    assert strat["style_support_matrix"]["ar_thuluth"]["support_label"] == "unsupported"
    assert strat["style_support_matrix"]["ar_ruqah"]["support_label"] == "experimental"
    assert classify_ar_htr_line_error_type(samples[3])[0] == "disputed_ground_truth"

    md = render_error_analysis_markdown(report)
    strat_md = render_ar_htr_stratified_markdown(strat, split_name="test")
    assert "Phase P11 Arabic Handwritten (HTR)" in md
    assert "Style Support Status Matrix" in strat_md


def test_p11_dispute_gallery_and_privacy_redaction() -> None:
    samples = [
        _sample(
            "l_priv",
            writer_id="writer_priv_01",
            ref="مَكْتُوبٌ سِرِّيٌّ",
            pred="مكتوب سرى",
            dispute_status="disputed_pending_adjudication",
            cands=("مَكْتُوبٌ سِرِّيٌّ", "مَكْتُوبٌ سِرِّيّ"),
            acl="private_access_controlled",
        ),
    ]
    gallery = build_ar_htr_dispute_and_failure_gallery(
        samples,
        crop_paths_by_line={("doc_writer_priv_01", "page_writer_priv_01", "l_priv"): "crops/secret.png"},
    )
    assert gallery["has_non_public_redactions"] is True
    assert gallery["error_type_counts"]["disputed_ground_truth"] == 1
    entry = gallery["entries_by_category"]["disputed_ground_truth"][0]
    assert entry["ref_text_raw"] == REDACTED_PLACEHOLDER
    assert entry["pred_text_raw"] == REDACTED_PLACEHOLDER
    assert entry["crop_rel_path"] == REDACTED_PLACEHOLDER
    assert entry["disputed_candidate_readings"] == [REDACTED_PLACEHOLDER]
    md = render_ar_htr_dispute_gallery_markdown(gallery, split_name="test")
    assert "Human-Review Procedure for Disputed Ground Truth" in md
    assert "مَكْتُوبٌ" not in md
