"""Unit tests for Phase P09 Ottoman specialist confusion analysis, policy gallery, and metrics."""

from __future__ import annotations

from src.evaluation import (
    build_error_analysis_report,
    build_evaluated_line_sample,
    build_ottoman_error_gallery,
    classify_ottoman_line_against_policy,
    collect_ottoman_specialist_confusions,
    evaluate_line_predictions,
    render_error_analysis_markdown,
    render_ottoman_error_gallery_markdown,
)


def _ota_sample(
    line_id: str,
    ref: str,
    pred: str,
    *,
    period: str = "tanzimat_matbu_1839_1876",
    pointing: str = "classical_unpointed_kef",
    damage: str = "low",
):
    return build_evaluated_line_sample(
        line_id=line_id,
        document_id="doc_ota_001",
        source_id="src_ota_001",
        page_id="page_ota_001_p01",
        profile_id="ottoman_print",
        ref_text_raw=ref,
        pred_text_raw=pred,
        normalization_policy_id="ottoman_norm_v1",
        font_style="matbu_nesih_classical",
        scan_quality="clean_archival_300dpi",
        printing_period=period,
        printing_region="istanbul_dersaadet",
        damage_level=damage,
        orthographic_pointing_regime=pointing,
    )


def test_ottoman_policy_gallery_distinguishes_variants_from_visual_errors() -> None:
    exact = _ota_sample("l1", "پاشا چشمهسی", "پاشا چشمهسی")
    nfc_eq = _ota_sample("l2", "دَوْلَت\u064e\u0651", "دَوْلَت\u0651\u064e")
    diac_only = _ota_sample("l3", "مَكْتَبِ سُلْطَانِى", "مكتب سلطانى")
    variant_kef_ye_izafet = _ota_sample("l4", "خزینهٔ کتاب اولدی", "خزینۀ \u06a9تاب اولدي")
    visual_err = _ota_sample("l5", "پاشا چشمه گوزلڭ", "باشا جشمه كوزلك")

    assert classify_ottoman_line_against_policy(exact)[0] == "exact_diplomatic_match"
    assert classify_ottoman_line_against_policy(nfc_eq)[0] == "policy_compliant_nfc_or_spacing_equivalence"
    assert classify_ottoman_line_against_policy(diac_only)[0] == "diacritic_or_tatweel_difference_only"
    assert (
        classify_ottoman_line_against_policy(variant_kef_ye_izafet)[0]
        == "ottoman_typographic_or_orthographic_encoding_variant"
    )
    assert classify_ottoman_line_against_policy(visual_err)[0] == "true_visual_recognition_error"

    gallery = build_ottoman_error_gallery([exact, nfc_eq, diac_only, variant_kef_ye_izafet, visual_err])
    assert gallery["category_counts"]["exact_diplomatic_match"] == 1
    assert gallery["category_counts"]["ottoman_typographic_or_orthographic_encoding_variant"] == 1
    assert gallery["category_counts"]["true_visual_recognition_error"] == 1
    md = render_ottoman_error_gallery_markdown(gallery, split_name="test")
    assert "ottoman_diplomatic_v1" in md
    assert "Ottoman Typographic / Orthographic Encoding Variants" in md


def test_ottoman_specialist_confusions_and_stratified_error_report() -> None:
    samples = [
        _ota_sample("l1", "پاشا چشمه ژورنال", "باشا جشمه زورنال", pointing="late_ottoman_explicit_gef_nef"),
        _ota_sample("l2", "گوزلڭ کتاب اولدی", "كوزلك کتب اولدي", pointing="mixed_transitional_matbu"),
        _ota_sample("l3", "خزینۀ طاغ صو", "خزینه تاغ سو", pointing="classical_unpointed_kef"),
    ]
    spec = collect_ottoman_specialist_confusions(samples)
    assert spec["latin_transliteration_leakage_lines"] == 0
    assert spec["persian_ottoman_three_dot_confusions"]
    assert spec["kef_family_confusions"]
    assert spec["turkish_harmony_consonant_confusions"]

    ev = evaluate_line_predictions(samples, normalization_policy_id="ottoman_norm_v1")
    assert "search_ottoman_canonical_folded" in ev["arabic_tokenization_diagnostics"]
    assert ev["metrics_definition"]["normalized_metric_policy_id"] == "ottoman_norm_v1"

    rep = build_error_analysis_report(samples, split_name="test", normalization_policy_id="ottoman_norm_v1")
    assert rep["is_ottoman_print"] is True
    assert "by_orthographic_pointing_regime" in rep["grouped_raw_metrics"]
    assert "ottoman_specialist_analysis" in rep
    md = render_error_analysis_markdown(rep)
    assert "Phase P09 Ottoman Turkish Printed (Matbu)" in md
    assert "Error Breakdown by Orthographic Pointing Regime" in md
    assert "Ottoman Specialist Confusion Audit" in md
