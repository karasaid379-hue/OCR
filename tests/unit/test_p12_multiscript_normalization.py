"""Unit tests for Phase P12 multi-script normalization, span projection, and cross-script guards."""

from __future__ import annotations

import pytest

from src.search import (
    CROSS_SCRIPT_AUTO_INDEXING_ENABLED,
    SearchGovernanceError,
    build_multitier_text_forms,
    find_tier_matches_with_raw_spans,
    format_highlighted_text,
    guard_no_cross_script_auto_indexing,
    normalize_query_for_profile,
)


def test_turkish_dotted_dotless_i_strict_and_circumflex_broad() -> None:
    raw = "İlim ve Işık ile Hâlâ"
    forms = build_multitier_text_forms(raw, "tr_latin_print")

    # Diplomatic raw & normalized preserve exact case and circumflexes.
    assert forms.text_raw == raw
    assert forms.text_normalized == raw
    assert forms.text_search_strict == "ilim ve ışık ile hâlâ"
    assert forms.text_search_broad == "ilim ve ışık ile hala"

    # Strict: İ -> i, I -> ı (never cross-matched!).
    _, spans_i = find_tier_matches_with_raw_spans(raw, "tr_latin_print", "İLİM", "strict")
    assert len(spans_i) == 1 and spans_i[0].matched_text == "İlim"

    _, spans_wrong_dotless = find_tier_matches_with_raw_spans(raw, "tr_latin_print", "ILIM", "strict")
    assert spans_wrong_dotless == ()

    _, spans_dotless = find_tier_matches_with_raw_spans(raw, "tr_latin_print", "IŞIK", "strict")
    assert len(spans_dotless) == 1 and spans_dotless[0].matched_text == "Işık"

    _, spans_wrong_dotted = find_tier_matches_with_raw_spans(raw, "tr_latin_print", "ışik", "broad")
    assert spans_wrong_dotted == ()

    # Broad folds circumflexes while keeping ı != i.
    assert find_tier_matches_with_raw_spans(raw, "tr_latin_print", "hala", "strict")[1] == ()
    _, spans_broad = find_tier_matches_with_raw_spans(raw, "tr_latin_print", "hala", "broad")
    assert len(spans_broad) == 1 and spans_broad[0].matched_text == "Hâlâ"
    assert forms.text_raw == raw


def test_arabic_harakat_alef_and_ta_marbuta_alif_maksura_safety() -> None:
    raw = "مَدْرَسَةُ الْإِسْلَامِ عَلَى مَعْنًى"
    forms = build_multitier_text_forms(raw, "ar_modern_print")

    assert forms.text_raw == raw
    assert forms.text_normalized == raw
    assert forms.text_search_strict == "مدرسة الإسلام على معنى"
    assert forms.text_search_broad == "مدرسة الاسلام على معنى"

    # Strict matches diacritic-free query while projecting full vocalized raw span (including trailing damma).
    _, raw_spans = find_tier_matches_with_raw_spans(raw, "ar_modern_print", "مدرسة", "strict")
    assert len(raw_spans) == 1
    assert raw_spans[0].matched_text == "مَدْرَسَةُ"

    # Safety: ة != ه and ى != ي even in broad tier.
    assert find_tier_matches_with_raw_spans(raw, "ar_modern_print", "مدرسه", "broad")[1] == ()
    assert find_tier_matches_with_raw_spans(raw, "ar_modern_print", "علي", "broad")[1] == ()
    assert find_tier_matches_with_raw_spans(raw, "ar_modern_print", "الاسلام", "strict")[1] == ()

    # Broad matches Alef variant query and highlights vocalized raw text.
    _, alef_spans = find_tier_matches_with_raw_spans(raw, "ar_modern_print", "الاسلام", "broad")
    assert len(alef_spans) == 1
    assert alef_spans[0].matched_text == "الْإِسْلَامِ"
    assert format_highlighted_text(raw, alef_spans) == "مَدْرَسَةُ <<الْإِسْلَامِ>> عَلَى مَعْنًى"


def test_ottoman_kef_ye_izafet_folding_and_sagir_kef_preservation() -> None:
    raw = "مکتبِ سلطانی، خزینَۀ خاصّہ و مطبَعَهٔ عامرَه، دهڭز"
    forms = build_multitier_text_forms(raw, "ottoman_print")

    assert forms.text_raw == raw
    assert "ک" in forms.text_search_strict and "ی" in forms.text_search_strict and "ۀ" in forms.text_search_strict
    assert "ك" in forms.text_search_broad and "ي" in forms.text_search_broad
    assert "ڭ" in forms.text_search_broad

    # Broad folds ک/ی/ۀ/ہ/ھ/هٔ for cross-edition retrieval.
    _, spans_mektep = find_tier_matches_with_raw_spans(raw, "ottoman_print", "مكتب", "broad")
    assert len(spans_mektep) == 1 and spans_mektep[0].matched_text == "مکتبِ"

    _, spans_hazine = find_tier_matches_with_raw_spans(raw, "ottoman_print", "خزينه", "broad")
    assert len(spans_hazine) == 1 and spans_hazine[0].matched_text == "خزینَۀ"

    _, spans_matbaa = find_tier_matches_with_raw_spans(raw, "ottoman_print", "مطبعه", "broad")
    assert len(spans_matbaa) == 1 and spans_matbaa[0].matched_text == "مطبَعَهٔ"

    # Sağır kef (ڭ) and Persian/Ottoman letters are preserved, never folded into ك or ن.
    _, spans_deniz = find_tier_matches_with_raw_spans(raw, "ottoman_print", "دهڭز", "broad")
    assert len(spans_deniz) == 1 and spans_deniz[0].matched_text == "دهڭز"
    assert find_tier_matches_with_raw_spans(raw, "ottoman_print", "دهكز", "broad")[1] == ()
    assert find_tier_matches_with_raw_spans(raw, "ottoman_print", "دهنز", "broad")[1] == ()


def test_historical_arabic_maghrebi_folding_and_beh_rasm_non_guessing() -> None:
    raw = "ڢَصْلٌ ڧَالَ ٯَوْلٌ ٮاب"
    for pid in ("ar_historical_print", "ar_handwritten"):
        forms = build_multitier_text_forms(raw, pid)
        assert forms.text_raw == raw
        assert forms.text_search_strict == "ڢصل ڧال ٯول ٮاب"
        assert forms.text_search_broad == "فصل قال قول ٮاب"

        # Unambiguous Maghrebi / dotless-qaf fold in broad only.
        assert find_tier_matches_with_raw_spans(raw, pid, "فصل", "strict")[1] == ()
        _, sp_feh = find_tier_matches_with_raw_spans(raw, pid, "فصل", "broad")
        assert len(sp_feh) == 1 and sp_feh[0].matched_text == "ڢَصْلٌ"
        _, sp_qaf = find_tier_matches_with_raw_spans(raw, pid, "قال", "broad")
        assert len(sp_qaf) == 1 and sp_qaf[0].matched_text == "ڧَالَ"
        _, sp_dqaf = find_tier_matches_with_raw_spans(raw, pid, "قول", "broad")
        assert len(sp_dqaf) == 1 and sp_dqaf[0].matched_text == "ٯَوْلٌ"

        # 5-way ambiguous dotless 'ٮ' (U+066E) MUST NEVER be guessed as ب/ت/ث/ن/ي.
        for candidate in ("باب", "تاب", "ثاب", "ناب", "ياب"):
            assert find_tier_matches_with_raw_spans(raw, pid, candidate, "broad")[1] == ()
        _, sp_rasm = find_tier_matches_with_raw_spans(raw, pid, "ٮاب", "strict")
        assert len(sp_rasm) == 1 and sp_rasm[0].matched_text == "ٮاب"


def test_cross_script_auto_indexing_guard_and_non_nfc_span_tracking() -> None:
    assert CROSS_SCRIPT_AUTO_INDEXING_ENABLED is False
    with pytest.raises(SearchGovernanceError):
        guard_no_cross_script_auto_indexing({"latin_transliteration": "Mekteb-i Sultani"})
    with pytest.raises(SearchGovernanceError):
        guard_no_cross_script_auto_indexing(
            {"translation": "Imperial School"}, allow_experimental_transliteration=True
        )
    # Explicit unverified experimental flag passes without conflating with raw OCR.
    guard_no_cross_script_auto_indexing(
        {"translation": "Imperial School", "experimental_unverified_helper": True},
        allow_experimental_transliteration=True,
    )

    # Decomposed NFC input keeps accurate raw indices and never mutates text_raw.
    decomposed_raw = "الْإ\u0654سْلَام"  # decomposed or stacked marks
    # Also test shadda+fatha non-NFC order: س + shadda + fatha
    non_nfc_raw = "مُحَم\u0651\u064eد"
    forms = build_multitier_text_forms(non_nfc_raw, "ar_modern_print")
    assert forms.text_raw == non_nfc_raw
    assert forms.text_normalized != non_nfc_raw  # NFC reorders fatha before shadda
    _, raw_spans = find_tier_matches_with_raw_spans(non_nfc_raw, "ar_modern_print", "محمد", "strict")
    assert len(raw_spans) == 1
    assert raw_spans[0].matched_text == non_nfc_raw
    assert normalize_query_for_profile("  İlim  ", "tr_latin_print", "strict") == "ilim"
