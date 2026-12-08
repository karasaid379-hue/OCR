"""Unit tests for Arabic Unicode inspection, combining marks, joining forms, and search normalization."""

from __future__ import annotations

import unicodedata

import pytest

from src.annotation.policy import AnnotationType, derive_normalized_and_search_text, validate_raw_transcription
from src.model.charset import CharacterSet
from src.model.exceptions import CharsetValidationError, UnknownCharacterError
from src.unicode_text import (
    audit_arabic_combining_sequences,
    build_arabic_search_variants,
    compute_arabic_joining_positions,
    inspect_arabic_codepoints,
    normalize_arabic_alef_variants_for_search,
    normalize_arabic_numerals_for_search,
    segment_arabic_base_and_marks,
    strip_arabic_diacritics,
    strip_arabic_tatweel,
)


def test_arabic_codepoints_and_contextual_joining_positions() -> None:
    text = "كِتَابٌ"
    infos = inspect_arabic_codepoints(text)
    assert [info.codepoint_hex for info in infos] == [
        "U+0643",  # ك
        "U+0650",  # ِ
        "U+062A",  # ت
        "U+064E",  # َ
        "U+0627",  # ا
        "U+0628",  # ب
        "U+064C",  # ٌ
    ]
    assert infos[1].role == "combining_mark"
    assert infos[1].combining_class == 32
    assert infos[1].joining_type == "transparent_mark"

    # Combining marks must be transparent when computing contextual joining positions:
    # ك (initial) -> ت (medial) -> ا (final, right-joining breaks) -> ب (isolated)
    assert compute_arabic_joining_positions(text) == (
        "initial",
        None,
        "medial",
        None,
        "final",
        "isolated",
        None,
    )

    # Tatweel joins across letters while standalone hamza (ء) is strictly non-joining.
    assert compute_arabic_joining_positions("كـتـاب") == (
        "initial",
        None,
        "medial",
        None,
        "final",
        "isolated",
    )
    assert compute_arabic_joining_positions("سَماءٌ") == (
        "initial",
        None,
        "medial",
        "final",
        "isolated",
        None,
    )


def test_arabic_combining_mark_audit_detects_non_nfc_and_anomalies() -> None:
    # Canonical NFC places fatha (ccc=30) before shadda (ccc=33).
    nfc_word = "مُحَمَّدٌ"  # م + ُ + ح + َ + م + َ + ّ + د + ٌ
    clean_audit = audit_arabic_combining_sequences(nfc_word)
    assert clean_audit.is_nfc is True
    assert clean_audit.has_harakat is True
    assert clean_audit.issues == ()

    # Non-NFC: shadda before fatha (common keyboard typing order).
    shadda_first = "\u0628\u0651\u064e"  # ب + ّ + َ
    non_nfc_audit = audit_arabic_combining_sequences(shadda_first)
    assert non_nfc_audit.is_nfc is False
    kinds = {iss.kind for iss in non_nfc_audit.issues}
    assert "non_nfc_sequence" in kinds
    assert "shadda_before_vowel" in kinds

    # Decomposed alef + hamza above (ا + U+0654) is non-NFC relative to أ (U+0623).
    decomposed_alef = "\u0627\u0654"
    assert audit_arabic_combining_sequences(decomposed_alef).is_nfc is False
    assert unicodedata.normalize("NFC", decomposed_alef) == "أ"

    # Orphaned leading mark and duplicate short vowels are flagged cleanly.
    orphan_audit = audit_arabic_combining_sequences("\u064eكتاب")
    assert any(iss.kind == "orphaned_combining_mark" for iss in orphan_audit.issues)
    assert segment_arabic_base_and_marks("\u064eكتاب")[0] == ("", "\u064e")

    dup_vowel_audit = audit_arabic_combining_sequences("ب\u064e\u064f")
    assert any(iss.kind == "duplicate_vowel_mark" for iss in dup_vowel_audit.issues)


def test_raw_preservation_vs_non_destructive_search_normalization() -> None:
    raw = "أُسْتَاذُ كـتـابٍ على سَلْمَى مدرسة ١٤٤٧"
    validate_raw_transcription(raw, AnnotationType.TEXT_LINE)

    norm, search = derive_normalized_and_search_text(
        raw,
        profile_id="ar_modern_print",
        normalization_policy_id="ar_standard_norm_v1",
    )
    # text_raw and text_normalized both preserve harakat, tatweel, hamza, ة/ه, ى/ي, and numerals!
    assert norm == raw
    assert "ـ" in norm
    assert "ُ" in norm

    # Diacritic-insensitive search strips ONLY harakat and tatweel without mutating raw.
    assert search == "أستاذ كتاب على سلمى مدرسة ١٤٤٧"
    assert "ـ" not in search
    assert "على" in search and "سلمى" in search and "مدرسة" in search

    # Explicit search variant helpers never alter raw and never merge ة/ه or ى/ي.
    forms = build_arabic_search_variants(raw)
    assert forms.text_raw == raw
    assert forms.text_normalized == raw
    assert forms.text_search_diacritic_insensitive == "أستاذ كتاب على سلمى مدرسة ١٤٤٧"
    assert forms.text_search_alef_diacritic_insensitive == "استاذ كتاب على سلمى مدرسة ١٤٤٧"

    assert strip_arabic_diacritics("كـتـابٌ") == "كـتـاب"
    assert strip_arabic_tatweel("كـتـابٌ") == "كتابٌ"
    assert normalize_arabic_alef_variants_for_search("أحمد وإيمان وآدم على مدرسة") == "احمد وايمان وادم على مدرسة"
    assert normalize_arabic_numerals_for_search("سنة ١٤٤٧ / 2026", target="western") == "سنة 1447 / 2026"
    assert normalize_arabic_numerals_for_search("سنة ١٤٤٧ / 2026", target="eastern") == "سنة ١٤٤٧ / ٢٠٢٦"


def test_ar_modern_print_charset_isolates_arabic_script_from_ottoman_and_latin() -> None:
    ar_cs = CharacterSet.for_profile("ar_modern_print")
    assert ar_cs.reading_direction == "rtl"
    assert ar_cs.language_code == "ar"
    assert ar_cs.script_code == "Arab"

    # Distinct canonical entries for hamza/alef, ta marbuta/ha, alif maqsura/ya, tatweel, harakat.
    assert len({ar_cs.char_to_index(c) for c in ("ء", "آ", "أ", "ؤ", "إ", "ئ", "ا")}) == 7
    assert ar_cs.char_to_index("ة") != ar_cs.char_to_index("ه")
    assert ar_cs.char_to_index("ى") != ar_cs.char_to_index("ي")
    assert ar_cs.contains_char("ـ")
    assert ar_cs.contains_char("ٰ")

    # Reject Persian/Ottoman letters and Latin alphabetics strictly.
    for forbidden in ("پ", "چ", "ژ", "گ", "ڭ", "A", "z", "\uFE8E"):
        with pytest.raises((UnknownCharacterError, CharsetValidationError)):
            ar_cs.encode(f"كتاب {forbidden}", profile_id="ar_modern_print")
