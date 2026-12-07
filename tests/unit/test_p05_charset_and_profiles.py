"""Unit tests for Phase P05 profile-separated character sets and strict Unicode policies."""

from __future__ import annotations

import pytest

from src.datasets.profiles import ProfileRegistry
from src.model.charset import (
    CTC_BLANK_INDEX,
    CTC_BLANK_SYMBOL,
    CharacterSet,
)
from src.model.config import CRNNModelConfig, DEFAULT_MODELS_DIR
from src.model.exceptions import (
    CharsetValidationError,
    ProfileMismatchError,
    ProfileNotTrainableError,
    SpecialTokenInTargetError,
    UnknownCharacterError,
)


def test_all_trainable_profiles_have_distinct_charsets_and_reserved_blank() -> None:
    trainable_profiles = (
        "tr_latin_print",
        "ottoman_print",
        "ottoman_handwritten",
        "ar_modern_print",
        "ar_historical_print",
        "ar_handwritten",
    )
    charsets = {pid: CharacterSet.for_profile(pid) for pid in trainable_profiles}

    # Verify distinct policy IDs and SHA-256 digests across all 6 profiles.
    policy_ids = [cs.charset_policy_id for cs in charsets.values()]
    hashes = [cs.charset_sha256 for cs in charsets.values()]
    assert len(set(policy_ids)) == len(trainable_profiles)
    assert len(set(hashes)) == len(trainable_profiles)

    for pid, cs in charsets.items():
        assert cs.profile_id == pid
        assert cs.blank_index == CTC_BLANK_INDEX == 0
        assert cs.index_to_symbol(0) == CTC_BLANK_SYMBOL
        assert cs.num_classes == 1 + cs.vocab_size
        with pytest.raises(CharsetValidationError, match="reserved for CTC blank"):
            cs.index_to_char(0)

    # Strict script & Ottoman/Arabic separation checks.
    assert not charsets["tr_latin_print"].contains_char("ا")
    assert charsets["tr_latin_print"].contains_char("İ")
    assert charsets["tr_latin_print"].contains_char("ı")

    for ottoman_ch in ("پ", "چ", "ژ", "گ", "ڭ"):
        assert charsets["ottoman_print"].contains_char(ottoman_ch)
        assert not charsets["ar_modern_print"].contains_char(ottoman_ch)
        assert not charsets["ar_modern_print"].contains_char("A")


def test_exact_unicode_codepoint_preservation_across_profiles() -> None:
    tr_cs = CharacterSet.for_profile("tr_latin_print")
    tr_text = "İlim ve Hikmet — âlem"
    tr_ids = tr_cs.encode(tr_text, profile_id="tr_latin_print")
    assert len(tr_ids) == len(tr_text)
    assert all(idx >= 1 for idx in tr_ids)
    assert tr_cs.decode_indices(tr_ids) == tr_text

    ar_cs = CharacterSet.for_profile("ar_modern_print")
    # Preserve harakat (fatha, kasra, damma, tanween) and alif maksura/ya distinction verbatim.
    ar_text = "كِتَابٌ مُفِيدٌ"
    ar_ids = ar_cs.encode(ar_text, profile_id="ar_modern_print")
    assert len(ar_ids) == len(ar_text)
    assert ar_cs.decode_indices(ar_ids) == ar_text
    assert ar_cs.char_to_index("ى") != ar_cs.char_to_index("ي")
    assert ar_cs.char_to_index("ة") != ar_cs.char_to_index("ه")

    ota_cs = CharacterSet.for_profile("ottoman_print")
    ota_text = "پاشا چشمهسی گوزلڭ"
    ota_ids = ota_cs.encode(ota_text, profile_id="ottoman_print")
    assert ota_cs.decode_indices(ota_ids) == ota_text


def test_unknown_character_and_special_tokens_fail_explicitly() -> None:
    tr_cs = CharacterSet.for_profile("tr_latin_print")
    with pytest.raises(UnknownCharacterError) as exc_info:
        tr_cs.encode("Merhaba €")
    assert exc_info.value.code_point_hex == "U+20AC"
    assert exc_info.value.position == 8
    assert exc_info.value.profile_id == "tr_latin_print"

    ar_cs = CharacterSet.for_profile("ar_modern_print")
    # Never silently map Ottoman 'پ' into Arabic 'ب'.
    with pytest.raises(UnknownCharacterError) as ar_exc:
        ar_cs.encode("پاشا")
    assert ar_exc.value.code_point_hex == "U+067E"

    with pytest.raises(SpecialTokenInTargetError, match="special-token markers"):
        ar_cs.encode("في [[ILLEGIBLE]] سنة")


def test_rejects_presentation_forms_and_cross_script_contamination() -> None:
    ar_dict = CharacterSet.for_profile("ar_modern_print").to_dict()
    ar_dict["characters"] = list(ar_dict["characters"]) + ["\uFE8E"]  # Alef final presentation form
    with pytest.raises(CharsetValidationError, match="Presentation Form"):
        CharacterSet.from_dict(ar_dict)

    tr_dict = CharacterSet.for_profile("tr_latin_print").to_dict()
    tr_dict["characters"] = list(tr_dict["characters"]) + ["ب"]
    with pytest.raises(CharsetValidationError, match="Arabic-block"):
        CharacterSet.from_dict(tr_dict)


def test_quran_profile_blocked_and_profile_mismatch_rejected() -> None:
    reg = ProfileRegistry.from_yaml_file()
    with pytest.raises(ProfileNotTrainableError, match="Quran/Mushaf"):
        CharacterSet.for_profile("quran_mushaf_future", registry=reg)

    ar_cs = CharacterSet.for_profile("ar_modern_print", registry=reg)
    with pytest.raises(ProfileMismatchError):
        ar_cs.encode("كتاب", profile_id="tr_latin_print")

    tr_cs = CharacterSet.for_profile("tr_latin_print", registry=reg)
    cfg = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json",
        tr_cs,
    )
    with pytest.raises(ProfileMismatchError):
        cfg.validate_against_charset(ar_cs)
