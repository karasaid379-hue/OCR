"""Unit tests for Phase P09 ottoman_print charset, provenance schema, NFC audit, and governance."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.datasets import (
    DatasetSchemaValidationError,
    OTTOMAN_DOC_META_SCHEMA_VERSION,
    ProfileRegistry,
    audit_ottoman_orthography_and_encoding,
    load_and_validate_ottoman_document_metadata,
    prepare_ottoman_synthetic_experiment,
    validate_ottoman_document_metadata,
    validate_split_manifest_for_training,
)
from src.model.charset import CharacterSet
from src.model.config import CRNNModelConfig, DEFAULT_MODELS_DIR
from src.model.exceptions import (
    CharsetValidationError,
    SpecialTokenInTargetError,
    UnknownCharacterError,
)


def test_ottoman_print_charset_v1_1_and_script_isolation() -> None:
    ota_cs = CharacterSet.for_profile("ottoman_print")
    assert ota_cs.charset_policy_id == "ottoman_arabic_print_v1"
    assert ota_cs.charset_version == "ottoman_arabic_print_v1.1.0"
    assert ota_cs.language_code == "ota"
    assert ota_cs.script_code == "Arab"
    assert ota_cs.reading_direction == "rtl"
    assert ota_cs.vocab_size == 110
    assert ota_cs.num_classes == 111

    for ch in ("پ", "چ", "ژ", "گ", "ڭ", "ک", "ی", "ۀ", "ہ", "ھ", "٭", "۰", "۹", "٠", "٩", "0", "9"):
        assert ota_cs.contains_char(ch), f"Expected Ottoman print charset to contain {ch!r}."

    # Distinct code points preserved rather than silently collapsed.
    assert ota_cs.char_to_index("ك") != ota_cs.char_to_index("ک")
    assert ota_cs.char_to_index("ی") != ota_cs.char_to_index("ي")
    assert ota_cs.char_to_index("ي") != ota_cs.char_to_index("ى")
    assert ota_cs.char_to_index("ه") != ota_cs.char_to_index("ة")
    assert ota_cs.char_to_index("ه") != ota_cs.char_to_index("ۀ")

    # Latin transliteration letters, Arabic presentation forms, and unresolved [[...]] tokens must fail.
    for forbidden in ("A", "z", "Ş", "ğ", "\uFE8E"):
        with pytest.raises((UnknownCharacterError, CharsetValidationError)):
            ota_cs.encode(f"پاشا {forbidden}", profile_id="ottoman_print")

    with pytest.raises(SpecialTokenInTargetError):
        ota_cs.encode("باب [[LACUNA]] اول", profile_id="ottoman_print")


def test_ottoman_document_metadata_schema_validation_and_orthography_audit() -> None:
    valid_doc = {
        "document_id": "doc_ota_001",
        "source_id": "src_synth_ota_tanzimat_001",
        "profile_id": "ottoman_print",
        "language_code": "ota",
        "script_code": "Arab",
        "language_verification_note": "Verified Ottoman Turkish matbu edition.",
        "language_mixture_note": "Ottoman Turkish with Arabic/Persian terminology.",
        "printing_period": "tanzimat_matbu_1839_1876",
        "publication_or_work": "Takvim-i Vekayi",
        "volume_info": "Cilt 1",
        "page_range": "pp. 1-3",
        "printing_region": "istanbul_dersaadet",
        "typeface_or_print_style": "matbu_nesih_classical",
        "font_style": "matbu_nesih_classical",
        "print_technology": "movable_type",
        "source_edition": "Matbaa-i Amire 1286 AH",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "absent",
        "orthographic_pointing_regime": "classical_unpointed_kef",
        "editorial_transcription_policy_id": "ottoman_diplomatic_v1",
        "policy_approval_status": "approved_synthetic_default_pending_real_corpus_review",
        "has_marginalia_or_handwritten_notes": False,
        "marginalia_separation_policy": "primary_and_footnote_printed_streams_only",
    }
    payload = {
        "schema_version": OTTOMAN_DOC_META_SCHEMA_VERSION,
        "profile_id": "ottoman_print",
        "experiment_kind": "unit_test",
        "warning": "Test payload.",
        "documents": {"doc_ota_001": valid_doc},
    }
    parsed = validate_ottoman_document_metadata(payload, manifest_document_ids=["doc_ota_001"])
    assert parsed["doc_ota_001"].publication_or_work == "Takvim-i Vekayi"

    # Missing required provenance field fails explicitly.
    bad_missing = json.loads(json.dumps(payload))
    del bad_missing["documents"]["doc_ota_001"]["volume_info"]
    with pytest.raises(DatasetSchemaValidationError, match="volume_info"):
        validate_ottoman_document_metadata(bad_missing)

    # Wrong profile or language fails explicitly.
    bad_lang = json.loads(json.dumps(payload))
    bad_lang["documents"]["doc_ota_001"]["language_code"] = "ar"
    with pytest.raises(DatasetSchemaValidationError, match="language_code"):
        validate_ottoman_document_metadata(bad_lang)

    # Orthography/encoding audit catches NFC trap (ہ + ٔ -> ۂ), mixed variants, and Latin leakage.
    trap_audit = audit_ottoman_orthography_and_encoding("خزینۂ خاصه", declared_language_code="ota")
    assert trap_audit["has_heh_goal_hamza_trap"] is True
    assert any("U+06C2" in w for w in trap_audit["warnings"])

    mixed_audit = audit_ottoman_orthography_and_encoding("كتاب کتبخانه‌سی اولدی اولدي Mekteb", declared_language_code="ota")
    assert mixed_audit["mixed_kef_variants"] is True
    assert mixed_audit["mixed_ye_variants"] is True
    assert mixed_audit["contains_latin_alphabetic_chars"] is True


def test_prepare_ottoman_synthetic_experiment_governance_exclusions(tmp_path: Path) -> None:
    exp_dir = tmp_path / "ota_gov"
    art = prepare_ottoman_synthetic_experiment(
        exp_dir, num_documents=5, pages_per_document=1, lines_per_page=4, seed=42
    )
    manifest = json.loads(art.manifest_path.read_text(encoding="utf-8"))
    excluded = manifest["excluded_records"]
    reasons = [r for item in excluded for r in item["reasons"]]
    assert any(r.startswith("license_status_not_approved:review_required") for r in reasons)
    assert "different_profile:ar_historical_print" in reasons
    assert "different_profile:ottoman_handwritten" in reasons
    assert "excluded_stream:marginalia" in reasons
    assert "unresolved_special_token_for_ctc" in reasons
    assert any("pending_review" in r for r in reasons)

    ota_cs = CharacterSet.for_profile("ottoman_print", registry=ProfileRegistry.from_yaml_file())
    mcfg = CRNNModelConfig.from_template_and_charset(DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", ota_cs)
    report, _ = validate_split_manifest_for_training(
        art.manifest_path,
        data_root=exp_dir,
        expected_profile_id="ottoman_print",
        charset=ota_cs,
        model_config=mcfg,
        document_metadata_path=art.document_metadata_path,
    )
    assert report.ottoman_metadata_summary["document_count"] == 5
    assert "ottoman_persian_specific_letters" in report.arabic_char_group_counts
    assert report.unicode_combining_audit["non_nfc_lines"] == 0

    meta = load_and_validate_ottoman_document_metadata(art.document_metadata_path)
    assert len(meta) == 5
