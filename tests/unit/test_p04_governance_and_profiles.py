"""Unit tests for Phase P04 profile separation, source registry validation, and license/privacy gates."""

from __future__ import annotations

from pathlib import Path
import pytest

from src.datasets import (
    DEFAULT_PROFILES_PATH,
    DEFAULT_SOURCE_REGISTRY_PATH,
    EXPECTED_CSV_COLUMNS,
    LicenseGovernanceError,
    ProfileRegistry,
    ProfileValidationError,
    SourceRegistry,
    SourceRegistryValidationError,
    validate_document_record,
    validate_source_record,
)


def test_profile_registry_loads_all_seven_profiles_and_aliases() -> None:
    reg = ProfileRegistry.from_yaml_file(DEFAULT_PROFILES_PATH)
    profiles = reg.list_profiles()
    ids = {p.profile_id for p in profiles}
    assert ids == {
        "tr_latin_print",
        "ottoman_print",
        "ottoman_handwritten",
        "ar_modern_print",
        "ar_historical_print",
        "ar_handwritten",
        "quran_mushaf_future",
    }

    assert reg.resolve_profile_id("ota_arabic_print") == ("ottoman_print", True)
    assert reg.resolve_profile_id("ota_arabic_handwritten") == ("ottoman_handwritten", True)
    assert reg.resolve_profile_id("ar_historical_handwritten") == ("ar_handwritten", True)
    assert reg.resolve_profile_id("ar_quranic") == ("quran_mushaf_future", True)
    assert reg.resolve_profile_id("tr_latin_print") == ("tr_latin_print", False)


def test_quran_profile_locked_from_general_training() -> None:
    reg = ProfileRegistry.from_yaml_file(DEFAULT_PROFILES_PATH)
    eligible, reason = reg.check_general_training_eligibility("quran_mushaf_future")
    assert eligible is False
    assert reason is not None and "specialist" in reason.lower()


def test_handwriting_styles_are_required_and_rika_ruqah_never_conflated() -> None:
    reg = ProfileRegistry.from_yaml_file(DEFAULT_PROFILES_PATH)

    # Missing style on handwritten profile fails
    with pytest.raises(ProfileValidationError):
        reg.validate_profile_metadata(
            "ottoman_handwritten",
            language_code="ota",
            script_code="Arab",
            reading_direction="rtl",
            text_modality="handwritten",
            handwriting_style=None,
        )

    # Ottoman Rik'a cannot be assigned to Arabic handwritten profile, and vice versa
    with pytest.raises(ProfileValidationError):
        reg.validate_profile_metadata(
            "ar_handwritten",
            language_code="ar",
            script_code="Arab",
            reading_direction="rtl",
            text_modality="handwritten",
            handwriting_style="ottoman_rika",
        )
    with pytest.raises(ProfileValidationError):
        reg.validate_profile_metadata(
            "ottoman_handwritten",
            language_code="ota",
            script_code="Arab",
            reading_direction="rtl",
            text_modality="handwritten",
            handwriting_style="ar_ruqah",
        )

    # Valid distinct styles pass
    assert reg.validate_profile_metadata(
        "ottoman_handwritten", handwriting_style="ottoman_rika"
    ).recognition_task == "HTR"
    assert reg.validate_profile_metadata(
        "ar_handwritten", handwriting_style="ar_ruqah"
    ).recognition_task == "HTR"


def test_source_registry_template_validates_and_enforces_gates() -> None:
    reg = SourceRegistry.from_csv(DEFAULT_SOURCE_REGISTRY_PATH)
    for rec in reg.list_records():
        validate_source_record(rec.to_dict())

    assert reg.check_training_eligibility("src_synth_tr_demo_001").eligible is True
    assert reg.check_training_eligibility("src_synth_ota_print_demo_001").eligible is True
    assert reg.check_training_eligibility("src_synth_ota_htr_demo_001").eligible is True

    # review_required and restricted sources are excluded from training by default
    makhzan_train = reg.check_training_eligibility("src_ext_makhzan_candidate_001")
    assert makhzan_train.eligible is False
    assert any("license_status_not_approved" in r for r in makhzan_train.reasons)

    private_train = reg.check_training_eligibility("src_private_manuscript_example_001")
    assert private_train.eligible is False
    assert "license_status_not_approved:restricted" in private_train.reasons

    quran_train = reg.check_training_eligibility("src_quran_mushaf_future_001")
    assert quran_train.eligible is False
    assert any("profile_not_eligible_for_general_training" in r for r in quran_train.reasons)

    # Restricted and unregistered sources are blocked from annotation
    assert reg.check_annotation_eligibility("src_private_manuscript_example_001").eligible is False
    assert reg.check_annotation_eligibility("nonexistent_source_999").eligible is False
    with pytest.raises(LicenseGovernanceError):
        reg.get("nonexistent_source_999")


def test_source_registry_rejects_fake_approved_or_public_private_data(tmp_path: Path) -> None:
    header = ",".join(EXPECTED_CSV_COLUMNS)

    # Case 1: 'approved' without reviewer/date
    csv1 = tmp_path / "no_reviewer.csv"
    row1 = (
        "s1,tr_latin_print,web,Work,Auth,Pub,2026,tr,Latn,printed,sans,true,p1,https://example.org,"
        "2026-12-07,approved,CC0-1.0,annotation;general_training,false,public_open,None,,,"
    )
    csv1.write_text(f"{header}\n{row1}\n", encoding="utf-8")
    with pytest.raises(SourceRegistryValidationError, match="missing reviewer_id"):
        SourceRegistry.from_csv(csv1)

    # Case 2: 'approved' claiming 'publicly_viewable' / 'unverified'
    csv2 = tmp_path / "unverified_terms.csv"
    row2 = (
        "s2,tr_latin_print,web,Work,Auth,Pub,2026,tr,Latn,printed,sans,true,p1,https://example.org,"
        "2026-12-07,approved,publicly_viewable_scan,annotation;general_training,false,public_open,None,rev,2026-12-07,"
    )
    csv2.write_text(f"{header}\n{row2}\n", encoding="utf-8")
    with pytest.raises(SourceRegistryValidationError, match="unverified marker"):
        SourceRegistry.from_csv(csv2)

    # Case 3: private/personal data marked public_open
    csv3 = tmp_path / "private_public.csv"
    row3 = (
        "s3,ottoman_handwritten,priv,Priv,Auth,Archive,2026,ota,Arab,handwritten,ottoman_rika,true,p1,archive://1,"
        "2026-12-07,restricted,private,none,true,public_open,None,rev,2026-12-07,"
    )
    csv3.write_text(f"{header}\n{row3}\n", encoding="utf-8")
    with pytest.raises(SourceRegistryValidationError, match="public_open"):
        SourceRegistry.from_csv(csv3)


def test_document_record_schema_validation() -> None:
    valid = {
        "schema_version": "p04_document_record_v1",
        "document_id": "doc_001",
        "source_id": "src_synth_ota_htr_demo_001",
        "profile_id": "ottoman_handwritten",
        "work_group_id": "wg_001",
        "language_code": "ota",
        "script_code": "Arab",
        "reading_direction": "rtl",
        "text_modality": "handwritten",
        "handwriting_style": "ottoman_rika",
        "writer_id": "writer_01",
        "pages": [
            {
                "page_id": "page_001",
                "page_index": 0,
                "image_rel_path": "pages/page_001.png",
                "image_sha256": "a" * 64,
                "dhash_hex": "0123456789abcdef",
                "width": 800,
                "height": 600,
            }
        ],
    }
    validate_document_record(valid)
