"""Unit tests for Phase P11 Arabic HTR schemas, single-sample style guard, and style support matrix."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.datasets import DEFAULT_SOURCE_REGISTRY_PATH, SourceRegistry
from src.datasets.arabic_htr_audit import (
    audit_arabic_htr_text,
    check_arabic_htr_style_scope_gate,
    classify_arabic_htr_style_support,
    enforce_arabic_htr_style_scope_gate,
    summarize_arabic_htr_metadata,
    validate_arabic_htr_document_metadata,
    validate_arabic_htr_line_metadata,
)
from src.datasets.exceptions import DatasetGovernanceError, DatasetSchemaValidationError


def _valid_ar_doc_payload(
    *,
    decision_status: str = "approved_by_paleographic_reviewer",
    style_policy: str = "single_verified_style",
    primary_target_style: str = "ar_naskh",
    included_styles: list[str] | None = None,
    reviewer_id: str | None = "paleographer_ar_01",
    decision_date: str | None = "2026-12-15",
    known_style: str = "ar_naskh",
    style_verified: bool = True,
    style_sample_count_inspected: int = 4,
    style_evidence_source: str = "multi_folio_paleographic_review",
    writer_id: str = "writer_01",
    writer_conf: str = "verified_by_source",
    period: str = "18th_c",
    contains_personal: bool = False,
    acl: str = "public_open",
    experiment_kind: str = "real_arams_naskh_collection",
) -> dict:
    return {
        "schema_version": "p11_ar_htr_document_metadata_v1",
        "profile_id": "ar_handwritten",
        "experiment_kind": experiment_kind,
        "warning": "Test Arabic HTR metadata.",
        "style_scope_decision": {
            "style_policy": style_policy,
            "primary_target_style": primary_target_style,
            "included_styles": included_styles or [primary_target_style],
            "terminology_note": "Arabic Ruq'ah (ar_ruqah) kept strictly separate from Ottoman Rik'a (ottoman_rika).",
            "decision_status": decision_status,
            "reviewer_id": reviewer_id,
            "decision_date": decision_date,
            "evidence_notes": "Confirmed across multi-folio inspection.",
        },
        "documents": {
            "doc_001": {
                "document_id": "doc_001",
                "source_id": "src_001",
                "profile_id": "ar_handwritten",
                "language_code": "ar",
                "script_code": "Arab",
                "writer_id": writer_id,
                "writer_identity_confidence": writer_conf,
                "period": period,
                "region": "cairo",
                "source_tradition": "mashriqi_naskh_codex",
                "manuscript_type": "codex_treatise",
                "scan_quality": "clean_300dpi",
                "pen_ink": "reed_pen_carbon",
                "writing_quality": "clear",
                "known_style": known_style,
                "style_verified": style_verified,
                "style_sample_count_inspected": style_sample_count_inspected,
                "style_evidence_source": style_evidence_source,
                "language_verification_note": "Verified classical Arabic text.",
                "contains_personal_data": contains_personal,
                "access_control_policy": acl,
                "transcription_policy_id": "ar_htr_diplomatic_v1",
            }
        },
    }


def test_p11_profile_config_and_source_registry_separate_styles_and_traditions() -> None:
    cfg = json.loads(Path("configs/profiles/ar_handwritten.json").read_text(encoding="utf-8"))
    assert cfg["profile_id"] == "ar_handwritten"
    assert cfg["recognition_task"] == "HTR"
    assert cfg["text_modality"] == "handwritten"
    assert cfg["reading_direction"] == "rtl"
    assert cfg["charset_policy_id"] == "ar_handwritten_v1"
    assert "ottoman_rika" not in cfg["allowed_handwriting_styles"]
    assert set(cfg["allowed_handwriting_styles"]) == {
        "ar_naskh",
        "ar_ruqah",
        "ar_maghrebi",
        "ar_thuluth",
        "ar_kufic",
        "unverified_arabic_style",
    }

    reg = SourceRegistry.from_csv(DEFAULT_SOURCE_REGISTRY_PATH)
    for ext_id in (
        "src_ext_arams_candidate_001",
        "src_ext_arams_ruqah_candidate_002",
        "src_ext_arams_maghrebi_candidate_003",
        "src_ext_makhzan_ar_ms_candidate_001",
        "src_ext_khatt_candidate_001",
    ):
        assert reg.check_training_eligibility(ext_id).eligible is False
    assert reg.check_training_eligibility("src_synth_ar_htr_demo_001").eligible is True


def test_p11_rejects_ottoman_styles_single_sample_inference_pii_and_guessed_fields() -> None:
    # Ottoman Rik'a rejected
    with pytest.raises(DatasetSchemaValidationError, match="Ottoman"):
        validate_arabic_htr_document_metadata(
            _valid_ar_doc_payload(known_style="ottoman_rika", style_verified=False)
        )

    # Single-sample ambiguous inference rejected
    with pytest.raises(DatasetSchemaValidationError, match="single"):
        validate_arabic_htr_document_metadata(
            _valid_ar_doc_payload(
                known_style="ar_naskh",
                style_verified=True,
                style_sample_count_inspected=1,
                style_evidence_source="single_sample_ambiguous",
            )
        )
    with pytest.raises(DatasetSchemaValidationError, match="single sample"):
        validate_arabic_htr_document_metadata(
            _valid_ar_doc_payload(
                known_style="ar_naskh",
                style_verified=True,
                style_sample_count_inspected=1,
                style_evidence_source="multi_folio_paleographic_review",
            )
        )

    # Guessed metadata rejected
    with pytest.raises(DatasetSchemaValidationError, match="guessed"):
        validate_arabic_htr_document_metadata(_valid_ar_doc_payload(period="assumed_1850"))

    # Real personal name in writer_id rejected
    with pytest.raises(DatasetSchemaValidationError, match="pseudonymous"):
        validate_arabic_htr_document_metadata(_valid_ar_doc_payload(writer_id="Ahmad ibn Ali"))

    # Personal data cannot be public_open
    with pytest.raises(DatasetSchemaValidationError, match="public_open"):
        validate_arabic_htr_document_metadata(
            _valid_ar_doc_payload(contains_personal=True, acl="public_open")
        )


def test_p11_style_gate_and_support_matrix_mark_unsupported_and_experimental() -> None:
    pending = validate_arabic_htr_document_metadata(
        _valid_ar_doc_payload(
            decision_status="pending_reviewer",
            reviewer_id=None,
            decision_date=None,
            known_style="unverified_arabic_style",
            style_verified=False,
            style_sample_count_inspected=1,
            style_evidence_source="single_sample_ambiguous",
            writer_id="unknown",
            writer_conf="unknown",
        )
    )
    ok, reasons, _ = check_arabic_htr_style_scope_gate(
        pending, allow_synthetic_pipeline_validation=False
    )
    assert ok is False
    assert any("ar_htr_style_scope_not_approved" in r for r in reasons)
    with pytest.raises(DatasetGovernanceError):
        enforce_arabic_htr_style_scope_gate(pending, allow_synthetic_pipeline_validation=False)

    # Real approved cohort with only 1 document / 1 writer -> experimental_insufficient_data; 0-sample styles -> unsupported
    approved_small = validate_arabic_htr_document_metadata(_valid_ar_doc_payload())
    ok2, reasons2, _ = check_arabic_htr_style_scope_gate(
        approved_small, allow_synthetic_pipeline_validation=False
    )
    assert ok2 is True and reasons2 == ()
    support = classify_arabic_htr_style_support(approved_small)
    assert support["ar_naskh"]["support_label"] == "experimental"
    assert support["ar_naskh"]["status"] == "experimental_insufficient_data"
    assert support["ar_thuluth"]["support_label"] == "unsupported"
    assert support["ar_kufic"]["support_label"] == "unsupported"

    # Audit helper catches Ottoman/Persian indicator leakage and detects Maghrebi/dotless forms
    leak_audit = audit_arabic_htr_text("پاشا ڢي ٮاب")
    assert "پ" in leak_audit["non_arabic_indicator_chars"]
    assert "ڢ" in leak_audit["maghrebi_pointing_chars"]
    assert "ٮ" in leak_audit["dotless_rasm_chars"]


def test_p11_line_metadata_sidecar_validates_disputed_ground_truth() -> None:
    bundle = validate_arabic_htr_document_metadata(_valid_ar_doc_payload())
    with pytest.raises(DatasetSchemaValidationError, match="at least 2 competing"):
        validate_arabic_htr_line_metadata(
            {
                "schema_version": "p11_ar_htr_line_metadata_v1",
                "profile_id": "ar_handwritten",
                "transcription_policy_id": "ar_htr_diplomatic_v1",
                "lines": {
                    "p1::l1": {
                        "page_id": "p1",
                        "line_id": "l1",
                        "document_id": "doc_001",
                        "legibility": "partly_legible",
                        "transcription_confidence": "medium",
                        "contains_abbreviation": False,
                        "contains_insertion": False,
                        "contains_deletion": False,
                        "ambiguity_notes": "Ambiguous dot.",
                        "reviewer_ambiguity_flag": True,
                        "dispute_status": "disputed_pending_adjudication",
                        "disputed_candidate_readings": ["فقط"],
                        "adjudication_notes": "Needs second reading.",
                    }
                },
            }
        )

    valid_lines = validate_arabic_htr_line_metadata(
        {
            "schema_version": "p11_ar_htr_line_metadata_v1",
            "profile_id": "ar_handwritten",
            "transcription_policy_id": "ar_htr_diplomatic_v1",
            "lines": {
                "p1::l1": {
                    "page_id": "p1",
                    "line_id": "l1",
                    "document_id": "doc_001",
                    "legibility": "partly_legible",
                    "transcription_confidence": "medium",
                    "contains_abbreviation": True,
                    "contains_insertion": False,
                    "contains_deletion": False,
                    "ambiguity_notes": "Faded Maghrebi feh dot.",
                    "reviewer_ambiguity_flag": True,
                    "dispute_status": "disputed_pending_adjudication",
                    "disputed_candidate_readings": ["ڢي", "في"],
                    "adjudication_notes": "Awaiting senior paleographer folio inspection.",
                }
            },
        }
    )
    summary = summarize_arabic_htr_metadata(bundle, line_records=valid_lines)
    assert summary["line_metadata_summary"]["by_dispute_status"]["disputed_pending_adjudication"] == 1
    assert summary["line_metadata_summary"]["contains_abbreviation_count"] == 1
