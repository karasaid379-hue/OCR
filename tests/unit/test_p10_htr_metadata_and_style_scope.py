"""Unit tests for Phase P10 Ottoman HTR schemas, style-scope gate, unknown handling, and [[INSERTION:...]]."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.annotation.exceptions import TranscriptionPolicyError
from src.annotation.policy import (
    SPECIAL_TOKENS_V1,
    AnnotationType,
    validate_raw_transcription,
)
from src.datasets.exceptions import DatasetGovernanceError, DatasetSchemaValidationError
from src.datasets.ottoman_htr_audit import (
    check_htr_style_scope_gate,
    enforce_htr_style_scope_gate,
    summarize_ottoman_htr_metadata,
    validate_ottoman_htr_document_metadata,
    validate_ottoman_htr_line_metadata,
)


def _valid_doc_payload(
    *,
    decision_status: str = "approved_by_paleographic_reviewer",
    target_style: str = "ottoman_rika",
    reviewer_id: str | None = "paleographer_01",
    decision_date: str | None = "2026-12-08",
    known_style: str = "ottoman_rika",
    style_verified: bool = True,
    writer_id: str = "writer_01",
    writer_conf: str = "verified_by_source",
    period: str = "1890-1910",
    contains_personal: bool = False,
    acl: str = "public_open",
    experiment_kind: str = "real_ottoman_rika_collection",
) -> dict:
    return {
        "schema_version": "p10_ottoman_htr_document_metadata_v1",
        "profile_id": "ottoman_handwritten",
        "experiment_kind": experiment_kind,
        "warning": "Test metadata.",
        "style_scope_decision": {
            "target_style": target_style,
            "terminology_note": "Ottoman Rik'a kept strictly separate from Arabic Ruq'ah (ar_ruqah).",
            "decision_status": decision_status,
            "reviewer_id": reviewer_id,
            "decision_date": decision_date,
            "evidence_notes": "Confirmed Ottoman Rik'a correspondence.",
        },
        "documents": {
            "doc_001": {
                "document_id": "doc_001",
                "source_id": "src_001",
                "profile_id": "ottoman_handwritten",
                "language_code": "ota",
                "script_code": "Arab",
                "writer_id": writer_id,
                "writer_identity_confidence": writer_conf,
                "period": period,
                "region": "unknown",
                "document_type": "mektup",
                "pen_ink": "unknown",
                "writing_quality": "clear",
                "known_style": known_style,
                "style_verified": style_verified,
                "contains_personal_data": contains_personal,
                "access_control_policy": acl,
                "transcription_policy_id": "ottoman_htr_diplomatic_v1",
            }
        },
    }


def test_p10_profile_config_exists_and_separates_rika_from_ruqah() -> None:
    cfg = json.loads(Path("configs/profiles/ottoman_handwritten.json").read_text(encoding="utf-8"))
    assert cfg["profile_id"] == "ottoman_handwritten"
    assert cfg["recognition_task"] == "HTR"
    assert cfg["text_modality"] == "handwritten"
    assert "ar_ruqah" not in cfg["allowed_handwriting_styles"]
    assert "ottoman_rika" in cfg["allowed_handwriting_styles"]


def test_p10_insertion_special_token_additive_and_backward_compatible() -> None:
    assert "[[INSERTION:<text>]]" in SPECIAL_TOKENS_V1
    for legacy_tok in (
        "[[ILLEGIBLE]]",
        "[[UNCERTAIN:<candidate>]]",
        "[[LACUNA]]",
        "[[STRIKE:<text>]]",
        "[[SYMBOL]]",
    ):
        assert legacy_tok in SPECIAL_TOKENS_V1

    toks, has_unc = validate_raw_transcription(
        "فی یوم [[INSERTION:مبارك]] [[STRIKE:قدیم]] سنہ", AnnotationType.TEXT_LINE
    )
    assert toks == ("[[INSERTION:مبارك]]", "[[STRIKE:قدیم]]")
    assert has_unc is False

    with pytest.raises(TranscriptionPolicyError):
        validate_raw_transcription("فی یوم [[INSERTION:   ]] سنہ", AnnotationType.TEXT_LINE)


def test_p10_rejects_arabic_ruqah_guessed_metadata_and_real_writer_names() -> None:
    # Arabic Ruq'ah rejected
    with pytest.raises(DatasetSchemaValidationError, match="Ruq'ah"):
        validate_ottoman_htr_document_metadata(
            _valid_doc_payload(known_style="ar_ruqah", style_verified=False)
        )

    # Guessed placeholder rejected
    with pytest.raises(DatasetSchemaValidationError, match="guessed"):
        validate_ottoman_htr_document_metadata(_valid_doc_payload(period="assumed_1900"))

    # Real person name instead of pseudonymous writer_id rejected
    with pytest.raises(DatasetSchemaValidationError, match="pseudonymous"):
        validate_ottoman_htr_document_metadata(_valid_doc_payload(writer_id="Ahmet Efendi"))

    # Personal data cannot be public_open
    with pytest.raises(DatasetSchemaValidationError, match="public_open"):
        validate_ottoman_htr_document_metadata(
            _valid_doc_payload(contains_personal=True, acl="public_open")
        )

    # Unverified style cannot claim style_verified=True
    with pytest.raises(DatasetSchemaValidationError, match="style_verified"):
        validate_ottoman_htr_document_metadata(
            _valid_doc_payload(known_style="unknown", style_verified=True)
        )


def test_p10_unknown_stays_unknown_and_style_gate_blocks_unapproved_real_data() -> None:
    pending = validate_ottoman_htr_document_metadata(
        _valid_doc_payload(
            decision_status="pending_reviewer",
            reviewer_id=None,
            decision_date=None,
            known_style="unknown",
            style_verified=False,
            writer_id="unknown",
            writer_conf="unknown",
        )
    )
    assert pending.documents["doc_001"].known_style == "unknown"
    assert pending.documents["doc_001"].writer_id == "unknown"

    ok, reasons, _ = check_htr_style_scope_gate(pending, allow_synthetic_pipeline_validation=False)
    assert ok is False
    assert any("htr_style_scope_not_approved" in r for r in reasons)

    with pytest.raises(DatasetGovernanceError):
        enforce_htr_style_scope_gate(pending, allow_synthetic_pipeline_validation=False)

    # Approved real decision passes
    approved = validate_ottoman_htr_document_metadata(_valid_doc_payload())
    ok2, reasons2, _ = check_htr_style_scope_gate(approved, allow_synthetic_pipeline_validation=False)
    assert ok2 is True
    assert reasons2 == ()

    # Synthetic bypass rejected for non-synthetic experiment_kind, allowed only for synthetic_*
    synth_doc = validate_ottoman_htr_document_metadata(
        _valid_doc_payload(
            decision_status="not_applicable_synthetic_pipeline_validation",
            target_style="unverified_ottoman_style",
            reviewer_id=None,
            decision_date=None,
            known_style="unverified_ottoman_style",
            style_verified=False,
            experiment_kind="synthetic_pseudo_handwriting_pipeline_validation_not_real_htr",
        )
    )
    ok_real, _, _ = check_htr_style_scope_gate(synth_doc, allow_synthetic_pipeline_validation=False)
    assert ok_real is False
    ok_syn, _, warns_syn = check_htr_style_scope_gate(
        synth_doc, allow_synthetic_pipeline_validation=True
    )
    assert ok_syn is True
    assert any("SYNTHETIC_PIPELINE_VALIDATION" in w for w in warns_syn)


def test_p10_line_metadata_sidecar_validation_and_summary() -> None:
    bundle = validate_ottoman_htr_document_metadata(_valid_doc_payload())
    line_meta = validate_ottoman_htr_line_metadata(
        {
            "schema_version": "p10_ottoman_htr_line_metadata_v1",
            "profile_id": "ottoman_handwritten",
            "transcription_policy_id": "ottoman_htr_diplomatic_v1",
            "lines": {
                "page_01::line_0001": {
                    "page_id": "page_01",
                    "line_id": "line_0001",
                    "document_id": "doc_001",
                    "legibility": "partly_legible",
                    "transcription_confidence": "medium",
                    "contains_abbreviation": True,
                    "contains_insertion": False,
                    "contains_deletion": False,
                    "ambiguity_notes": "Final nun/ye dot merged in Rik'a tail.",
                    "reviewer_ambiguity_flag": True,
                }
            },
        }
    )
    summary = summarize_ottoman_htr_metadata(bundle, line_records=line_meta)
    assert summary["distinct_writers"] == 1
    assert summary["line_metadata_summary"]["contains_abbreviation_count"] == 1
    assert summary["line_metadata_summary"]["reviewer_ambiguity_flag_count"] == 1
