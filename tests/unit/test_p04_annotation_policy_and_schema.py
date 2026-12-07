"""Unit tests for Phase P04 Unicode transcription policy, versioned schema, storage, and audit trail."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import pytest

from src.annotation import (
    ActorRole,
    AnnotationSchemaError,
    AnnotationStorageError,
    AnnotationType,
    AnnotationValidationError,
    AuditAction,
    AuditEvent,
    DiacriticsStatus,
    LineAnnotationRecord,
    PageAnnotationDocument,
    ReviewStatus,
    ReviewWorkflowError,
    TranscriptionPolicyError,
    build_derived_texts_for_line,
    derive_normalized_and_search_text,
    load_page_annotations,
    save_page_annotations,
    turkish_lower,
    validate_page_annotations_payload,
    validate_raw_transcription,
)
from src.ingestion.validators import compute_file_sha256
from src.layout_analysis.models import BoundingBox, CoordinateFrame, StreamKind


def _sample_bbox() -> BoundingBox:
    return BoundingBox(10, 12, 220, 48, CoordinateFrame.ORIGINAL_PAGE)


def _sample_event(actor: str = "ann_01", text_raw: str = "Sample") -> AuditEvent:
    return AuditEvent(
        event_id="evt_0001",
        timestamp_utc="2026-12-07T00:00:00+00:00",
        actor_id=actor,
        actor_role=ActorRole.ANNOTATOR,
        action=AuditAction.CREATED,
        previous_text_raw=None,
        new_text_raw=text_raw,
        previous_bbox=None,
        new_bbox=_sample_bbox(),
        previous_review_status=None,
        new_review_status=ReviewStatus.PENDING_REVIEW,
    )


def test_empty_text_rejected_for_text_line_but_allowed_for_illegible_and_nontext() -> None:
    with pytest.raises(TranscriptionPolicyError):
        validate_raw_transcription("", AnnotationType.TEXT_LINE)
    with pytest.raises(TranscriptionPolicyError):
        validate_raw_transcription("   \t ", AnnotationType.TEXT_LINE)

    toks_ill, has_unc = validate_raw_transcription("", AnnotationType.ILLEGIBLE_LINE)
    assert toks_ill == ()
    assert has_unc is True

    toks_non, has_unc_non = validate_raw_transcription("", AnnotationType.NON_TEXT)
    assert toks_non == ()
    assert has_unc_non is False


def test_special_tokens_and_adhoc_placeholder_rejection() -> None:
    toks, has_unc = validate_raw_transcription(
        "باب [[UNCERTAIN:الكتاب]] و [[ILLEGIBLE]] [[LACUNA]] [[STRIKE:قديم]] [[SYMBOL]]",
        AnnotationType.TEXT_LINE,
    )
    assert has_unc is True
    assert toks == (
        "[[UNCERTAIN:الكتاب]]",
        "[[ILLEGIBLE]]",
        "[[LACUNA]]",
        "[[STRIKE:قديم]]",
        "[[SYMBOL]]",
    )

    for bad in ("text ??? here", "text [?] here", "text <unk> here", "[[BAD_TOKEN]]", "[[UNCERTAIN:   ]]"):
        with pytest.raises(TranscriptionPolicyError):
            validate_raw_transcription(bad, AnnotationType.TEXT_LINE)


def test_unicode_preservation_and_turkish_dotted_dotless_i() -> None:
    # Turkish dotted/dotless I must never collapse I -> i
    assert turkish_lower("İSTANBUL IŞIK") == "istanbul ışık"
    norm_tr, search_tr = derive_normalized_and_search_text(
        "İSTANBUL ve IĞDIR âlim îman û",
        profile_id="tr_latin_print",
        normalization_policy_id="tr_latin_norm_v1",
    )
    assert norm_tr == "İSTANBUL ve IĞDIR âlim îman û"
    assert search_tr == "istanbul ve ığdır âlim îman û"

    # Arabic harakat + tatweel preserved in text_raw and text_normalized, stripped only in text_search
    arabic_raw = "بِسْمِ اللّٰهِ الرَّحْمٰنِ مـيـراس، «٢٠٢٦»؟"
    norm_ar, search_ar = derive_normalized_and_search_text(
        arabic_raw,
        profile_id="ar_modern_print",
        normalization_policy_id="ar_standard_norm_v1",
    )
    assert norm_ar == arabic_raw
    assert "\u0650" in norm_ar and "\u0640" in norm_ar
    assert "\u0650" not in search_ar and "\u0640" not in search_ar


def test_save_and_reload_lossless_unicode_and_raw_data_guard(tmp_path: Path) -> None:
    img_path = tmp_path / "page.png"
    Image.new("RGB", (320, 120), color=(255, 255, 255)).save(img_path, format="PNG")
    sha = compute_file_sha256(img_path)

    ottoman_raw = "  مـيـراس پَدَر گوزَل دَڭِز  "  # leading/trailing spaces preserved verbatim in text_raw
    norm, srch, toks, has_unc = build_derived_texts_for_line(
        ottoman_raw,
        profile_id="ottoman_print",
        normalization_policy_id="ottoman_norm_v1",
        annotation_type=AnnotationType.TEXT_LINE,
    )
    line = LineAnnotationRecord(
        line_id="line_0001",
        order_index=0,
        stream=StreamKind.PRIMARY,
        region_id="reg_1",
        annotation_type=AnnotationType.TEXT_LINE,
        bbox=_sample_bbox(),
        polygon=None,
        crop_rel_path=None,
        crop_sha256=None,
        text_raw=ottoman_raw,
        text_normalized=norm,
        text_search=srch,
        diacritics_status=DiacriticsStatus.PARTIAL,
        special_tokens_used=toks,
        has_uncertainty=has_unc,
        uncertainty_notes="",
        annotator_id="ann_01",
        annotated_at_utc="2026-12-07T00:00:00+00:00",
        review_status=ReviewStatus.PENDING_REVIEW,
        reviewer_id=None,
        reviewed_at_utc=None,
        audit_trail=(_sample_event(text_raw=ottoman_raw),),
    )
    doc = PageAnnotationDocument(
        schema_version="p04_page_annotations_v1",
        saved_at_utc="2026-12-07T00:00:00+00:00",
        source_id="src_synth_ota_print_demo_001",
        document_id="doc_ota_1",
        page_id="page_ota_1",
        page_index=0,
        page_image_rel_path="page.png",
        page_image_sha256=sha,
        page_width=320,
        page_height=120,
        profile_id="ottoman_print",
        language_code="ota",
        script_code="Arab",
        reading_direction="rtl",
        text_modality="printed",
        handwriting_style=None,
        writer_id=None,
        normalization_policy_id="ottoman_norm_v1",
        lines=(line,),
    )

    out_json = tmp_path / "annotations" / "page_ota_1.annotations.json"
    saved_doc, _ = save_page_annotations(
        doc,
        out_json,
        source_image_path=img_path,
        export_crops_dir=tmp_path / "crops",
        relative_to_dir=tmp_path,
    )
    assert saved_doc.lines[0].crop_rel_path is not None
    assert saved_doc.lines[0].crop_sha256 is not None

    reloaded = load_page_annotations(out_json, verify_image_path=img_path)
    assert reloaded.lines[0].text_raw == ottoman_raw
    assert reloaded.lines[0].text_normalized == norm
    assert compute_file_sha256(img_path) == sha

    # Refuses writing inside data/raw/
    raw_dir = tmp_path / "data" / "raw" / "bad.json"
    with pytest.raises(AnnotationStorageError, match="data/raw"):
        save_page_annotations(doc, raw_dir)


def test_schema_rejects_self_review_and_out_of_bounds_bbox() -> None:
    with pytest.raises(ReviewWorkflowError):
        LineAnnotationRecord(
            line_id="line_0001",
            order_index=0,
            stream=StreamKind.PRIMARY,
            region_id=None,
            annotation_type=AnnotationType.TEXT_LINE,
            bbox=_sample_bbox(),
            polygon=None,
            crop_rel_path=None,
            crop_sha256=None,
            text_raw="Merhaba",
            text_normalized="Merhaba",
            text_search="merhaba",
            diacritics_status=DiacriticsStatus.NOT_APPLICABLE,
            special_tokens_used=(),
            has_uncertainty=False,
            uncertainty_notes="",
            annotator_id="same_user",
            annotated_at_utc="2026-12-07T00:00:00+00:00",
            review_status=ReviewStatus.ACCEPTED,
            reviewer_id="same_user",
            reviewed_at_utc="2026-12-07T00:05:00+00:00",
            audit_trail=(_sample_event(actor="same_user", text_raw="Merhaba"),),
        )

    bad_payload = {
        "schema_version": "p04_page_annotations_v1",
        "saved_at_utc": "2026-12-07T00:00:00+00:00",
        "source_id": "s1",
        "document_id": "d1",
        "page_id": "p1",
        "page_index": 0,
        "page_image_rel_path": "p.png",
        "page_image_sha256": "a" * 64,
        "page_width": 100,
        "page_height": 100,
        "profile_id": "tr_latin_print",
        "language_code": "tr",
        "script_code": "Latn",
        "reading_direction": "ltr",
        "text_modality": "printed",
        "handwriting_style": None,
        "writer_id": None,
        "normalization_policy_id": "tr_latin_norm_v1",
        "lines": [
            {
                "line_id": "l1",
                "order_index": 0,
                "stream": "primary",
                "region_id": None,
                "annotation_type": "text_line",
                "bbox": {"x_min": 0, "y_min": 0, "x_max": 150, "y_max": 40, "coordinate_frame": "original_page"},
                "polygon": None,
                "crop_rel_path": None,
                "crop_sha256": None,
                "text_raw": "abc",
                "text_normalized": "abc",
                "text_search": "abc",
                "diacritics_status": "not_applicable",
                "special_tokens_used": [],
                "has_uncertainty": False,
                "uncertainty_notes": "",
                "annotator_id": "ann",
                "annotated_at_utc": "2026-12-07T00:00:00+00:00",
                "review_status": "pending_review",
                "reviewer_id": None,
                "reviewed_at_utc": None,
                "audit_trail": [_sample_event().to_dict()],
            }
        ],
    }
    with pytest.raises(AnnotationSchemaError, match="exceeds page bounds"):
        validate_page_annotations_payload(bad_payload)
