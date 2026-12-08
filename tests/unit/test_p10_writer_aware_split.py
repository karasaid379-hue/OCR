"""Unit tests for Phase P10 writer-aware splitting, WRITER-SEEN fallback, and P04 regression."""

from __future__ import annotations

import pytest

from src.annotation import (
    ActorRole,
    AnnotationType,
    AuditAction,
    AuditEvent,
    DiacriticsStatus,
    LineAnnotationRecord,
    PageAnnotationDocument,
    ReviewStatus,
    build_derived_texts_for_line,
)
from src.datasets import (
    EXPECTED_CSV_COLUMNS,
    ProfileRegistry,
    SourceRegistry,
    SplitConfig,
    build_leakage_safe_split_manifest,
    build_writer_aware_htr_splits,
    validate_ottoman_htr_document_metadata,
)
from src.datasets.exceptions import InsufficientSplitClustersError
from src.layout_analysis.models import BoundingBox, CoordinateFrame, StreamKind


def _make_htr_page(
    *,
    source_id: str,
    document_id: str,
    page_id: str,
    writer_id: str | None,
    sha_char: str,
    text: str = "مکتوب عثمانى",
) -> PageAnnotationDocument:
    reg = ProfileRegistry.from_yaml_file()
    spec = reg.get("ottoman_handwritten", allow_aliases=False)
    norm, srch, toks, unc = build_derived_texts_for_line(
        text,
        profile_id=spec.profile_id,
        normalization_policy_id=spec.normalization_policy_id,
        annotation_type=AnnotationType.TEXT_LINE,
    )
    bbox = BoundingBox(10, 10, 380, 56, CoordinateFrame.ORIGINAL_PAGE)
    events = (
        AuditEvent(
            event_id=f"evt_{page_id}_1",
            timestamp_utc="2026-12-08T00:00:00+00:00",
            actor_id="annotator_a",
            actor_role=ActorRole.ANNOTATOR,
            action=AuditAction.CREATED,
            previous_text_raw=None,
            new_text_raw=text,
            previous_bbox=None,
            new_bbox=bbox,
            previous_review_status=None,
            new_review_status=ReviewStatus.PENDING_REVIEW,
        ),
        AuditEvent(
            event_id=f"evt_{page_id}_2",
            timestamp_utc="2026-12-08T00:02:00+00:00",
            actor_id="reviewer_b",
            actor_role=ActorRole.REVIEWER,
            action=AuditAction.ACCEPTED,
            previous_text_raw=text,
            new_text_raw=text,
            previous_bbox=bbox,
            new_bbox=bbox,
            previous_review_status=ReviewStatus.PENDING_REVIEW,
            new_review_status=ReviewStatus.ACCEPTED,
        ),
    )
    return PageAnnotationDocument(
        schema_version="p04_page_annotations_v1",
        saved_at_utc="2026-12-08T00:05:00+00:00",
        source_id=source_id,
        document_id=document_id,
        page_id=page_id,
        page_index=0,
        page_image_rel_path=f"pages/{page_id}.png",
        page_image_sha256=sha_char * 64,
        page_width=400,
        page_height=100,
        profile_id=spec.profile_id,
        language_code=spec.language_code,
        script_code=spec.script_code,
        reading_direction=spec.reading_direction,
        text_modality=spec.text_modality,
        handwriting_style="ottoman_rika",
        writer_id=writer_id,
        normalization_policy_id=spec.normalization_policy_id,
        lines=(
            LineAnnotationRecord(
                line_id="line_0001",
                order_index=0,
                stream=StreamKind.PRIMARY,
                region_id=None,
                annotation_type=AnnotationType.TEXT_LINE,
                bbox=bbox,
                polygon=None,
                crop_rel_path=None,
                crop_sha256=None,
                text_raw=text,
                text_normalized=norm,
                text_search=srch,
                diacritics_status=DiacriticsStatus.ABSENT,
                special_tokens_used=toks,
                has_uncertainty=unc,
                uncertainty_notes="",
                annotator_id="annotator_a",
                annotated_at_utc="2026-12-08T00:00:00+00:00",
                review_status=ReviewStatus.ACCEPTED,
                reviewer_id="reviewer_b",
                reviewed_at_utc="2026-12-08T00:02:00+00:00",
                audit_trail=events,
            ),
        ),
    )


def _registry(tmp_path) -> SourceRegistry:
    header = ",".join(EXPECTED_CSV_COLUMNS)
    rows = [
        header,
        "src_htr_ok,ottoman_handwritten,archival_fixture,Ottoman Rika Fixture,Unknown,Archive,1905,ota,Arab,handwritten,ottoman_rika,true,s1,local://1,2026-12-08,approved,CC0-1.0,annotation;non_commercial_research_training,false,public_open,None,reviewer_b,2026-12-08,Approved",
    ]
    csv_path = tmp_path / "reg.csv"
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return SourceRegistry.from_csv(csv_path)


def _doc_meta(doc_writers: dict[str, str]):
    docs = {
        did: {
            "document_id": did,
            "source_id": "src_htr_ok",
            "profile_id": "ottoman_handwritten",
            "language_code": "ota",
            "script_code": "Arab",
            "writer_id": wid,
            "writer_identity_confidence": "verified_by_source" if wid != "unknown" else "unknown",
            "period": "1900-1910",
            "region": "istanbul",
            "document_type": "mektup",
            "pen_ink": "kamis_kalem",
            "writing_quality": "clear",
            "known_style": "ottoman_rika",
            "style_verified": True,
            "contains_personal_data": False,
            "access_control_policy": "public_open",
            "transcription_policy_id": "ottoman_htr_diplomatic_v1",
        }
        for did, wid in doc_writers.items()
    }
    return validate_ottoman_htr_document_metadata(
        {
            "schema_version": "p10_ottoman_htr_document_metadata_v1",
            "profile_id": "ottoman_handwritten",
            "experiment_kind": "real_archival_test",
            "warning": "Test.",
            "style_scope_decision": {
                "target_style": "ottoman_rika",
                "terminology_note": "Ottoman Rika != Arabic Ruqah",
                "decision_status": "approved_by_paleographic_reviewer",
                "reviewer_id": "reviewer_b",
                "decision_date": "2026-12-08",
                "evidence_notes": "Confirmed.",
            },
            "documents": docs,
        }
    )


def test_p04_default_split_policy_unchanged_and_deterministic(tmp_path) -> None:
    reg = _registry(tmp_path)
    pages = [
        _make_htr_page(source_id="src_htr_ok", document_id="d1", page_id="p1", writer_id="writer_01", sha_char="a"),
        _make_htr_page(source_id="src_htr_ok", document_id="d2", page_id="p2", writer_id="writer_02", sha_char="b"),
        _make_htr_page(source_id="src_htr_ok", document_id="d3", page_id="p3", writer_id="writer_03", sha_char="c"),
    ]
    cfg = SplitConfig(profile_id="ottoman_handwritten", random_seed=42)
    m1 = build_leakage_safe_split_manifest(pages, reg, cfg)
    m2 = build_leakage_safe_split_manifest(pages, reg, cfg)
    assert m1["split_policy"] == "document_writer_dhash_cluster_v1"
    assert m1["manifest_content_sha256"] == m2["manifest_content_sha256"]


def test_p10_writer_disjoint_unknown_writer_and_writer_seen_regimes(tmp_path) -> None:
    reg = _registry(tmp_path)

    # 1. Writer-disjoint (>=3 known writers)
    pages_3w = [
        _make_htr_page(source_id="src_htr_ok", document_id="d1", page_id="p1", writer_id="writer_01", sha_char="1"),
        _make_htr_page(source_id="src_htr_ok", document_id="d2", page_id="p2", writer_id="writer_02", sha_char="2"),
        _make_htr_page(source_id="src_htr_ok", document_id="d3", page_id="p3", writer_id="writer_03", sha_char="3"),
    ]
    res_dis = build_writer_aware_htr_splits(
        pages_3w, reg, _doc_meta({"d1": "writer_01", "d2": "writer_02", "d3": "writer_03"})
    )
    assert res_dis.audit["writer_regime"] == "writer_disjoint"
    assert res_dis.audit["is_writer_disjoint"] is True
    assert res_dis.audit["overlapping_writers_across_splits"] == []

    # 2. Unknown writers -> writer_unverified_document_disjoint with explicit warning
    pages_unk = [
        _make_htr_page(source_id="src_htr_ok", document_id="d1", page_id="p1", writer_id="unknown", sha_char="4"),
        _make_htr_page(source_id="src_htr_ok", document_id="d2", page_id="p2", writer_id="unknown", sha_char="5"),
        _make_htr_page(source_id="src_htr_ok", document_id="d3", page_id="p3", writer_id="writer_01", sha_char="6"),
    ]
    res_unk = build_writer_aware_htr_splits(
        pages_unk, reg, _doc_meta({"d1": "unknown", "d2": "unknown", "d3": "writer_01"})
    )
    assert res_unk.audit["writer_regime"] == "writer_unverified_document_disjoint"
    assert res_unk.audit["is_writer_disjoint"] is False
    assert res_unk.audit["unknown_writer_page_count"] == 2
    assert "WRITER-UNVERIFIED" in res_unk.audit["banner_text"]

    # 3. 2 known writers across 3 documents -> blocked by default, WRITER-SEEN with allow_writer_seen=True
    pages_2w = [
        _make_htr_page(source_id="src_htr_ok", document_id="d1", page_id="p1", writer_id="writer_01", sha_char="7"),
        _make_htr_page(source_id="src_htr_ok", document_id="d2", page_id="p2", writer_id="writer_01", sha_char="8"),
        _make_htr_page(source_id="src_htr_ok", document_id="d3", page_id="p3", writer_id="writer_02", sha_char="9"),
    ]
    meta_2w = _doc_meta({"d1": "writer_01", "d2": "writer_01", "d3": "writer_02"})
    with pytest.raises(InsufficientSplitClustersError, match="allow-writer-seen"):
        build_writer_aware_htr_splits(pages_2w, reg, meta_2w, allow_writer_seen=False)

    res_seen = build_writer_aware_htr_splits(pages_2w, reg, meta_2w, allow_writer_seen=True)
    assert res_seen.audit["writer_regime"] == "writer_seen_document_disjoint"
    assert res_seen.manifest["split_policy"] == "document_dhash_cluster_writer_seen_v1"
    assert res_seen.audit["overlapping_writers_across_splits"] == ["writer_01"]
    assert "WRITER-SEEN" in res_seen.audit["banner_text"]
