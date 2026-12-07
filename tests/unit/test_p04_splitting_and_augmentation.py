"""Unit tests for Phase P04 dHash near-duplicate detection, leakage-safe splitting, and augmentation."""

from __future__ import annotations

import numpy as np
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
    AugmentationConfig,
    AugmentationPolicyError,
    DEFAULT_AUGMENTATION_DIR,
    DatasetLeakageError,
    InsufficientSplitClustersError,
    LicenseGovernanceError,
    ProfileRegistry,
    SourceRegistry,
    SplitConfig,
    TrainingAugmentor,
    build_leakage_safe_split_manifest,
    compute_page_dhash,
    hamming_distance_64,
    verify_no_split_leakage,
)
from src.datasets.source_registry import EXPECTED_CSV_COLUMNS
from src.layout_analysis.models import BoundingBox, CoordinateFrame, StreamKind


def _make_page(
    *,
    source_id: str,
    document_id: str,
    page_id: str,
    page_index: int,
    profile_id: str,
    writer_id: str | None,
    handwriting_style: str | None,
    line_count: int = 2,
    review_status: ReviewStatus = ReviewStatus.ACCEPTED,
    sha_char: str = "a",
) -> PageAnnotationDocument:
    spec = ProfileRegistry.from_yaml_file().get(profile_id, allow_aliases=False)
    lines = []
    for i in range(line_count):
        txt = f"سطر {page_id} رقم {i}" if spec.reading_direction == "rtl" else f"Line {page_id} #{i}"
        norm, srch, toks, has_unc = build_derived_texts_for_line(
            txt,
            profile_id=spec.profile_id,
            normalization_policy_id=spec.normalization_policy_id,
            annotation_type=AnnotationType.TEXT_LINE,
        )
        bbox = BoundingBox(10, 10 + i * 30, 300, 34 + i * 30, CoordinateFrame.ORIGINAL_PAGE)
        events = [
            AuditEvent(
                event_id=f"e_{page_id}_{i}_1",
                timestamp_utc="2026-12-07T00:00:00+00:00",
                actor_id="ann_1",
                actor_role=ActorRole.ANNOTATOR,
                action=AuditAction.CREATED,
                previous_text_raw=None,
                new_text_raw=txt,
                previous_bbox=None,
                new_bbox=bbox,
                previous_review_status=None,
                new_review_status=ReviewStatus.PENDING_REVIEW,
            )
        ]
        rev_id = None
        rev_ts = None
        if review_status in (ReviewStatus.ACCEPTED, ReviewStatus.CORRECTED, ReviewStatus.REJECTED):
            rev_id = "rev_1"
            rev_ts = "2026-12-07T00:05:00+00:00"
            events.append(
                AuditEvent(
                    event_id=f"e_{page_id}_{i}_2",
                    timestamp_utc=rev_ts,
                    actor_id=rev_id,
                    actor_role=ActorRole.REVIEWER,
                    action=AuditAction.ACCEPTED,
                    previous_text_raw=txt,
                    new_text_raw=txt,
                    previous_bbox=bbox,
                    new_bbox=bbox,
                    previous_review_status=ReviewStatus.PENDING_REVIEW,
                    new_review_status=review_status,
                )
            )
        lines.append(
            LineAnnotationRecord(
                line_id=f"line_{i + 1:04d}",
                order_index=i,
                stream=StreamKind.PRIMARY,
                region_id=None,
                annotation_type=AnnotationType.TEXT_LINE,
                bbox=bbox,
                polygon=None,
                crop_rel_path=None,
                crop_sha256=None,
                text_raw=txt,
                text_normalized=norm,
                text_search=srch,
                diacritics_status=DiacriticsStatus.PARTIAL,
                special_tokens_used=toks,
                has_uncertainty=has_unc,
                uncertainty_notes="",
                annotator_id="ann_1",
                annotated_at_utc="2026-12-07T00:00:00+00:00",
                review_status=review_status,
                reviewer_id=rev_id,
                reviewed_at_utc=rev_ts,
                audit_trail=tuple(events),
            )
        )
    return PageAnnotationDocument(
        schema_version="p04_page_annotations_v1",
        saved_at_utc="2026-12-07T00:10:00+00:00",
        source_id=source_id,
        document_id=document_id,
        page_id=page_id,
        page_index=page_index,
        page_image_rel_path=f"pages/{page_id}.png",
        page_image_sha256=sha_char * 64,
        page_width=400,
        page_height=300,
        profile_id=spec.profile_id,
        language_code=spec.language_code,
        script_code=spec.script_code,
        reading_direction=spec.reading_direction,
        text_modality=spec.text_modality,
        handwriting_style=handwriting_style,
        writer_id=writer_id,
        normalization_policy_id=spec.normalization_policy_id,
        lines=tuple(lines),
    )


def test_dhash_similarity_for_near_duplicates_and_difference_for_distinct_pages() -> None:
    rng = np.random.default_rng(7)
    base = rng.integers(190, 250, size=(80, 160), dtype=np.uint8)
    base[18:34, 15:140] = 20
    shifted = np.clip(base.astype(np.int16) - 8, 0, 255).astype(np.uint8)

    distinct = np.full((80, 160), 245, dtype=np.uint8)
    distinct[45:65, 20:100] = 10

    h1 = compute_page_dhash(base)
    h2 = compute_page_dhash(shifted)
    h3 = compute_page_dhash(distinct)

    assert len(h1) == 16
    assert hamming_distance_64(h1, h1) == 0
    assert hamming_distance_64(h1, h2) <= 6
    assert hamming_distance_64(h1, h3) > 6


def test_document_writer_and_near_duplicate_splits_are_deterministic_and_leakage_free(tmp_path) -> None:
    header = ",".join(EXPECTED_CSV_COLUMNS)
    rows = [
        header,
        "src_ok,ar_handwritten,synth,AR HTR,Unk,Local,2026,ar,Arab,handwritten,ar_naskh,true,s1,local://1,2026-12-07,approved,CC0-1.0,annotation;general_training,false,public_open,None,rev,2026-12-07,OK",
        "src_rev,ar_handwritten,ext,Unrev,Unk,Ext,2026,ar,Arab,handwritten,ar_naskh,false,s2,local://2,2026-12-07,review_required,unverified,local_inspection,false,local_research_only,Cite,,,Pending",
        "src_rest,ar_handwritten,priv,Rest,Unk,Priv,2026,ar,Arab,handwritten,ar_naskh,false,s3,local://3,2026-12-07,restricted,private,none,true,private_access_controlled,None,rev,2026-12-07,No",
        "src_q,quran_mushaf_future,spec,Quran,N/A,Spec,2026,ar,Arab,printed,uthmani,false,s4,local://4,2026-12-07,review_required,specialist_policy_pending,local_inspection,false,local_research_only,None,,,Locked",
    ]
    csv_path = tmp_path / "reg.csv"
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    registry = SourceRegistry.from_csv(csv_path)

    docs = [
        # Writer 1 owns doc_a (2 pages) + doc_b (1 page) -> all must land in the same split
        _make_page(source_id="src_ok", document_id="doc_a", page_id="p1", page_index=0, profile_id="ar_handwritten", writer_id="w_1", handwriting_style="ar_naskh", sha_char="1"),
        _make_page(source_id="src_ok", document_id="doc_a", page_id="p2", page_index=1, profile_id="ar_handwritten", writer_id="w_1", handwriting_style="ar_naskh", sha_char="2"),
        _make_page(source_id="src_ok", document_id="doc_b", page_id="p3", page_index=0, profile_id="ar_handwritten", writer_id="w_1", handwriting_style="ar_naskh", sha_char="3"),
        # Writer 2 + Writer 3 (near-duplicate dHash pairs p4 & p5 must cluster together!)
        _make_page(source_id="src_ok", document_id="doc_c", page_id="p4", page_index=0, profile_id="ar_handwritten", writer_id="w_2", handwriting_style="ar_naskh", sha_char="4"),
        _make_page(source_id="src_ok", document_id="doc_d", page_id="p5", page_index=0, profile_id="ar_handwritten", writer_id="w_3", handwriting_style="ar_naskh", sha_char="5"),
        _make_page(source_id="src_ok", document_id="doc_e", page_id="p6", page_index=0, profile_id="ar_handwritten", writer_id="w_4", handwriting_style="ar_naskh", sha_char="6"),
        # Excluded sources & profile
        _make_page(source_id="src_rev", document_id="doc_rev", page_id="p_rev", page_index=0, profile_id="ar_handwritten", writer_id="w_5", handwriting_style="ar_naskh", sha_char="7"),
        _make_page(source_id="src_rest", document_id="doc_rest", page_id="p_rest", page_index=0, profile_id="ar_handwritten", writer_id="w_6", handwriting_style="ar_naskh", sha_char="8"),
        _make_page(source_id="src_q", document_id="doc_q", page_id="p_q", page_index=0, profile_id="quran_mushaf_future", writer_id=None, handwriting_style=None, sha_char="9"),
    ]
    dhashes = {
        "p1": "0000000000000000",
        "p2": "ffffffff00000000",
        "p3": "0000ffffffff0000",
        "p4": "0f0f0f0f0f0f0f0f",
        "p5": "0f0f0f0f0f0f0f0e",  # Hamming distance 1 from p4 -> forced into same cluster!
        "p6": "f0f0f0f0f0f0f0f0",
    }

    cfg = SplitConfig(profile_id="ar_handwritten", handwriting_style_filter="ar_naskh", random_seed=99)
    m1 = build_leakage_safe_split_manifest(docs, registry, cfg, page_dhashes=dhashes)
    m2 = build_leakage_safe_split_manifest(docs, registry, cfg, page_dhashes=dhashes)

    assert m1["manifest_content_sha256"] == m2["manifest_content_sha256"]
    assert m1["summary"]["total_eligible_clusters"] == 3
    assert m1["summary"]["total_excluded_records"] == 3
    assert len(m1["near_duplicate_clusters"]) == 1
    assert m1["near_duplicate_clusters"][0]["page_ids"] == ["p4", "p5"]

    # Check zero writer overlap and zero near-duplicate split mismatch
    verify_no_split_leakage(
        m1["splits"],
        split_granularity="document_or_writer",
        text_modality="handwritten",
        near_duplicate_hamming_threshold=6,
    )

    # Requesting quran_mushaf_future training manifest is refused
    with pytest.raises(LicenseGovernanceError):
        build_leakage_safe_split_manifest(docs, registry, SplitConfig(profile_id="quran_mushaf_future"))


def test_insufficient_clusters_and_review_flag_behavior(tmp_path) -> None:
    header = ",".join(EXPECTED_CSV_COLUMNS)
    row = "src_tr,tr_latin_print,synth,TR,Unk,Local,2026,tr,Latn,printed,sans,true,s1,local://1,2026-12-07,approved,CC0-1.0,annotation;general_training,false,public_open,None,rev,2026-12-07,OK"
    csv_path = tmp_path / "reg.csv"
    csv_path.write_text(f"{header}\n{row}\n", encoding="utf-8")
    registry = SourceRegistry.from_csv(csv_path)

    # Only 2 docs for 3 splits -> raises InsufficientSplitClustersError (no silent leaky line split)
    docs = [
        _make_page(source_id="src_tr", document_id="d1", page_id="p1", page_index=0, profile_id="tr_latin_print", writer_id=None, handwriting_style=None, review_status=ReviewStatus.PENDING_REVIEW, sha_char="1"),
        _make_page(source_id="src_tr", document_id="d2", page_id="p2", page_index=0, profile_id="tr_latin_print", writer_id=None, handwriting_style=None, review_status=ReviewStatus.PENDING_REVIEW, sha_char="2"),
    ]
    with pytest.raises(InsufficientSplitClustersError):
        build_leakage_safe_split_manifest(
            docs,
            registry,
            SplitConfig(profile_id="tr_latin_print", require_second_review=False),
        )

    # With 3 docs, require_second_review=True excludes pending_review, whereas False includes them
    docs3 = docs + [
        _make_page(source_id="src_tr", document_id="d3", page_id="p3", page_index=0, profile_id="tr_latin_print", writer_id=None, handwriting_style=None, review_status=ReviewStatus.PENDING_REVIEW, sha_char="3"),
    ]
    m_proto = build_leakage_safe_split_manifest(
        docs3,
        registry,
        SplitConfig(profile_id="tr_latin_print", require_second_review=False),
    )
    assert m_proto["summary"]["total_eligible_lines"] == 6


def test_training_augmentor_blocks_val_test_flips_and_is_deterministic() -> None:
    aug = TrainingAugmentor.from_policy_id("rtl_arabic_script_printed_v1")
    line_img = np.full((36, 140), 255, dtype=np.uint8)
    line_img[12:24, 20:120] = 20
    line_img[4:7, 50:53] = 20  # nuqta-like top dot
    line_img.setflags(write=False)

    # Strictly forbidden on val and test
    for split_name in ("val", "validation", "test"):
        with pytest.raises(AugmentationPolicyError):
            aug.augment_line(line_img, split_name=split_name, profile_id="ar_modern_print", seed=1)

    # Strictly forbidden for quran_mushaf_future
    with pytest.raises(AugmentationPolicyError):
        aug.augment_line(line_img, split_name="train", profile_id="quran_mushaf_future", seed=1)

    # Config rejects horizontal flip and non-train splits
    with pytest.raises(AugmentationPolicyError, match="horizontal_flip"):
        AugmentationConfig(
            policy_id="bad_flip",
            allowed_splits=("train",),
            allow_horizontal_flip=True,
            allow_vertical_flip=False,
            fill_value=255,
            small_rotation={"enabled": False},
            contrast_brightness={"enabled": False},
            mild_gaussian_blur={"enabled": False},
            scan_noise={"enabled": False},
            subtle_perspective={"enabled": False},
        )

    r1 = aug.augment_line(line_img, split_name="train", profile_id="ar_modern_print", seed=42)
    r2 = aug.augment_line(line_img, split_name="train", profile_id="ar_modern_print", seed=42)
    assert r1.image.shape == line_img.shape
    assert r1.image.dtype == np.uint8
    assert np.array_equal(r1.image, r2.image)

    # All shipped augmentation configs pass validation
    for cfg_path in sorted(DEFAULT_AUGMENTATION_DIR.glob("*.json")):
        loaded = AugmentationConfig.from_json_file(cfg_path)
        assert loaded.allow_horizontal_flip is False
        assert loaded.allowed_splits == ("train",)
