"""Unit tests for Phase P08 historical Arabic profile, diplomatic policy, Unicode, and metadata audit."""

from __future__ import annotations

import json
from pathlib import Path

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
    DatasetSchemaValidationError,
    ProfileRegistry,
    SourceRegistry,
    SplitConfig,
    audit_arabic_script_language_indicators,
    build_leakage_safe_split_manifest,
    validate_historical_document_metadata,
)
from src.datasets.source_registry import EXPECTED_CSV_COLUMNS
from src.layout_analysis.models import BoundingBox, CoordinateFrame, StreamKind
from src.model import (
    CharacterSet,
    CharsetValidationError,
    SpecialTokenInTargetError,
    UnknownCharacterError,
)
from src.unicode_text import (
    build_historical_arabic_search_variants,
    classify_diacritic_density_bucket,
    compute_arabic_joining_positions,
    compute_diacritic_density,
    fold_historical_arabic_archaic_letters_for_search,
)


def test_historical_profile_config_and_charset_isolation() -> None:
    cfg_path = Path("configs/profiles/ar_historical_print.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["profile_id"] == "ar_historical_print"
    assert cfg["language_code"] == "ar"
    assert cfg["script_code"] == "Arab"
    assert cfg["reading_direction"] == "rtl"
    assert cfg["text_modality"] == "printed"
    assert cfg["transcription_policy_id"] == "ar_historical_diplomatic_v1"
    assert cfg["normalization_policy_id"] == "ar_historical_norm_v1"

    reg = ProfileRegistry.from_yaml_file()
    spec = reg.get("ar_historical_print", allow_aliases=False)
    assert spec.charset_policy_id == "ar_historical_print_v1"

    hist_cs = CharacterSet.for_profile("ar_historical_print", registry=reg)
    mod_cs = CharacterSet.for_profile("ar_modern_print", registry=reg)
    assert hist_cs.vocab_size == 95
    assert hist_cs.num_classes == 96
    assert hist_cs.charset_sha256 != mod_cs.charset_sha256

    sample = "الڢِڧْهُ و رَسْمُ ٮَ و ٯْ٭ هٰذَا اهـ"
    ids = hist_cs.encode(sample, profile_id="ar_historical_print")
    assert hist_cs.decode_indices(ids) == sample

    # Reject presentation forms, Ottoman/Persian letters, Latin letters, and raw special tokens.
    for bad in ("پ", "چ", "ژ", "گ", "ڭ", "A", "\uFE8E", "\uFD3E"):
        with pytest.raises((UnknownCharacterError, CharsetValidationError)):
            hist_cs.encode(f"كتاب {bad}", profile_id="ar_historical_print")

    with pytest.raises(SpecialTokenInTargetError):
        hist_cs.encode("باب [[LACUNA]] الأول", profile_id="ar_historical_print")


def test_historical_joining_diacritic_density_and_non_destructive_search_folding() -> None:
    # Archaic dotless & Maghrebi letters must join as Dual_Joining.
    assert compute_arabic_joining_positions("ڢڧ") == ("initial", "final")
    assert compute_arabic_joining_positions("لٮٯ") == ("initial", "medial", "final")

    d_zero = compute_diacritic_density("الكتاب القديم")
    d_sparse = compute_diacritic_density("الكِتاب القَديم")
    d_dense = compute_diacritic_density("الكِتَابُ القَدِيمُ")
    assert d_zero == 0.0
    assert classify_diacritic_density_bucket(d_zero) == "unvocalized_0.00"
    assert 0.0 < d_sparse <= 0.25
    assert classify_diacritic_density_bucket(d_sparse) == "sparse_0.01_to_0.25"
    assert d_dense > 0.25
    assert classify_diacritic_density_bucket(d_dense) == "dense_gt_0.25"

    # Diplomatic raw & NFC normalized keep ڢ ڧ ٯ ٮ ٰ ـ harakat and ة/ى untouched.
    raw = "الڢِڧْهُ و ٯْ و ٮَ هٰذَا مَدْرَسَةٌ عَلَى سَلْمَى اهـ"
    forms = build_historical_arabic_search_variants(raw)
    assert forms.text_raw == raw
    assert forms.text_normalized == raw
    assert "ڢ" in forms.text_search_diacritic_insensitive
    assert "ڧ" in forms.text_search_diacritic_insensitive

    # Historical search folding collapses ONLY unambiguous ڢ->ف, ڧ/ٯ->ق (+ alef), NEVER guessing ٮ or merging ة/ه or ى/ي!
    folded = forms.text_search_historical_folded
    assert "الفقه" in folded
    assert "ق" in folded
    assert "ٮ" in folded
    assert "مدرسة" in folded and "على" in folded and "سلمى" in folded
    assert fold_historical_arabic_archaic_letters_for_search("ٮ ٯ ڢ ڧ") == "ٮ ق ف ق"


def test_historical_document_metadata_validation_and_language_indicator_audit() -> None:
    valid_payload = {
        "schema_version": "p08_historical_document_metadata_v1",
        "profile_id": "ar_historical_print",
        "experiment_kind": "unit_test",
        "warning": "Test fixture.",
        "documents": {
            "doc_1": {
                "document_id": "doc_1",
                "source_id": "src_1",
                "profile_id": "ar_historical_print",
                "language_code": "ar",
                "script_code": "Arab",
                "language_verification_note": "Verified Bulaq Arabic edition.",
                "printing_period": "19th_c_early_movable_type_1820_1880",
                "printing_region": "cairo_bulaq",
                "typeface_or_print_style": "historical_bulaq_naskh",
                "font_style": "historical_bulaq_naskh",
                "print_technology": "movable_type",
                "source_edition": "Bulaq 1275 AH",
                "scan_quality": "aged_yellowed_foxing",
                "damage_level": "moderate",
                "diacritics_regime": "partial",
                "editorial_transcription_policy_id": "ar_historical_diplomatic_v1",
                "policy_approval_status": "approved_by_domain_reviewer",
                "has_marginalia_or_handwritten_notes": True,
                "marginalia_separation_policy": "primary_and_footnote_only",
            }
        },
    }
    parsed = validate_historical_document_metadata(valid_payload, manifest_document_ids=["doc_1"])
    assert parsed["doc_1"].damage_level == "moderate"

    bad_missing_period = json.loads(json.dumps(valid_payload))
    del bad_missing_period["documents"]["doc_1"]["printing_period"]
    with pytest.raises(DatasetSchemaValidationError, match="printing_period"):
        validate_historical_document_metadata(bad_missing_period)

    bad_lang = json.loads(json.dumps(valid_payload))
    bad_lang["documents"]["doc_1"]["language_code"] = "ota"
    with pytest.raises(DatasetSchemaValidationError, match="language_code"):
        validate_historical_document_metadata(bad_lang)

    bad_damage = json.loads(json.dumps(valid_payload))
    bad_damage["documents"]["doc_1"]["damage_level"] = "catastrophic"
    with pytest.raises(DatasetSchemaValidationError, match="damage_level"):
        validate_historical_document_metadata(bad_damage)

    # Language audit flags Ottoman/Persian indicators and never infers Arabic from script alone.
    ota_audit = audit_arabic_script_language_indicators("پاشا چشمه", declared_language_code="ar")
    assert ota_audit["contains_non_arabic_script_indicators"] is True
    assert ota_audit["requires_metadata_verification"] is True
    assert any("پ" in w or "Ottoman" in w for w in ota_audit["warnings"])

    ar_audit = audit_arabic_script_language_indicators("كتاب العلم", declared_language_code="ar")
    assert ar_audit["contains_non_arabic_script_indicators"] is False
    assert ar_audit["requires_metadata_verification"] is True


def test_splitter_excludes_marginalia_special_tokens_and_unapproved_sources(tmp_path: Path) -> None:
    header = ",".join(EXPECTED_CSV_COLUMNS)
    rows = [
        header,
        "src_ok,ar_historical_print,synth,Hist OK,Unk,Local,1880,ar,Arab,printed,historical_bulaq_naskh,true,h1,local://h1,2026-12-08,approved,CC0-1.0,annotation;general_training,false,public_open,None,rev,2026-12-08,OK",
        "src_rev,ar_historical_print,ext,Hist Candidate,Unk,Zenodo,1880,ar,Arab,printed,printed_historical,false,h2,local://h2,2026-12-08,review_required,CC-BY-NC-SA-4.0_unverified_local_check,local_inspection,false,local_research_only,Cite,,,Pending",
        "src_ota,ottoman_print,synth,Ottoman Print,Unk,Local,1910,ota,Arab,printed,nesih_print,true,o1,local://o1,2026-12-08,approved,CC0-1.0,annotation;general_training,false,public_open,None,rev,2026-12-08,OK",
    ]
    csv_path = tmp_path / "reg.csv"
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    registry = SourceRegistry.from_csv(csv_path)

    def _build_doc(
        doc_id: str,
        page_id: str,
        source_id: str,
        profile_id: str,
        line_specs: list[tuple[str, StreamKind]],
        sha_ch: str,
    ) -> PageAnnotationDocument:
        spec = ProfileRegistry.from_yaml_file().get(profile_id, allow_aliases=False)
        line_recs = []
        for idx, (txt, stream) in enumerate(line_specs):
            norm, srch, toks, has_unc = build_derived_texts_for_line(
                txt,
                profile_id=spec.profile_id,
                normalization_policy_id=spec.normalization_policy_id,
                annotation_type=AnnotationType.TEXT_LINE,
            )
            bb = BoundingBox(10, 10 + idx * 30, 300, 34 + idx * 30, CoordinateFrame.ORIGINAL_PAGE)
            line_recs.append(
                LineAnnotationRecord(
                    line_id=f"line_{idx + 1:04d}",
                    order_index=idx,
                    stream=stream,
                    region_id=None,
                    annotation_type=AnnotationType.TEXT_LINE,
                    bbox=bb,
                    polygon=None,
                    crop_rel_path=None,
                    crop_sha256=None,
                    text_raw=txt,
                    text_normalized=norm,
                    text_search=srch,
                    diacritics_status=DiacriticsStatus.ABSENT,
                    special_tokens_used=toks,
                    has_uncertainty=has_unc,
                    uncertainty_notes="",
                    annotator_id="ann_1",
                    annotated_at_utc="2026-12-08T00:00:00+00:00",
                    review_status=ReviewStatus.ACCEPTED,
                    reviewer_id="rev_1",
                    reviewed_at_utc="2026-12-08T00:05:00+00:00",
                    audit_trail=(
                        AuditEvent("e1", "2026-12-08T00:00:00+00:00", "ann_1", ActorRole.ANNOTATOR, AuditAction.CREATED, None, txt, None, bb, None, ReviewStatus.PENDING_REVIEW),
                        AuditEvent("e2", "2026-12-08T00:05:00+00:00", "rev_1", ActorRole.REVIEWER, AuditAction.ACCEPTED, txt, txt, bb, bb, ReviewStatus.PENDING_REVIEW, ReviewStatus.ACCEPTED),
                    ),
                )
            )
        return PageAnnotationDocument(
            schema_version="p04_page_annotations_v1",
            saved_at_utc="2026-12-08T00:10:00+00:00",
            source_id=source_id,
            document_id=doc_id,
            page_id=page_id,
            page_index=0,
            page_image_rel_path=f"pages/{page_id}.png",
            page_image_sha256=sha_ch * 64,
            page_width=400,
            page_height=300,
            profile_id=spec.profile_id,
            language_code=spec.language_code,
            script_code=spec.script_code,
            reading_direction=spec.reading_direction,
            text_modality=spec.text_modality,
            handwriting_style=None,
            writer_id=None,
            normalization_policy_id=spec.normalization_policy_id,
            lines=tuple(line_recs),
        )

    docs = [
        _build_doc(
            "d1",
            "p1",
            "src_ok",
            "ar_historical_print",
            [
                ("سطر رئيسي أول", StreamKind.PRIMARY),
                ("حاشية هامشية", StreamKind.MARGINALIA),
                ("باب [[LACUNA]] الأول", StreamKind.PRIMARY),
            ],
            "1",
        ),
        _build_doc("d2", "p2", "src_ok", "ar_historical_print", [("سطر رئيسي ثاني", StreamKind.PRIMARY)], "2"),
        _build_doc("d3", "p3", "src_ok", "ar_historical_print", [("سطر رئيسي ثالث", StreamKind.PRIMARY)], "3"),
        _build_doc("d_rev", "p_rev", "src_rev", "ar_historical_print", [("مصدر غير مراجع", StreamKind.PRIMARY)], "4"),
        _build_doc("d_ota", "p_ota", "src_ota", "ottoman_print", [("پاشا چشمه", StreamKind.PRIMARY)], "5"),
    ]
    manifest = build_leakage_safe_split_manifest(
        docs,
        registry,
        SplitConfig(
            profile_id="ar_historical_print",
            allowed_streams=("primary", "footnote"),
            exclude_special_token_lines=True,
            random_seed=42,
        ),
    )
    assert manifest["summary"]["total_eligible_lines"] == 3
    reasons = [r for item in manifest["excluded_records"] for r in item["reasons"]]
    assert "excluded_stream:marginalia" in reasons
    assert "unresolved_special_token_for_ctc" in reasons
    assert any(r.startswith("license_status_not_approved") for r in reasons)
    assert "different_profile:ottoman_print" in reasons
