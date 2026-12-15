"""CLI to build writer-aware, style-gated HTR split manifests and audit sidecars (P10 & P11)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.annotation import (  # noqa: E402
    ActorRole,
    AnnotationType,
    AuditAction,
    AuditEvent,
    DiacriticsStatus,
    LineAnnotationRecord,
    PageAnnotationDocument,
    ReviewStatus,
    build_derived_texts_for_line,
    load_page_annotations,
)
from src.datasets.arabic_htr_audit import (  # noqa: E402
    load_and_validate_arabic_htr_document_metadata,
    validate_arabic_htr_document_metadata,
)
from src.datasets.exceptions import DatasetGovernanceError, InsufficientSplitClustersError  # noqa: E402
from src.datasets.htr_writer_split import build_writer_aware_htr_splits  # noqa: E402
from src.datasets.ottoman_htr_audit import (  # noqa: E402
    load_and_validate_ottoman_htr_document_metadata,
    validate_ottoman_htr_document_metadata,
)
from src.datasets.profiles import ProfileRegistry  # noqa: E402
from src.datasets.source_registry import (  # noqa: E402
    DEFAULT_SOURCE_REGISTRY_PATH,
    EXPECTED_CSV_COLUMNS,
    SourceRegistry,
)
from src.layout_analysis.models import BoundingBox, CoordinateFrame, StreamKind  # noqa: E402


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _make_htr_page(
    *,
    profile_id: str = "ottoman_handwritten",
    source_id: str,
    document_id: str,
    page_id: str,
    writer_id: str | None,
    handwriting_style: str,
    text: str,
    sha_char: str,
) -> PageAnnotationDocument:
    reg = ProfileRegistry.from_yaml_file()
    spec = reg.get(profile_id, allow_aliases=False)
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
            actor_id="annotator_htr",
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
            actor_id="paleographer_01",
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
        handwriting_style=handwriting_style,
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
                annotator_id="annotator_htr",
                annotated_at_utc="2026-12-08T00:00:00+00:00",
                review_status=ReviewStatus.ACCEPTED,
                reviewer_id="paleographer_01",
                reviewed_at_utc="2026-12-08T00:02:00+00:00",
                audit_trail=events,
            ),
        ),
    )


def run_self_test() -> int:
    """Verify style-scope gate, writer-disjoint splitting, and labeled writer-seen fallback."""
    header = ",".join(EXPECTED_CSV_COLUMNS)
    rows = [
        header,
        "src_htr_approved,ottoman_handwritten,archival_fixture,Ottoman Rika Fixture,Unknown,Archive,1905,ota,Arab,handwritten,ottoman_rika,true,s1,local://1,2026-12-08,approved,CC0-1.0,annotation;non_commercial_research_training,false,public_open,None,paleographer_01,2026-12-08,Approved",
        "src_htr_priv,ottoman_handwritten,private_archive,Restricted Private Letter,Unknown,Private,1915,ota,Arab,handwritten,ottoman_rika,false,s2,local://2,2026-12-08,restricted,private,none,true,private_access_controlled,None,paleographer_01,2026-12-08,Restricted",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        reg_csv = tmp_dir / "reg.csv"
        reg_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        reg = SourceRegistry.from_csv(reg_csv)

        def _doc_rec(did: str, wid: str) -> dict[str, object]:
            return {
                "document_id": did,
                "source_id": "src_htr_approved",
                "profile_id": "ottoman_handwritten",
                "language_code": "ota",
                "script_code": "Arab",
                "writer_id": wid,
                "writer_identity_confidence": "verified_by_source" if wid != "unknown" else "unknown",
                "period": "1900-1910",
                "region": "istanbul",
                "document_type": "mektup",
                "pen_ink": "kamis_kalem_is_murekkebi",
                "writing_quality": "clear",
                "known_style": "ottoman_rika",
                "style_verified": True,
                "contains_personal_data": False,
                "access_control_policy": "public_open",
                "transcription_policy_id": "ottoman_htr_diplomatic_v1",
            }

        # 1. Style gate blocks pending_reviewer
        pending_meta = validate_ottoman_htr_document_metadata(
            {
                "schema_version": "p10_ottoman_htr_document_metadata_v1",
                "profile_id": "ottoman_handwritten",
                "experiment_kind": "real_archival_test",
                "warning": "test",
                "style_scope_decision": {
                    "target_style": "ottoman_rika",
                    "terminology_note": "Ottoman Rika != Arabic Ruqah",
                    "decision_status": "pending_reviewer",
                    "reviewer_id": None,
                    "decision_date": None,
                    "evidence_notes": "Pending review.",
                },
                "documents": {
                    "d1": _doc_rec("d1", "writer_01"),
                    "d2": _doc_rec("d2", "writer_02"),
                    "d3": _doc_rec("d3", "writer_03"),
                },
            }
        )
        pages_3w = [
            _make_htr_page(source_id="src_htr_approved", document_id="d1", page_id="p1", writer_id="writer_01", handwriting_style="ottoman_rika", text="مکتوب اول", sha_char="a"),
            _make_htr_page(source_id="src_htr_approved", document_id="d2", page_id="p2", writer_id="writer_02", handwriting_style="ottoman_rika", text="مکتوب ثانی", sha_char="b"),
            _make_htr_page(source_id="src_htr_approved", document_id="d3", page_id="p3", writer_id="writer_03", handwriting_style="ottoman_rika", text="مکتوب ثالث", sha_char="c"),
            _make_htr_page(source_id="src_htr_priv", document_id="d_priv", page_id="p_priv", writer_id="writer_04", handwriting_style="ottoman_rika", text="سرى", sha_char="d"),
        ]
        try:
            build_writer_aware_htr_splits(pages_3w, reg, pending_meta)
            raise AssertionError("Expected DatasetGovernanceError for pending_reviewer decision.")
        except DatasetGovernanceError:
            pass

        # 2. Approved style gate + 3 writers -> writer_disjoint + restricted excluded
        approved_meta = validate_ottoman_htr_document_metadata(
            {
                "schema_version": "p10_ottoman_htr_document_metadata_v1",
                "profile_id": "ottoman_handwritten",
                "experiment_kind": "real_archival_test",
                "warning": "test",
                "style_scope_decision": {
                    "target_style": "ottoman_rika",
                    "terminology_note": "Ottoman Rika != Arabic Ruqah",
                    "decision_status": "approved_by_paleographic_reviewer",
                    "reviewer_id": "paleographer_01",
                    "decision_date": "2026-12-08",
                    "evidence_notes": "Verified Ottoman Rika.",
                },
                "documents": {
                    "d1": _doc_rec("d1", "writer_01"),
                    "d2": _doc_rec("d2", "writer_02"),
                    "d3": _doc_rec("d3", "writer_03"),
                },
            }
        )
        res_disjoint = build_writer_aware_htr_splits(
            pages_3w,
            reg,
            approved_meta,
            manifest_output_path=tmp_dir / "disjoint.json",
            audit_output_path=tmp_dir / "disjoint_audit.json",
        )
        assert res_disjoint.audit["writer_regime"] == "writer_disjoint"
        assert res_disjoint.audit["is_writer_disjoint"] is True
        assert res_disjoint.manifest["summary"]["total_excluded_records"] == 1

        # 3. 2 writers across 3 docs -> blocked without allow_writer_seen, allowed with WRITER-SEEN label
        pages_2w = [
            _make_htr_page(source_id="src_htr_approved", document_id="d1", page_id="p1", writer_id="writer_01", handwriting_style="ottoman_rika", text="سطر اول", sha_char="1"),
            _make_htr_page(source_id="src_htr_approved", document_id="d2", page_id="p2", writer_id="writer_01", handwriting_style="ottoman_rika", text="سطر ثانی", sha_char="2"),
            _make_htr_page(source_id="src_htr_approved", document_id="d3", page_id="p3", writer_id="writer_02", handwriting_style="ottoman_rika", text="سطر ثالث", sha_char="3"),
        ]
        meta_2w = validate_ottoman_htr_document_metadata(
            {
                "schema_version": "p10_ottoman_htr_document_metadata_v1",
                "profile_id": "ottoman_handwritten",
                "experiment_kind": "real_archival_test",
                "warning": "test",
                "style_scope_decision": approved_meta.style_scope_decision.to_dict(),
                "documents": {
                    "d1": _doc_rec("d1", "writer_01"),
                    "d2": _doc_rec("d2", "writer_01"),
                    "d3": _doc_rec("d3", "writer_02"),
                },
            }
        )
        try:
            build_writer_aware_htr_splits(pages_2w, reg, meta_2w, allow_writer_seen=False)
            raise AssertionError("Expected InsufficientSplitClustersError when allow_writer_seen=False.")
        except InsufficientSplitClustersError:
            pass

        res_seen = build_writer_aware_htr_splits(pages_2w, reg, meta_2w, allow_writer_seen=True)
        assert res_seen.audit["writer_regime"] == "writer_seen_document_disjoint"
        assert res_seen.manifest["split_policy"] == "document_dhash_cluster_writer_seen_v1"
        assert "WRITER-SEEN" in res_seen.audit["banner_text"]

        # 4. Phase P11 Arabic HTR multi-style writer-disjoint split & support classification
        ar_rows = [
            header,
            "src_ar_htr_ok,ar_handwritten,archival_fixture,Arabic Naskh Fixture,Unknown,Archive,1850,ar,Arab,handwritten,ar_naskh,true,s_ar1,local://ar1,2026-12-15,approved,CC0-1.0,annotation;non_commercial_research_training,false,public_open,None,paleographer_ar_01,2026-12-15,Approved",
        ]
        ar_csv = tmp_dir / "ar_reg.csv"
        ar_csv.write_text("\n".join(ar_rows) + "\n", encoding="utf-8")
        ar_reg = SourceRegistry.from_csv(ar_csv)

        def _ar_doc_rec(did: str, wid: str, st: str) -> dict[str, object]:
            return {
                "document_id": did,
                "source_id": "src_ar_htr_ok",
                "profile_id": "ar_handwritten",
                "language_code": "ar",
                "script_code": "Arab",
                "writer_id": wid,
                "writer_identity_confidence": "verified_by_source",
                "period": "19th_c",
                "region": "cairo",
                "source_tradition": "mashriqi_naskh_codex",
                "manuscript_type": "codex_treatise",
                "scan_quality": "clean_300dpi",
                "pen_ink": "reed_pen_black",
                "writing_quality": "clear",
                "known_style": st,
                "style_verified": True,
                "style_sample_count_inspected": 3,
                "style_evidence_source": "multi_folio_paleographic_review",
                "language_verification_note": "Verified Arabic codex.",
                "contains_personal_data": False,
                "access_control_policy": "public_open",
                "transcription_policy_id": "ar_htr_diplomatic_v1",
            }

        ar_meta = validate_arabic_htr_document_metadata(
            {
                "schema_version": "p11_ar_htr_document_metadata_v1",
                "profile_id": "ar_handwritten",
                "experiment_kind": "real_archival_test",
                "warning": "test",
                "style_scope_decision": {
                    "style_policy": "stratified_multi_style",
                    "primary_target_style": "ar_naskh",
                    "included_styles": ["ar_naskh", "ar_ruqah"],
                    "terminology_note": "ar_ruqah kept distinct from ottoman_rika.",
                    "decision_status": "approved_by_paleographic_reviewer",
                    "reviewer_id": "paleographer_ar_01",
                    "decision_date": "2026-12-15",
                    "evidence_notes": "Multi-folio check.",
                },
                "documents": {
                    "da1": _ar_doc_rec("da1", "writer_01", "ar_naskh"),
                    "da2": _ar_doc_rec("da2", "writer_02", "ar_naskh"),
                    "da3": _ar_doc_rec("da3", "writer_03", "ar_naskh"),
                    "da4": _ar_doc_rec("da4", "writer_04", "ar_ruqah"),
                },
            }
        )
        ar_pages = [
            _make_htr_page(profile_id="ar_handwritten", source_id="src_ar_htr_ok", document_id="da1", page_id="pa1", writer_id="writer_01", handwriting_style="ar_naskh", text="كِتَابُ الْعِلْمِ", sha_char="e"),
            _make_htr_page(profile_id="ar_handwritten", source_id="src_ar_htr_ok", document_id="da2", page_id="pa2", writer_id="writer_02", handwriting_style="ar_naskh", text="فَصْلٌ فِي الْأَدَبِ", sha_char="f"),
            _make_htr_page(profile_id="ar_handwritten", source_id="src_ar_htr_ok", document_id="da3", page_id="pa3", writer_id="writer_03", handwriting_style="ar_naskh", text="ذٰلِكَ الْبَيَانُ", sha_char="0"),
            _make_htr_page(profile_id="ar_handwritten", source_id="src_ar_htr_ok", document_id="da4", page_id="pa4", writer_id="writer_04", handwriting_style="ar_ruqah", text="رِسَالَةٌ قَدِيمَةٌ", sha_char="1"),
        ]
        ar_res = build_writer_aware_htr_splits(
            ar_pages,
            ar_reg,
            ar_meta,
            profile_id="ar_handwritten",
            manifest_output_path=tmp_dir / "ar_disjoint.json",
            audit_output_path=tmp_dir / "ar_disjoint_audit.json",
        )
        assert ar_res.audit["profile_id"] == "ar_handwritten"
        assert ar_res.audit["is_writer_disjoint"] is True
        assert ar_res.audit["style_support_matrix"]["ar_thuluth"]["support_label"] == "unsupported"
        assert ar_res.audit["style_support_matrix"]["ar_ruqah"]["support_label"] == "experimental"

    print("[PASS] Phase P10/P11 writer-aware HTR split builder self-test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Build style-gated, writer-aware Phase P10/P11 HTR split manifest & audit sidecar."
    )
    parser.add_argument(
        "--profile",
        choices=("ottoman_handwritten", "ar_handwritten"),
        default="ottoman_handwritten",
        help="HTR profile ID (default: ottoman_handwritten).",
    )
    parser.add_argument("--annotations-dir", type=Path, help="Directory with *.annotations.json files.")
    parser.add_argument("--registry", type=Path, default=DEFAULT_SOURCE_REGISTRY_PATH)
    parser.add_argument("--document-metadata", type=Path, help="Path to HTR document metadata JSON.")
    parser.add_argument("--output-manifest", type=Path, help="Output split manifest JSON path.")
    parser.add_argument("--output-audit", type=Path, default=None, help="Output writer_split_audit.json path.")
    parser.add_argument("--dataset-version", type=str, default="v0.1.0")
    parser.add_argument("--handwriting-style", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--allow-writer-seen", action="store_true")
    parser.add_argument("--allow-synthetic-pipeline-validation", action="store_true")
    parser.add_argument("--allow-unreviewed-annotations", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.annotations_dir or not args.document_metadata or not args.output_manifest:
        parser.error("--annotations-dir, --document-metadata, and --output-manifest are required unless --self-test.")

    ann_files = sorted(args.annotations_dir.rglob("*.annotations.json"))
    if not ann_files:
        raise FileNotFoundError(f"No '*.annotations.json' files found under '{args.annotations_dir}'.")

    page_docs = [load_page_annotations(p) for p in ann_files]
    registry = SourceRegistry.from_csv(args.registry)
    if args.profile == "ar_handwritten":
        htr_meta = load_and_validate_arabic_htr_document_metadata(args.document_metadata)
    else:
        htr_meta = load_and_validate_ottoman_htr_document_metadata(args.document_metadata)
    audit_path = args.output_audit or (args.output_manifest.parent / "writer_split_audit.json")

    res = build_writer_aware_htr_splits(
        page_docs,
        registry,
        htr_meta,
        profile_id=args.profile,
        dataset_version=args.dataset_version,
        handwriting_style_filter=args.handwriting_style,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
        require_second_review=not args.allow_unreviewed_annotations,
        allow_writer_seen=args.allow_writer_seen,
        allow_synthetic_pipeline_validation=args.allow_synthetic_pipeline_validation,
        manifest_output_path=args.output_manifest,
        audit_output_path=audit_path,
    )
    print(f"[DONE] Saved HTR split manifest : {res.manifest_path}")
    print(f"[DONE] Saved writer split audit : {res.audit_path}")
    print(f"Regime                          : {res.audit['writer_regime']} ({res.audit['banner_text']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
