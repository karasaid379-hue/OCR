"""CLI tool and self-test for building leakage-safe, license-gated dataset split manifests."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np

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
    save_page_annotations,
)
from src.datasets import (  # noqa: E402
    DEFAULT_SOURCE_REGISTRY_PATH,
    EXPECTED_CSV_COLUMNS,
    ProfileRegistry,
    SourceRegistry,
    SplitConfig,
    build_leakage_safe_split_manifest,
    compute_page_dhash,
    save_split_manifest,
    validate_dataset_split_manifest,
)
from src.layout_analysis.models import BoundingBox, CoordinateFrame, StreamKind  # noqa: E402


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _make_demo_page_doc(
    *,
    source_id: str,
    document_id: str,
    page_id: str,
    page_index: int,
    profile_id: str,
    writer_id: str | None,
    handwriting_style: str | None,
    line_texts: list[str],
    review_status: ReviewStatus = ReviewStatus.ACCEPTED,
    image_sha: str | None = None,
) -> PageAnnotationDocument:
    prof_reg = ProfileRegistry.from_yaml_file()
    spec = prof_reg.get(profile_id, allow_aliases=False)
    sha = image_sha or (f"{abs(hash(page_id)):064x}"[:64])
    lines: list[LineAnnotationRecord] = []
    for idx, txt in enumerate(line_texts):
        norm, srch, toks, has_unc = build_derived_texts_for_line(
            txt,
            profile_id=spec.profile_id,
            normalization_policy_id=spec.normalization_policy_id,
            annotation_type=AnnotationType.TEXT_LINE,
        )
        bbox = BoundingBox(20, 20 + idx * 40, 400, 50 + idx * 40, CoordinateFrame.ORIGINAL_PAGE)
        events = [
            AuditEvent(
                event_id=f"evt_{page_id}_{idx}_1",
                timestamp_utc="2026-12-07T00:00:00+00:00",
                actor_id="annotator_a",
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
            rev_id = "reviewer_b"
            rev_ts = "2026-12-07T00:05:00+00:00"
            events.append(
                AuditEvent(
                    event_id=f"evt_{page_id}_{idx}_2",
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
                line_id=f"line_{idx + 1:04d}",
                order_index=idx,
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
                annotator_id="annotator_a",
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
        page_image_sha256=sha,
        page_width=500,
        page_height=400,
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


def run_self_test() -> int:
    """Verify deterministic writer/doc/dHash clustering and strict license exclusion."""
    header = ",".join(EXPECTED_CSV_COLUMNS)
    rows = [
        header,
        "src_htr_ok,ottoman_handwritten,synth,Ottoman HTR Ok,Unknown,Local,2026,ota,Arab,handwritten,ottoman_rika,true,s1,local://1,2026-12-07,approved,CC0-1.0,annotation;general_training,false,public_open,None,rev_01,2026-12-07,Approved",
        "src_htr_unrev,ottoman_handwritten,ext,Unreviewed,Unknown,Ext,2026,ota,Arab,handwritten,ottoman_rika,false,s2,local://2,2026-12-07,review_required,unverified,local_inspection,false,local_research_only,Cite,,,Pending",
        "src_htr_rest,ottoman_handwritten,priv,Restricted,Unknown,Priv,2026,ota,Arab,handwritten,ottoman_rika,false,s3,local://3,2026-12-07,restricted,private,none,true,private_access_controlled,None,rev_01,2026-12-07,Restricted",
        "src_quran_blk,quran_mushaf_future,spec,Mushaf,N/A,Spec,2026,ar,Arab,printed,uthmani,false,s4,local://4,2026-12-07,review_required,specialist_policy_pending,local_inspection,false,local_research_only,None,,,Locked",
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        reg_csv = tmp / "registry.csv"
        reg_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        registry = SourceRegistry.from_csv(reg_csv)

        # Create 4 approved HTR documents across 3 writers (writer_1 has doc_1 & doc_2; plus near-duplicate copy of page_1)
        rng = np.random.default_rng(123)
        img_p1 = rng.integers(200, 255, size=(64, 128), dtype=np.uint8)
        img_p1[20:32, 10:110] = 20
        img_p1_dup = np.clip(img_p1.astype(np.int16) - 6, 0, 255).astype(np.uint8)
        img_p3 = np.full((64, 128), 245, dtype=np.uint8)
        img_p3[10:25, 40:120] = 15
        img_p4 = np.full((64, 128), 245, dtype=np.uint8)
        img_p4[40:55, 10:80] = 15

        dhashes = {
            "p1": compute_page_dhash(img_p1),
            "p2_dup": compute_page_dhash(img_p1_dup),
            "p3": compute_page_dhash(img_p3),
            "p4": compute_page_dhash(img_p4),
        }

        docs = [
            _make_demo_page_doc(
                source_id="src_htr_ok", document_id="doc_1", page_id="p1", page_index=0,
                profile_id="ottoman_handwritten", writer_id="writer_A", handwriting_style="ottoman_rika",
                line_texts=["خط أول", "خط ثاني", "خط ثالث"], image_sha="a" * 64,
            ),
            _make_demo_page_doc(
                source_id="src_htr_ok", document_id="doc_2", page_id="p2_dup", page_index=0,
                profile_id="ottoman_handwritten", writer_id="writer_A", handwriting_style="ottoman_rika",
                line_texts=["نسخة مكررة"], image_sha="b" * 64,
            ),
            _make_demo_page_doc(
                source_id="src_htr_ok", document_id="doc_3", page_id="p3", page_index=0,
                profile_id="ottoman_handwritten", writer_id="writer_B", handwriting_style="ottoman_rika",
                line_texts=["مکتوب ثانی", "سطر دوم"], image_sha="c" * 64,
            ),
            _make_demo_page_doc(
                source_id="src_htr_ok", document_id="doc_4", page_id="p4", page_index=0,
                profile_id="ottoman_handwritten", writer_id="writer_C", handwriting_style="ottoman_rika",
                line_texts=["مکتوب ثالث", "سطر آخر"], image_sha="d" * 64,
            ),
            _make_demo_page_doc(
                source_id="src_htr_unrev", document_id="doc_unrev", page_id="p_unrev", page_index=0,
                profile_id="ottoman_handwritten", writer_id="writer_D", handwriting_style="ottoman_rika",
                line_texts=["غير مراجع"], image_sha="e" * 64,
            ),
            _make_demo_page_doc(
                source_id="src_htr_rest", document_id="doc_rest", page_id="p_rest", page_index=0,
                profile_id="ottoman_handwritten", writer_id="writer_E", handwriting_style="ottoman_rika",
                line_texts=["مقيد"], image_sha="f" * 64,
            ),
            _make_demo_page_doc(
                source_id="src_quran_blk", document_id="doc_q", page_id="p_q", page_index=0,
                profile_id="quran_mushaf_future", writer_id=None, handwriting_style=None,
                line_texts=["آية"], image_sha="1" * 64,
            ),
        ]

        cfg = SplitConfig(profile_id="ottoman_handwritten", handwriting_style_filter="ottoman_rika", random_seed=42)
        m1 = build_leakage_safe_split_manifest(docs, registry, cfg, page_dhashes=dhashes)
        m2 = build_leakage_safe_split_manifest(docs, registry, cfg, page_dhashes=dhashes)
        assert m1["manifest_content_sha256"] == m2["manifest_content_sha256"]
        assert len(m1["near_duplicate_clusters"]) == 1

        all_used_sources = {
            entry["source_id"]
            for s in ("train", "val", "test")
            for entry in m1["splits"][s]
        }
        assert all_used_sources == {"src_htr_ok"}
        assert m1["summary"]["total_excluded_records"] == 3

        out_path = save_split_manifest(m1, tmp / "manifest.json")
        assert out_path.exists()

    print(
        "[PASS] Phase P04 dataset split self-test passed "
        "(deterministic manifest SHA-256, writer/doc/dHash clustering, 0 leakage, unapproved sources excluded)."
    )
    return 0


def main() -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="Build leakage-safe Phase P04 dataset split manifest.")
    parser.add_argument("--annotations-dir", type=Path, help="Directory containing *.annotations.json files.")
    parser.add_argument("--registry", type=Path, default=DEFAULT_SOURCE_REGISTRY_PATH, help="Source registry CSV path.")
    parser.add_argument("--profile", type=str, help="Target canonical profile_id (e.g. tr_latin_print).")
    parser.add_argument("--output", type=Path, help="Output split manifest JSON path (outside data/raw/).")
    parser.add_argument("--dataset-version", type=str, default="v0.1.0", help="Version tag for the manifest.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Target train ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Target validation ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Target test ratio.")
    parser.add_argument("--handwriting-style", type=str, default=None, help="Optional handwriting_style filter.")
    parser.add_argument(
        "--allow-unreviewed-annotations",
        action="store_true",
        help="Allow pending_review single-annotator lines for quick prototyping (rejected lines still excluded).",
    )
    parser.add_argument(
        "--require-second-review",
        action="store_true",
        help="Strictly require accepted/corrected second-reviewer status (default when flag omitted).",
    )
    parser.add_argument(
        "--allow-single-doc-page-split",
        action="store_true",
        help="Prototype override allowing page-level splitting instead of document/writer splitting.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in splitter self-test.")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.annotations_dir or not args.profile or not args.output:
        parser.error("--annotations-dir, --profile, and --output are required unless --self-test is passed.")

    ann_files = sorted(args.annotations_dir.rglob("*.annotations.json"))
    if not ann_files:
        raise FileNotFoundError(f"No '*.annotations.json' files found under '{args.annotations_dir}'.")

    page_docs = [load_page_annotations(path) for path in ann_files]
    registry = SourceRegistry.from_csv(args.registry)
    require_rev = False if (args.allow_unreviewed_annotations and not args.require_second_review) else True
    granularity = "page_prototype_only" if args.allow_single_doc_page_split else "document_or_writer"

    cfg = SplitConfig(
        profile_id=args.profile,
        dataset_version=args.dataset_version,
        handwriting_style_filter=args.handwriting_style,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
        split_granularity=granularity,
        require_second_review=require_rev,
    )
    manifest = build_leakage_safe_split_manifest(page_docs, registry, cfg)
    validate_dataset_split_manifest(manifest)
    out_path = save_split_manifest(manifest, args.output)
    print(f"Saved split manifest: {out_path}")
    print(f"Content SHA-256    : {manifest['manifest_content_sha256']}")
    print(f"Summary            : {manifest['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
