"""CLI for indexing MIRAS OCR/HTR outputs into a deterministic local SQLite FTS5 index (Phase P12)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.profiles import ProfileRegistry  # noqa: E402
from src.datasets.source_registry import DEFAULT_SOURCE_REGISTRY_PATH, SourceRegistry  # noqa: E402
from src.search import (  # noqa: E402
    SearchGovernanceError,
    SearchIndexDB,
    build_bundle_from_page_recognition,
    load_bundles_from_json_path,
    make_line_uid,
)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def run_self_test() -> int:
    """Verify multi-profile indexing, governance refusal, line correction, and index summary."""
    source_reg = SourceRegistry.from_csv(DEFAULT_SOURCE_REGISTRY_PATH)
    prof_reg = ProfileRegistry.from_yaml_file()

    tr_page = {
        "schema_version": "p06_page_recognition_v1",
        "source_path": None,
        "source_sha256": None,
        "document_id": "doc_tr_cli_01",
        "page_id": "doc_tr_cli_01_p01",
        "page_index": 0,
        "profile_id": "tr_latin_print",
        "model_version": "crnn_base_v1.0.0",
        "charset_version": "tr_latin_v1",
        "preprocessing_recipe": "no_preprocessing",
        "layout_config_name": "tr_latin_ltr_default",
        "line_count": 1,
        "warnings": [],
        "lines": [
            {
                "document_id": "doc_tr_cli_01",
                "page_id": "doc_tr_cli_01_p01",
                "line_id": "line_0001",
                "profile_id": "tr_latin_print",
                "bbox": [40, 50, 420, 95],
                "reading_order": 0,
                "text_raw": "İlim ve Işık",
                "text_normalized": "İlim ve Işık",
                "text_search": "ilim ve ışık",
                "confidence": 0.91,
                "model_version": "crnn_base_v1.0.0",
                "charset_version": "tr_latin_v1",
                "normalization_profile": "tr_latin_norm_v1",
                "preprocessing_recipe": "no_preprocessing",
                "review_status": "unreviewed",
            }
        ],
    }
    ota_page = {
        "schema_version": "p06_page_recognition_v1",
        "source_path": None,
        "source_sha256": None,
        "document_id": "doc_ota_cli_01",
        "page_id": "doc_ota_cli_01_p01",
        "page_index": 0,
        "profile_id": "ottoman_print",
        "model_version": "crnn_base_v1.0.0",
        "charset_version": "ottoman_arabic_print_v1.1.0",
        "preprocessing_recipe": "no_preprocessing",
        "layout_config_name": "arabic_ottoman_rtl_conservative",
        "line_count": 1,
        "warnings": [],
        "lines": [
            {
                "document_id": "doc_ota_cli_01",
                "page_id": "doc_ota_cli_01_p01",
                "line_id": "line_0001",
                "profile_id": "ottoman_print",
                "bbox": [100, 60, 520, 115],
                "reading_order": 0,
                "text_raw": "مکتبِ سلطانی و دهڭز",
                "text_normalized": "مکتبِ سلطانی و دهڭز",
                "text_search": "مکتب سلطانی و دهڭز",
                "confidence": 0.89,
                "model_version": "crnn_base_v1.0.0",
                "charset_version": "ottoman_arabic_print_v1.1.0",
                "normalization_profile": "ottoman_norm_v1",
                "preprocessing_recipe": "no_preprocessing",
                "review_status": "unreviewed",
            }
        ],
    }

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "p12_index.sqlite"
        with SearchIndexDB(db_path) as db:
            b_tr = build_bundle_from_page_recognition(
                tr_page,
                source_id="src_synth_tr_demo_001",
                source_registry=source_reg,
                profile_registry=prof_reg,
            )
            b_ota = build_bundle_from_page_recognition(
                ota_page,
                source_id="src_synth_ota_print_demo_001",
                source_registry=source_reg,
                profile_registry=prof_reg,
            )
            db.index_document_bundle(b_tr, source_registry=source_reg, profile_registry=prof_reg)
            db.index_document_bundle(b_ota, source_registry=source_reg, profile_registry=prof_reg)

            # Verify restricted source is refused in default mode.
            blocked = False
            try:
                build_bundle_from_page_recognition(
                    ota_page,
                    source_id="src_private_manuscript_example_001",
                    source_registry=source_reg,
                    profile_registry=prof_reg,
                    local_inspection_mode=False,
                )
            except SearchGovernanceError:
                blocked = True
            assert blocked, "Restricted source must be refused without local_inspection_mode=True."

            l_uid = make_line_uid("doc_tr_cli_01", "doc_tr_cli_01_p01", "line_0001")
            corr = db.update_line_transcription(
                l_uid, "İlim ve Işık.", actor_id="reviewer_self_test", note="Added period."
            )
            assert corr["initial_ocr_text_raw"] == "İlim ve Işık"
            assert corr["new_text_raw"] == "İlim ve Işık."
            summary = db.get_summary()
            assert summary["document_count"] == 2
            assert summary["line_count"] == 2
            assert summary["correction_revision_count"] == 1

    print("[PASS] Phase P12 index_ocr_outputs.py self-test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Index MIRAS OCR/HTR JSON outputs into a local SQLite FTS5 search database."
    )
    parser.add_argument("--db", type=Path, help="Path to local SQLite search index file.")
    parser.add_argument("--input", type=Path, action="append", default=[], help="Input P04/P06/P12 JSON path (repeatable).")
    parser.add_argument("--source-id", type=str, default=None, help="Source ID for p06_page_recognition_v1 or line JSON inputs.")
    parser.add_argument("--layout-json", type=Path, default=None, help="Optional P03 layout JSON to merge stream/region_class/polygon.")
    parser.add_argument(
        "--source-registry",
        type=Path,
        default=DEFAULT_SOURCE_REGISTRY_PATH,
        help="Path to source registry CSV.",
    )
    parser.add_argument(
        "--allow-local-inspection",
        action="store_true",
        help="Allow indexing review_required/restricted sources strictly for local inspection.",
    )
    parser.add_argument("--update-line-uid", type=str, default=None, help="Line UID to correct without overwriting initial_ocr_text_raw.")
    parser.add_argument("--new-text-raw", type=str, default=None, help="Replacement diplomatic text_raw for --update-line-uid.")
    parser.add_argument("--review-status", type=str, default="corrected", help="Review status for line correction.")
    parser.add_argument("--actor-id", type=str, default="cli_reviewer", help="Reviewer/actor ID for correction audit trail.")
    parser.add_argument("--note", type=str, default="", help="Optional note for correction audit trail.")
    parser.add_argument("--delete-document-id", type=str, default=None, help="Delete an indexed document without touching source scans.")
    parser.add_argument("--summary-json", action="store_true", help="Print JSON summary of the index.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test and exit.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.db is None:
        parser.error("--db is required unless --self-test is passed.")

    source_reg = SourceRegistry.from_csv(args.source_registry)
    prof_reg = ProfileRegistry.from_yaml_file()

    with SearchIndexDB(args.db) as db:
        for idx, in_path in enumerate(args.input):
            bundles = load_bundles_from_json_path(
                in_path,
                source_id=args.source_id,
                source_registry=source_reg,
                profile_registry=prof_reg,
                layout_path=args.layout_json if idx == 0 else None,
                local_inspection_mode=args.allow_local_inspection,
            )
            for bundle in bundles:
                res = db.index_document_bundle(
                    bundle,
                    source_registry=source_reg,
                    profile_registry=prof_reg,
                    local_inspection_mode=args.allow_local_inspection,
                )
                print(
                    f"Indexed {res['document_id']} ({res['profile_id']}): "
                    f"{res['pages_indexed']} page(s), {res['lines_indexed']} line(s)."
                )
                for w in res["warnings"]:
                    print(f"  [WARN] {w}")

        if args.update_line_uid is not None:
            if args.new_text_raw is None:
                parser.error("--new-text-raw is required when --update-line-uid is provided.")
            upd = db.update_line_transcription(
                args.update_line_uid,
                args.new_text_raw,
                review_status=args.review_status,
                actor_id=args.actor_id,
                note=args.note,
                profile_registry=prof_reg,
            )
            print(f"Updated line {upd['line_uid']} (initial_ocr preserved={upd['initial_ocr_text_raw']!r}).")

        if args.delete_document_id is not None:
            removed = db.delete_document(args.delete_document_id)
            print(f"Delete document {args.delete_document_id!r}: removed={removed}.")

        if args.summary_json or (not args.input and args.update_line_uid is None and args.delete_document_id is None):
            print(json.dumps(db.get_summary(), indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
