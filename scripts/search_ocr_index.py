"""CLI for querying the MIRAS OCR local SQLite FTS5 multi-script search index (Phase P12)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.profiles import ProfileRegistry  # noqa: E402
from src.datasets.source_registry import DEFAULT_SOURCE_REGISTRY_PATH, SourceRegistry  # noqa: E402
from src.export import (  # noqa: E402
    export_search_results_to_csv,
    export_search_results_to_html,
    export_search_results_to_json,
    export_search_results_to_jsonl,
)
from src.search import (  # noqa: E402
    SearchFilters,
    SearchIndexDB,
    build_bundle_from_page_recognition,
    search_index,
)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def run_self_test() -> int:
    """Index Turkish, Arabic, and Ottoman lines and verify strict/broad queries & exports."""
    source_reg = SourceRegistry.from_csv(DEFAULT_SOURCE_REGISTRY_PATH)
    prof_reg = ProfileRegistry.from_yaml_file()

    pages = [
        (
            "src_synth_tr_demo_001",
            {
                "schema_version": "p06_page_recognition_v1",
                "source_path": None,
                "source_sha256": None,
                "document_id": "doc_tr_search_test",
                "page_id": "page_tr_01",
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
                        "line_id": "line_0001",
                        "bbox": [10, 20, 300, 60],
                        "reading_order": 0,
                        "text_raw": "İlim ve Işık",
                        "confidence": 0.95,
                    }
                ],
            },
        ),
        (
            "src_synth_ar_modern_demo_001",
            {
                "schema_version": "p06_page_recognition_v1",
                "source_path": None,
                "source_sha256": None,
                "document_id": "doc_ar_search_test",
                "page_id": "page_ar_01",
                "page_index": 0,
                "profile_id": "ar_modern_print",
                "model_version": "crnn_base_v1.0.0",
                "charset_version": "ar_modern_print_v1",
                "preprocessing_recipe": "no_preprocessing",
                "layout_config_name": "arabic_ottoman_rtl_conservative",
                "line_count": 1,
                "warnings": [],
                "lines": [
                    {
                        "line_id": "line_0001",
                        "bbox": [40, 30, 500, 80],
                        "reading_order": 0,
                        "text_raw": "مَدْرَسَةُ الْإِسْلَامِ",
                        "confidence": 0.92,
                    }
                ],
            },
        ),
        (
            "src_synth_ota_print_demo_001",
            {
                "schema_version": "p06_page_recognition_v1",
                "source_path": None,
                "source_sha256": None,
                "document_id": "doc_ota_search_test",
                "page_id": "page_ota_01",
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
                        "line_id": "line_0001",
                        "bbox": [50, 40, 550, 95],
                        "reading_order": 0,
                        "text_raw": "مکتبِ سلطانی",
                        "confidence": 0.88,
                    }
                ],
            },
        ),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with SearchIndexDB(tmp_dir / "search_test.sqlite") as db:
            for src_id, pg in pages:
                bundle = build_bundle_from_page_recognition(
                    pg, source_id=src_id, source_registry=source_reg, profile_registry=prof_reg
                )
                db.index_document_bundle(bundle, source_registry=source_reg, profile_registry=prof_reg)

            r_tr = search_index(db, "ilim", tier="strict")
            assert r_tr.total_hits == 1 and r_tr.hits[0].text_raw == "İlim ve Işık"

            r_ar_strict = search_index(db, "مدرسة", tier="strict")
            assert r_ar_strict.total_hits == 1
            assert search_index(db, "مدرسه", tier="broad").total_hits == 0

            r_ar_broad = search_index(db, "الاسلام", tier="broad")
            assert r_ar_broad.total_hits == 1

            r_ota_broad = search_index(db, "مكتب", tier="broad")
            assert r_ota_broad.total_hits == 1
            assert r_ota_broad.hits[0].text_raw == "مکتبِ سلطانی"

            export_search_results_to_json(r_ota_broad, tmp_dir / "hits.json")
            export_search_results_to_html(r_ota_broad, tmp_dir / "hits.html")

    print("[PASS] Phase P12 search_ocr_index.py self-test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Search the MIRAS OCR local SQLite FTS5 index across Turkish, Arabic, and Ottoman profiles."
    )
    parser.add_argument("--db", type=Path, help="Path to local SQLite search index file.")
    parser.add_argument("--query", type=str, help="Query string in native script.")
    parser.add_argument(
        "--tier",
        choices=("raw", "normalized", "strict", "broad"),
        default="strict",
        help="Search normalization tier (default: strict).",
    )
    parser.add_argument(
        "--match-mode",
        choices=("substring", "token", "phrase"),
        default="substring",
        help="Match semantics (default: substring).",
    )
    parser.add_argument("--profile", action="append", default=[], help="Filter by profile_id (repeatable).")
    parser.add_argument("--language", action="append", default=[], help="Filter by language_code (repeatable).")
    parser.add_argument("--script", action="append", default=[], help="Filter by script_code (repeatable).")
    parser.add_argument("--modality", action="append", default=[], help="Filter by text_modality (repeatable).")
    parser.add_argument("--source-id", action="append", default=[], help="Filter by source_id (repeatable).")
    parser.add_argument("--document-id", action="append", default=[], help="Filter by document_id (repeatable).")
    parser.add_argument("--page-id", action="append", default=[], help="Filter by page_id (repeatable).")
    parser.add_argument("--include-stream", action="append", default=[], help="Include only specified stream(s).")
    parser.add_argument("--exclude-stream", action="append", default=[], help="Exclude specified stream(s).")
    parser.add_argument("--min-confidence", type=float, default=None, help="Minimum line confidence threshold.")
    parser.add_argument("--limit", type=int, default=100, help="Maximum hits to return.")
    parser.add_argument(
        "--include-non-public-local",
        action="store_true",
        help="Disable privacy redaction for local-only inspection (do NOT share unredacted output).",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional CSV output path.")
    parser.add_argument("--output-jsonl", type=Path, default=None, help="Optional JSONL output path.")
    parser.add_argument("--output-html", type=Path, default=None, help="Optional HTML output path.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test and exit.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.db is None or not args.query:
        parser.error("--db and --query are required unless --self-test is passed.")

    filters = SearchFilters(
        profile_ids=tuple(args.profile),
        language_codes=tuple(args.language),
        script_codes=tuple(args.script),
        text_modalities=tuple(args.modality),
        source_ids=tuple(args.source_id),
        document_ids=tuple(args.document_id),
        page_ids=tuple(args.page_id),
        include_streams=tuple(args.include_stream),
        exclude_streams=tuple(args.exclude_stream),
        min_confidence=args.min_confidence,
    )
    redact = not args.include_non_public_local

    with SearchIndexDB(args.db) as db:
        resp = search_index(
            db,
            args.query,
            tier=args.tier,
            match_mode=args.match_mode,
            filters=filters,
            limit=args.limit,
            redact_non_public=redact,
        )

    print(
        f"Query: {resp.query!r} | tier={resp.search_tier} | mode={resp.match_mode} | "
        f"hits={resp.total_hits} | redacted={resp.redacted_hit_count}"
    )
    for b in resp.banners:
        print(f"[BANNER] {b}")
    for hit in resp.hits:
        print(
            f"  [{hit.profile_id} | {hit.stream}] {hit.document_id}/{hit.page_id}/{hit.line_id} "
            f"bbox={hit.bbox} -> {hit.highlighted_text_raw}"
        )

    if args.output_json is not None:
        export_search_results_to_json(resp, args.output_json, redact_non_public=redact)
        print(f"Saved JSON: {args.output_json}")
    if args.output_csv is not None:
        export_search_results_to_csv(resp, args.output_csv, redact_non_public=redact)
        print(f"Saved CSV: {args.output_csv}")
    if args.output_jsonl is not None:
        export_search_results_to_jsonl(resp, args.output_jsonl, redact_non_public=redact)
        print(f"Saved JSONL: {args.output_jsonl}")
    if args.output_html is not None:
        export_search_results_to_html(resp, args.output_html, redact_non_public=redact)
        print(f"Saved HTML: {args.output_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
