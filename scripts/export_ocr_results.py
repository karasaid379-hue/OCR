"""CLI for exporting MIRAS OCR documents to JSON, diplomatic/normalized TXT, CSV, JSONL, and HTML (P12)."""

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
    export_bundle_to_csv,
    export_bundle_to_html,
    export_bundle_to_json,
    export_bundle_to_jsonl,
    export_bundle_to_txt,
    load_bundle_from_json,
    load_csv_rows,
    load_jsonl_rows,
)
from src.search import (  # noqa: E402
    SearchIndexDB,
    build_bundle_from_page_recognition,
    load_bundles_from_json_path,
)

ALL_FORMATS: tuple[str, ...] = (
    "json",
    "txt_diplomatic",
    "txt_normalized",
    "csv",
    "jsonl",
    "html",
)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def export_bundle_all_formats(
    bundle,
    *,
    output_dir: Path,
    formats: tuple[str, ...],
    redact_non_public: bool,
) -> dict[str, Path]:
    """Export ``bundle`` to the requested formats inside ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = bundle.document.document_id
    written: dict[str, Path] = {}

    if "json" in formats:
        p = output_dir / f"{stem}.bundle.json"
        export_bundle_to_json(bundle, p, redact_non_public=redact_non_public)
        written["json"] = p
    if "txt_diplomatic" in formats:
        p = output_dir / f"{stem}.diplomatic.txt"
        export_bundle_to_txt(bundle, p, text_tier="diplomatic", redact_non_public=redact_non_public)
        written["txt_diplomatic"] = p
    if "txt_normalized" in formats:
        p = output_dir / f"{stem}.normalized.txt"
        export_bundle_to_txt(bundle, p, text_tier="normalized", redact_non_public=redact_non_public)
        written["txt_normalized"] = p
    if "csv" in formats:
        p = output_dir / f"{stem}.lines.csv"
        export_bundle_to_csv(bundle, p, redact_non_public=redact_non_public)
        written["csv"] = p
    if "jsonl" in formats:
        p = output_dir / f"{stem}.lines.jsonl"
        export_bundle_to_jsonl(bundle, p, redact_non_public=redact_non_public)
        written["jsonl"] = p
    if "html" in formats:
        p = output_dir / f"{stem}.reader.html"
        export_bundle_to_html(bundle, p, redact_non_public=redact_non_public)
        written["html"] = p
    return written


def run_self_test() -> int:
    """Verify round-trip JSON, diplomatic/normalized TXT, CSV, JSONL, and HTML exports."""
    source_reg = SourceRegistry.from_csv(DEFAULT_SOURCE_REGISTRY_PATH)
    prof_reg = ProfileRegistry.from_yaml_file()
    page = {
        "schema_version": "p06_page_recognition_v1",
        "source_path": None,
        "source_sha256": None,
        "document_id": "doc_ar_export_test",
        "page_id": "doc_ar_export_test_p01",
        "page_index": 0,
        "profile_id": "ar_historical_print",
        "model_version": "crnn_base_v1.0.0",
        "charset_version": "ar_historical_print_v1",
        "preprocessing_recipe": "no_preprocessing",
        "layout_config_name": "arabic_ottoman_rtl_conservative",
        "line_count": 2,
        "warnings": [],
        "lines": [
            {
                "line_id": "line_0001",
                "bbox": [80, 40, 560, 96],
                "reading_order": 0,
                "stream": "primary",
                "region_class": "text_block",
                "text_raw": "ڢَصْلٌ فِي الْعِلْمِ",
                "confidence": 0.90,
            },
            {
                "line_id": "line_0002",
                "bbox": [12, 120, 75, 220],
                "reading_order": 1,
                "stream": "marginalia",
                "region_class": "marginalia",
                "text_raw": "حاشية: ٮاب",
                "confidence": 0.78,
            },
        ],
    }

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "exports"
        bundle = build_bundle_from_page_recognition(
            page,
            source_id="src_synth_ar_hist_demo_001",
            source_registry=source_reg,
            profile_registry=prof_reg,
        )
        written = export_bundle_all_formats(
            bundle, output_dir=out_dir, formats=ALL_FORMATS, redact_non_public=True
        )
        loaded_bundle = load_bundle_from_json(written["json"])
        assert loaded_bundle.pages[0].lines[0].text_raw == "ڢَصْلٌ فِي الْعِلْمِ"
        assert "[STREAM: primary]" in written["txt_diplomatic"].read_text(encoding="utf-8")
        assert "[STREAM: marginalia]" in written["txt_diplomatic"].read_text(encoding="utf-8")
        assert len(load_csv_rows(written["csv"])) == 2
        assert len(load_jsonl_rows(written["jsonl"])) == 2
        html_txt = written["html"].read_text(encoding="utf-8")
        assert 'dir="rtl"' in html_txt and "ڢَصْلٌ فِي الْعِلْمِ" in html_txt

    print("[PASS] Phase P12 export_ocr_results.py self-test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Export MIRAS OCR documents to JSON, TXT, CSV, JSONL, and standalone HTML."
    )
    parser.add_argument("--db", type=Path, default=None, help="Path to SQLite index DB (use with --document-id).")
    parser.add_argument("--document-id", type=str, default=None, help="Document ID inside --db to export.")
    parser.add_argument("--input", type=Path, default=None, help="Direct P04/P06/P12 JSON input file to export.")
    parser.add_argument("--source-id", type=str, default=None, help="Source ID when exporting p06 JSON directly.")
    parser.add_argument("--source-registry", type=Path, default=DEFAULT_SOURCE_REGISTRY_PATH)
    parser.add_argument("--allow-local-inspection", action="store_true")
    parser.add_argument("--output-dir", type=Path, help="Directory to write exported artifacts.")
    parser.add_argument(
        "--formats",
        type=str,
        default="all",
        help="Comma-separated formats from json,txt_diplomatic,txt_normalized,csv,jsonl,html or 'all'.",
    )
    parser.add_argument(
        "--include-non-public-local",
        action="store_true",
        help="Disable privacy redaction for local-only inspection.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test and exit.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.output_dir is None:
        parser.error("--output-dir is required unless --self-test is passed.")
    if args.db is None and args.input is None:
        parser.error("Provide either --db + --document-id OR --input.")

    if args.formats.strip().lower() == "all":
        formats = ALL_FORMATS
    else:
        formats = tuple(f.strip() for f in args.formats.split(",") if f.strip())
        unknown = [f for f in formats if f not in ALL_FORMATS]
        if unknown:
            parser.error(f"Unknown format(s): {unknown}. Valid: {list(ALL_FORMATS)}.")

    redact = not args.include_non_public_local
    bundles = []
    if args.db is not None:
        if not args.document_id:
            parser.error("--document-id is required when --db is provided.")
        with SearchIndexDB(args.db) as db:
            bundles.append(db.export_document_bundle(args.document_id, redact_non_public=redact))
    else:
        assert args.input is not None
        source_reg = SourceRegistry.from_csv(args.source_registry)
        prof_reg = ProfileRegistry.from_yaml_file()
        bundles.extend(
            load_bundles_from_json_path(
                args.input,
                source_id=args.source_id,
                source_registry=source_reg,
                profile_registry=prof_reg,
                local_inspection_mode=args.allow_local_inspection,
            )
        )

    for bundle in bundles:
        written = export_bundle_all_formats(
            bundle,
            output_dir=args.output_dir,
            formats=formats,
            redact_non_public=redact,
        )
        print(f"Exported {bundle.document.document_id} ({bundle.document.profile_id}):")
        for fmt, path in written.items():
            print(f"  [{fmt}] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
