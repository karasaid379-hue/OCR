"""CLI debug overlay, line-crop export, synthetic benchmark, and self-test tool for Phase P03."""

from __future__ import annotations

import argparse
import getpass
import json
from pathlib import Path
import platform
import re
import sys
import tempfile
from typing import Any

import pymupdf
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.image_processing import PipelineConfig, PreprocessingPipeline  # noqa: E402
from src.ingestion import IngestionConfig, load_page  # noqa: E402
from src.ingestion.validators import compute_file_sha256  # noqa: E402
from src.layout_analysis import (  # noqa: E402
    LayoutConfig,
    LayoutPipeline,
    ReadingDirection,
    build_synthetic_layout_suite,
    evaluate_line_segmentation,
    export_layout_result,
    validate_line_crops_manifest,
    validate_page_layout_record,
)


def sanitize_text(value: str) -> str:
    """Scrub home directory paths, OS username, and hostname from CLI output."""
    sanitized = value
    home_path = str(Path.home())
    home_variants = {
        home_path,
        home_path.replace("\\", "/"),
        home_path.replace("/", "\\"),
    }
    for variant in sorted((v for v in home_variants if v), key=len, reverse=True):
        sanitized = re.sub(re.escape(variant), "<USER_HOME>", sanitized, flags=re.IGNORECASE)

    try:
        username = getpass.getuser()
    except Exception:
        username = ""
    if username:
        sanitized = re.sub(re.escape(username), "<REDACTED_USER>", sanitized, flags=re.IGNORECASE)

    hostname = platform.node()
    if hostname:
        sanitized = re.sub(re.escape(hostname), "<REDACTED_HOST>", sanitized, flags=re.IGNORECASE)

    return sanitized


def run_synthetic_suite(output_dir: Path) -> dict[str, Any]:
    """Run all 7 synthetic fixtures, export overlays & line crops, and record evaluation metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fixtures = build_synthetic_layout_suite(seed=42)
    reports: list[dict[str, Any]] = []

    for fixture in fixtures:
        cfg = LayoutConfig(
            config_name=f"synthetic_{fixture.reading_direction.value}",
            reading_direction=fixture.reading_direction,
        )
        result = LayoutPipeline(cfg).run(
            fixture.page_image,
            document_id="synthetic_suite",
            page_id=fixture.name,
            page_index=0,
        )
        export_layout_result(
            result,
            output_dir / fixture.name,
            output_stem=fixture.name,
            save_diagnostic_panel=True,
            overwrite=True,
        )
        report = evaluate_line_segmentation(result, fixture)
        reports.append(report.to_dict())

    summary = {
        "schema_version": "p03_synthetic_benchmark_v1",
        "note": "Controlled synthetic layout metrics only; no OCR/HTR character recognition performed.",
        "fixture_count": len(reports),
        "reports": reports,
    }
    summary_path = output_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_self_test() -> None:
    """Verify P01->P03 PNG & PDF layout segmentation, schema validation, and source SHA-256 immutability."""
    fixtures = build_synthetic_layout_suite(seed=42)
    ltr_fix = fixtures[2]  # ltr_two_column_header_footnote
    rtl_fix = fixtures[3]  # rtl_two_column_header

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        src_dir = tmp / "sources"
        out_dir = tmp / "derived"
        src_dir.mkdir(parents=True, exist_ok=True)

        png_path = src_dir / "sample_rtl.png"
        Image.fromarray(rtl_fix.page_image.data, mode="L").save(png_path, format="PNG")
        png_sha_before = compute_file_sha256(png_path)

        pdf_path = src_dir / "sample_multipage.pdf"
        ltr_png = tmp / "_tmp_ltr.png"
        rtl_png = tmp / "_tmp_rtl.png"
        Image.fromarray(ltr_fix.page_image.data, mode="L").save(ltr_png, format="PNG")
        Image.fromarray(rtl_fix.page_image.data, mode="L").save(rtl_png, format="PNG")
        doc = pymupdf.open()
        for im_p in (ltr_png, rtl_png):
            with Image.open(im_p) as im:
                page = doc.new_page(width=im.width, height=im.height)
                page.insert_image(page.rect, filename=str(im_p))
        doc.save(pdf_path)
        doc.close()
        pdf_sha_before = compute_file_sha256(pdf_path)

        # Test PNG -> P01 -> P03 RTL
        ing_png = load_page(png_path, page_index=0, config=IngestionConfig())
        rtl_cfg = LayoutConfig(config_name="self_test_rtl", reading_direction=ReadingDirection.RTL)
        res_png = LayoutPipeline(rtl_cfg).run(ing_png, document_id="selftest_png")
        bundle_png = export_layout_result(res_png, out_dir / "png_out", source_path=png_path)

        # Test PDF page 0 -> P01 -> P03 LTR
        ing_pdf = load_page(pdf_path, page_index=0, config=IngestionConfig(pdf_dpi=150))
        ltr_cfg = LayoutConfig(config_name="self_test_ltr", reading_direction=ReadingDirection.LTR)
        res_pdf = LayoutPipeline(ltr_cfg).run(ing_pdf, document_id="selftest_pdf")
        bundle_pdf = export_layout_result(res_pdf, out_dir / "pdf_out", source_path=pdf_path)

        for bundle in (bundle_png, bundle_pdf):
            layout_data = json.loads(bundle.layout_json_path.read_text(encoding="utf-8"))
            manifest_data = json.loads(bundle.lines_manifest_path.read_text(encoding="utf-8"))
            validate_page_layout_record(layout_data)
            validate_line_crops_manifest(manifest_data)
            assert bundle.overlay_png_path.exists()
            assert len(bundle.line_crop_paths) >= 5

        assert compute_file_sha256(png_path) == png_sha_before
        assert compute_file_sha256(pdf_path) == pdf_sha_before

    print("SELF-TEST PASSED")


def run_input_file(args: argparse.Namespace) -> None:
    """Load an image or PDF page, optionally preprocess, segment layout, and export artifacts."""
    input_path = Path(args.input)
    out_dir = Path(args.output_dir)

    page = load_page(input_path, page_index=args.page_index, config=IngestionConfig(pdf_dpi=args.dpi))
    pipeline_input: Any = page
    if args.preprocess_config:
        pp_cfg = PipelineConfig.from_json_file(args.preprocess_config)
        pp_res = PreprocessingPipeline(pp_cfg).run(page)
        pipeline_input = pp_res.output_image

    if args.config:
        cfg = LayoutConfig.from_json_file(args.config)
    else:
        direction = ReadingDirection(args.direction)
        cfg = LayoutConfig(config_name=f"cli_{direction.value}", reading_direction=direction)

    result = LayoutPipeline(cfg).run(
        pipeline_input,
        document_id=input_path.stem,
        page_index=args.page_index,
        original_page_override=page if args.preprocess_config else None,
    )
    bundle = export_layout_result(
        result,
        out_dir,
        source_path=input_path,
        overwrite=args.overwrite,
    )
    print(
        sanitize_text(
            f"Exported {len(bundle.line_crop_paths)} line crop(s), overlay={bundle.overlay_png_path.name}, "
            f"layout={bundle.layout_json_path.name}, manual_review={result.requires_manual_review}"
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MIRAS OCR Phase P03 layout and line segmentation CLI.")
    parser.add_argument("--self-test", action="store_true", help="Run P01->P03 smoke and immutability self-test.")
    parser.add_argument("--synthetic-suite", action="store_true", help="Run all 7 synthetic layout fixtures.")
    parser.add_argument("--input", type=str, default=None, help="Path to an image or PDF file.")
    parser.add_argument("--page-index", type=int, default=0, help="0-based page index for PDF/multi-page TIFF.")
    parser.add_argument("--dpi", type=int, default=300, help="PDF rasterization DPI (default: 300).")
    parser.add_argument("--direction", choices=["ltr", "rtl"], default="ltr", help="Reading direction when no config JSON is given.")
    parser.add_argument("--config", type=str, default=None, help="Path to LayoutConfig JSON preset.")
    parser.add_argument("--preprocess-config", type=str, default=None, help="Optional Phase P02 PipelineConfig JSON.")
    parser.add_argument("--output-dir", type=str, default="outputs/p03_layout", help="Derived output directory.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing derived artifacts.")
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if args.synthetic_suite:
        summary = run_synthetic_suite(Path(args.output_dir))
        print(sanitize_text(json.dumps(summary, indent=2)))
        return 0

    if args.input:
        run_input_file(args)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
