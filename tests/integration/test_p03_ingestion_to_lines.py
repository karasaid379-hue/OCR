"""End-to-end integration tests: P01 ingestion -> P02 preprocessing -> P03 layout & line export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from src.image_processing import PipelineConfig, PreprocessingPipeline
from src.ingestion import IngestionConfig, load_document, load_page
from src.ingestion.validators import compute_file_sha256
from src.layout_analysis import (
    LayoutConfig,
    LayoutPipeline,
    ReadingDirection,
    build_synthetic_layout_suite,
    export_layout_result,
    validate_line_crops_manifest,
    validate_page_layout_record,
)


def test_png_ingestion_preprocessing_layout_and_export_immutability(tmp_path: Path) -> None:
    fixtures = {f.name: f for f in build_synthetic_layout_suite(seed=42)}
    rtl_fix = fixtures["rtl_arabic_diacritics_and_specks"]

    src_png = tmp_path / "raw_scan_rtl.png"
    Image.fromarray(rtl_fix.page_image.data, mode="L").save(src_png, format="PNG")
    sha_before = compute_file_sha256(src_png)

    # P01 ingestion
    ingested = load_page(src_png, page_index=0, config=IngestionConfig())

    # P02 conservative preprocessing (no deskew needed, preserve original for P03)
    pp_cfg = PipelineConfig.from_json_file(Path("configs/preprocessing/grayscale_only.json"))
    pp_res = PreprocessingPipeline(pp_cfg).run(ingested)

    # P03 RTL layout segmentation + export
    layout_cfg = LayoutConfig.from_json_file(Path("configs/layout/arabic_ottoman_rtl_conservative.json"))
    layout_res = LayoutPipeline(layout_cfg).run(
        pp_res.output_image,
        document_id="doc_rtl_001",
        original_page_override=ingested,
    )
    bundle = export_layout_result(
        layout_res,
        tmp_path / "derived_out",
        source_path=src_png,
    )

    assert len(layout_res.lines) == 5
    assert layout_res.reading_direction == ReadingDirection.RTL
    assert len(bundle.line_crop_paths) == 5
    for crop_path in bundle.line_crop_paths:
        assert crop_path.exists()
        with Image.open(crop_path) as im:
            assert im.width > 0 and im.height > 0

    layout_json = json.loads(bundle.layout_json_path.read_text(encoding="utf-8"))
    manifest_json = json.loads(bundle.lines_manifest_path.read_text(encoding="utf-8"))
    validate_page_layout_record(layout_json)
    validate_line_crops_manifest(manifest_json)

    # Source scan file remains bit-for-bit untouched
    assert compute_file_sha256(src_png) == sha_before


def test_multipage_pdf_p01_to_p03_pipeline(tmp_path: Path) -> None:
    fixtures = {f.name: f for f in build_synthetic_layout_suite(seed=42)}
    ltr_fix = fixtures["ltr_single_column_paragraphs"]
    rtl_fix = fixtures["rtl_two_column_header"]

    p0_img = tmp_path / "_p0.png"
    p1_img = tmp_path / "_p1.png"
    Image.fromarray(ltr_fix.page_image.data, mode="L").save(p0_img, format="PNG")
    Image.fromarray(rtl_fix.page_image.data, mode="L").save(p1_img, format="PNG")

    pdf_path = tmp_path / "mixed_book.pdf"
    doc = pymupdf.open()
    for img_p in (p0_img, p1_img):
        with Image.open(img_p) as im:
            page = doc.new_page(width=im.width, height=im.height)
            page.insert_image(page.rect, filename=str(img_p))
    doc.save(pdf_path)
    doc.close()
    pdf_sha_before = compute_file_sha256(pdf_path)

    ing_doc = load_document(pdf_path, config=IngestionConfig(pdf_dpi=144))
    assert len(ing_doc.pages) == 2

    ltr_cfg = LayoutConfig.from_json_file(Path("configs/layout/tr_latin_ltr_default.json"))
    rtl_cfg = LayoutConfig.from_json_file(Path("configs/layout/arabic_ottoman_rtl_conservative.json"))

    res_p0 = LayoutPipeline(ltr_cfg).run(ing_doc.pages[0], document_id="pdf_book")
    res_p1 = LayoutPipeline(rtl_cfg).run(ing_doc.pages[1], document_id="pdf_book")

    assert res_p0.page_index == 0 and len(res_p0.lines) >= 6
    assert res_p1.page_index == 1 and len(res_p1.lines) >= 11

    out_dir = tmp_path / "pdf_derived"
    b0 = export_layout_result(res_p0, out_dir, source_path=pdf_path)
    b1 = export_layout_result(res_p1, out_dir, source_path=pdf_path)

    assert b0.layout_json_path != b1.layout_json_path
    assert np.array_equal(res_p0.original_image.data, ing_doc.pages[0].image)
    assert np.array_equal(res_p1.original_image.data, ing_doc.pages[1].image)
    assert compute_file_sha256(pdf_path) == pdf_sha_before
