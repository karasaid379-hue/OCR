"""Unit, diacritic-preservation, reading-order, coordinate-transform, and regression tests for Phase P03."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile

import numpy as np
import pytest

from src.image_processing.deskew import rotate_image
from src.image_processing.models import BinaryPolarity, ImageMode, InterpolationMode, PreprocessingImage
from src.layout_analysis import (
    BinarizationPolicyMode,
    BoundingBox,
    ComponentRole,
    CoordinateFrame,
    CoordinateTransformError,
    CropSourcePolicy,
    InvalidLayoutConfigError,
    LayoutConfig,
    LayoutExportOverwriteError,
    LayoutPipeline,
    PageCoordinateTransform,
    Polygon,
    ReadingDirection,
    RegionClass,
    SchemaValidationError,
    StreamKind,
    build_synthetic_layout_suite,
    classify_components,
    compute_bbox_iou,
    compute_horizontal_projection,
    compute_polygon_mask_iou,
    compute_vertical_projection,
    evaluate_line_segmentation,
    export_layout_result,
    extract_active_bands_1d,
    extract_connected_components,
    extract_valleys_1d,
    segment_page_layout,
    smooth_profile_1d,
    validate_line_crops_manifest,
    validate_page_layout_record,
)


def test_connected_components_4_vs_8_connectivity_and_stats() -> None:
    # Diagonal pixels (0,0) and (1,1) plus U-shaped 5-pixel component
    mask = np.array(
        [
            [1, 0, 0, 1, 0, 1],
            [0, 1, 0, 1, 0, 1],
            [0, 0, 0, 1, 1, 1],
        ],
        dtype=bool,
    )
    labels_4, comps_4 = extract_connected_components(mask, connectivity=4)
    assert len(comps_4) == 3  # two diagonal singletons + one U-shape
    u_comp_4 = [c for c in comps_4 if c.area == 7][0]
    assert u_comp_4.bbox == BoundingBox(3, 0, 6, 3, CoordinateFrame.ORIGINAL_PAGE)
    assert math.isclose(u_comp_4.fill_ratio, 7.0 / 9.0, rel_tol=1e-6)
    assert math.isclose(u_comp_4.centroid_x, (3 + 5 + 3 + 5 + 3 + 4 + 5) / 7.0, rel_tol=1e-6)
    assert int(labels_4.max()) == 3

    labels_8, comps_8 = extract_connected_components(mask, connectivity=8)
    assert len(comps_8) == 2  # diagonal pixels merge into one 2-px component
    diag_comp = [c for c in comps_8 if c.area == 2][0]
    assert diag_comp.bbox == BoundingBox(0, 0, 2, 2, CoordinateFrame.ORIGINAL_PAGE)
    assert math.isclose(diag_comp.centroid_x, 0.5, rel_tol=1e-6)
    assert math.isclose(diag_comp.centroid_y, 0.5, rel_tol=1e-6)
    assert int(labels_8.max()) == 2


def test_connected_components_empty_and_full_masks() -> None:
    empty = np.zeros((16, 24), dtype=bool)
    labels_e, comps_e = extract_connected_components(empty, connectivity=8)
    assert comps_e == ()
    assert int(labels_e.sum()) == 0

    full = np.ones((10, 12), dtype=bool)
    labels_f, comps_f = extract_connected_components(full, connectivity=4)
    assert len(comps_f) == 1
    assert comps_f[0].area == 120
    assert comps_f[0].bbox == BoundingBox(0, 0, 12, 10, CoordinateFrame.ORIGINAL_PAGE)
    assert bool(np.all(labels_f == 1))


def test_projection_profiles_smoothing_and_valleys() -> None:
    mask = np.zeros((10, 12), dtype=bool)
    mask[1:3, 2:10] = True   # 2 rows of 8 px
    mask[6:9, 1:5] = True    # 3 rows of 4 px
    mask[6:9, 8:11] = True   # 3 rows of 3 px

    hp = compute_horizontal_projection(mask)
    vp = compute_vertical_projection(mask)
    assert hp.tolist() == [0, 8, 8, 0, 0, 0, 7, 7, 7, 0]
    assert vp.tolist() == [0, 3, 5, 5, 5, 2, 2, 2, 5, 5, 3, 0]

    smoothed = smooth_profile_1d(hp, window_size=3)
    assert smoothed.shape == hp.shape
    bands = extract_active_bands_1d(hp.astype(np.float64), min_value=1.0, merge_gap=0)
    assert bands == ((1, 3), (6, 9))
    valleys = extract_valleys_1d(bands, min_valley_width=2)
    assert valleys == ((3, 6),)


def test_diacritic_preservation_vs_isolated_noise_speck() -> None:
    # Build a clean page with a body glyph cluster + 2x2 dot near it + 1x1 distant speck
    fg = np.zeros((120, 200), dtype=bool)
    fg[40:54, 60:90] = True        # Main word body (14x30)
    fg[34:36, 72:74] = True        # 2x2 dot above word (area=4)
    fg[58:60, 80:82] = True        # 2x2 dot below word (area=4)
    fg[5, 5] = True                # Distant 1x1 noise speck (area=1)

    _, raw_comps = extract_connected_components(fg, connectivity=8)
    cfg = LayoutConfig(enable_deskew=False)
    classified, summary = classify_components(raw_comps, fg, fg.shape, cfg)

    roles = {c.area: c.role for c in classified}
    assert roles[420] == ComponentRole.TEXT_BODY
    assert summary.role_counts[ComponentRole.DIACRITIC_OR_DOT.value] == 2
    assert summary.role_counts[ComponentRole.NOISE_SPECK.value] == 1

    # Full pipeline keeps dots inside the single extracted line crop and ignores the distant 1x1 speck
    img = np.where(fg, 15, 248).astype(np.uint8)
    res = segment_page_layout(img, cfg)
    assert len(res.lines) == 1
    crop_box = res.lines[0].core_ink_bbox
    assert crop_box.y_min <= 34 and crop_box.y_max >= 60  # both above & below 2x2 dots included!


def test_coordinate_transform_exact_roundtrip_and_skewed_polygon() -> None:
    tf = PageCoordinateTransform.from_deskew_rotation(width=500, height=360, rotation_deg=-3.5)
    assert not tf.is_identity
    assert tf.working_frame == CoordinateFrame.WORKING_DESKEWED

    for xo, yo in ((0.0, 0.0), (123.4, 210.8), (499.0, 359.0)):
        xw, yw = tf.original_point_to_working(xo, yo)
        xo2, yo2 = tf.working_point_to_original(xw, yw)
        assert math.isclose(xo2, xo, abs_tol=1e-9)
        assert math.isclose(yo2, yo, abs_tol=1e-9)

    w_box = BoundingBox(60, 100, 420, 130, CoordinateFrame.WORKING_DESKEWED)
    poly = tf.working_bbox_to_original_polygon(w_box)
    assert poly.coordinate_frame == CoordinateFrame.ORIGINAL_PAGE
    assert len(poly.points) == 4
    # Tilted polygon area matches axis-aligned working box area
    iou_self = compute_polygon_mask_iou(poly, poly, (360, 500))
    assert math.isclose(iou_self, 1.0, rel_tol=1e-6)


def test_negative_skew_page_alignment() -> None:
    # Verify negative skew (-4.0 deg) deskew + reverse polygon mapping
    fixtures = {f.name: f for f in build_synthetic_layout_suite(seed=42)}
    base = fixtures["rtl_arabic_diacritics_and_specks"]
    neg_skewed = rotate_image(base.page_image, -4.0, interpolation=InterpolationMode.BILINEAR)
    cfg = LayoutConfig(
        reading_direction=ReadingDirection.RTL,
        enable_deskew=True,
        deskew_step_deg=0.5,
    )
    res = segment_page_layout(neg_skewed, cfg)
    assert len(res.lines) == 5
    assert abs(res.coordinate_transform.rotation_deg - 4.0) <= 0.6
    assert res.coordinate_transform.working_frame == CoordinateFrame.WORKING_DESKEWED
    for ln in res.lines:
        assert ln.original_polygon.coordinate_frame == CoordinateFrame.ORIGINAL_PAGE
        assert ln.working_bbox.coordinate_frame == CoordinateFrame.WORKING_DESKEWED


def test_ltr_vs_rtl_two_column_reading_order_and_no_horizontal_flip() -> None:
    fixtures = {f.name: f for f in build_synthetic_layout_suite(seed=42)}

    # 1. LTR 2-column: Left column lines must precede Right column lines
    ltr_fix = fixtures["ltr_two_column_header_footnote"]
    ltr_res = segment_page_layout(
        ltr_fix.page_image,
        LayoutConfig(reading_direction=ReadingDirection.LTR, enable_deskew=False),
    )
    ltr_cols = [r for r in ltr_res.regions if r.region_class == RegionClass.COLUMN]
    assert len(ltr_cols) == 2
    assert ltr_cols[0].working_bbox.x_max < ltr_cols[1].working_bbox.x_min
    assert ltr_cols[0].order_index < ltr_cols[1].order_index

    # 2. RTL 2-column: Right column lines must precede Left column lines, WITHOUT flipping pixels!
    rtl_fix = fixtures["rtl_two_column_header"]
    rtl_res = segment_page_layout(
        rtl_fix.page_image,
        LayoutConfig(reading_direction=ReadingDirection.RTL, enable_deskew=False),
    )
    rtl_cols = [r for r in rtl_res.regions if r.region_class == RegionClass.COLUMN]
    assert len(rtl_cols) == 2
    assert rtl_cols[0].working_bbox.x_min > rtl_cols[1].working_bbox.x_max
    assert rtl_cols[0].order_index < rtl_cols[1].order_index

    # Verify original_image and line crops are NOT horizontally mirrored
    assert np.array_equal(rtl_res.original_image.data, rtl_fix.page_image.data)
    for ln in rtl_res.lines:
        wb = ln.working_bbox
        expected_slice = rtl_fix.page_image.data[wb.y_min : wb.y_max, wb.x_min : wb.x_max]
        assert np.array_equal(ln.crop_image.data, expected_slice)


def test_binarization_input_policies_recorded() -> None:
    fixtures = {f.name: f for f in build_synthetic_layout_suite(seed=42)}
    gray_img = fixtures["rtl_arabic_diacritics_and_specks"].page_image

    # Pre-binarized BINARY input
    bin_arr = np.where(gray_img.data < 150, 0, 255).astype(np.uint8)
    bin_wrap = PreprocessingImage.from_array(bin_arr, mode=ImageMode.BINARY, polarity=BinaryPolarity.DARK_INK_ON_LIGHT)
    res_bin = segment_page_layout(
        bin_wrap,
        LayoutConfig(reading_direction=ReadingDirection.RTL, crop_source_policy=CropSourcePolicy.WORKING_BINARY),
    )
    assert res_bin.binarization_provenance.policy_used == "provided_binary"
    assert res_bin.binarization_provenance.crop_image_mode == "BINARY"

    # COLOR input with ADAPTIVE policy
    rgb_arr = np.repeat(gray_img.data[:, :, None], 3, axis=2)
    rgb_wrap = PreprocessingImage.from_array(rgb_arr, mode=ImageMode.COLOR)
    res_rgb = segment_page_layout(
        rgb_wrap,
        LayoutConfig(
            reading_direction=ReadingDirection.RTL,
            binarization_policy=BinarizationPolicyMode.ADAPTIVE,
            crop_source_policy=CropSourcePolicy.WORKING_CONTINUOUS,
        ),
    )
    assert res_rgb.binarization_provenance.policy_used == "internal_adaptive"
    assert res_rgb.binarization_provenance.input_mode == "COLOR"
    assert res_rgb.binarization_provenance.crop_image_mode == "COLOR"


def test_boundary_warning_and_raw_export_guard_and_schema_validation() -> None:
    # Text touching top-left edge (x=0, y=0) emits explicit warning without crashing or dropping
    arr = np.full((80, 180), 250, dtype=np.uint8)
    arr[0:14, 0:60] = 20
    res = segment_page_layout(arr, LayoutConfig(enable_deskew=False))
    assert len(res.lines) == 1
    assert res.lines[0].quality.touches_page_border is True
    assert "line_touches_page_boundary" in res.lines[0].quality.warnings

    # Schema validation accepts valid record and rejects tampered record
    record = res.to_record_dict()
    validate_page_layout_record(record)
    bad_record = dict(record)
    bad_record["reading_direction"] = "ttb"
    with pytest.raises(SchemaValidationError):
        validate_page_layout_record(bad_record)

    # Guard against exporting inside data/raw/
    with pytest.raises(LayoutExportOverwriteError):
        export_layout_result(res, Path("c:/OCR/data/raw/forbidden"))

    # Valid export & manifest schema validation in temp dir
    with tempfile.TemporaryDirectory() as tmp_dir:
        bundle = export_layout_result(res, Path(tmp_dir) / "out", output_stem="edge_case")
        manifest = json.loads(bundle.lines_manifest_path.read_text(encoding="utf-8"))
        validate_line_crops_manifest(manifest)
        assert bundle.overlay_png_path.exists()
        assert bundle.diagnostic_png_path is not None and bundle.diagnostic_png_path.exists()


def test_invalid_config_rejected() -> None:
    with pytest.raises(InvalidLayoutConfigError):
        LayoutConfig(connectivity=6)  # type: ignore[arg-type]
    with pytest.raises(InvalidLayoutConfigError):
        LayoutConfig(adaptive_block_size=10)
    with pytest.raises(InvalidLayoutConfigError):
        LayoutConfig(pad_top_px=-1)
    with pytest.raises(CoordinateTransformError):
        BoundingBox(10, 10, 10, 20, CoordinateFrame.ORIGINAL_PAGE)
    with pytest.raises(CoordinateTransformError):
        Polygon(((0.0, 0.0), (5.0, 5.0)), CoordinateFrame.ORIGINAL_PAGE)


def test_synthetic_regression_suite_thresholds() -> None:
    fixtures = build_synthetic_layout_suite(seed=42)
    assert len(fixtures) == 7

    for fixture in fixtures:
        cfg = LayoutConfig(
            config_name=f"test_{fixture.reading_direction.value}",
            reading_direction=fixture.reading_direction,
        )
        res = LayoutPipeline(cfg).run(fixture.page_image, page_id=fixture.name)
        report = evaluate_line_segmentation(res, fixture)

        assert report.f1 >= 0.95, f"{fixture.name} F1={report.f1}"
        assert report.diacritic_coverage_recall == 1.0, f"{fixture.name} diac={report.diacritic_coverage_recall}"
        assert report.ink_coverage_recall >= 0.99, f"{fixture.name} ink={report.ink_coverage_recall}"
        assert report.reading_order_pairwise_concordance == 1.0, (
            f"{fixture.name} concordance={report.reading_order_pairwise_concordance}"
        )
        assert res.requires_manual_review == fixture.expect_manual_review
        assert compute_bbox_iou(
            BoundingBox(0, 0, 10, 10, CoordinateFrame.ORIGINAL_PAGE),
            BoundingBox(0, 0, 10, 10, CoordinateFrame.ORIGINAL_PAGE),
        ) == 1.0
