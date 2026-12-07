"""CLI visual comparison, synthetic benchmark, and P01->P02 smoke script for Phase P02."""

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

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.image_processing import (  # noqa: E402
    AdaptiveMethod,
    BinaryPolarity,
    BorderMode,
    PipelineConfig,
    PreprocessingPipeline,
    StructuringElementShape,
    adaptive_threshold,
    analyze_contrast,
    build_synthetic_benchmark_suite,
    closing,
    compute_binary_overlap,
    compute_dot_survival_ratio,
    compute_projection_sharpness,
    compute_psnr,
    deskew_image,
    dilate,
    equalize_histogram,
    erode,
    gaussian_blur,
    generate_clean_document_page,
    median_filter,
    opening,
    render_comparison_panel,
    rgb_to_grayscale,
    save_comparison_panel,
    save_pipeline_result,
    threshold_otsu,
)
from src.ingestion import IngestionConfig, load_page  # noqa: E402
from src.ingestion.validators import compute_file_sha256  # noqa: E402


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
    """Generate synthetic pages, run every P02 algorithm, save visual panels, and summarize metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fixtures = {f.name: f for f in build_synthetic_benchmark_suite(seed=42)}
    summary: dict[str, Any] = {
        "note": "Image-level synthetic benchmarks only; no OCR/HTR CER claims until Phase P06+.",
        "benchmarks": [],
    }

    # 1. RGB rubrication -> grayscale
    f_rgb = fixtures["rgb_rubrication_to_gray"]
    gray_out = rgb_to_grayscale(f_rgb.degraded_image)
    c_rgb = analyze_contrast(gray_out)
    panel = render_comparison_panel(
        f_rgb.degraded_image,
        gray_out,
        title="01 - RGB to Grayscale (BT.601 Luminance)",
        subtitle="Preserves dark contrast on red rubrication heading (0.299R + 0.587G + 0.114B)",
        include_difference=False,
        metrics={"range": f"[{c_rgb.min_intensity}, {c_rgb.max_intensity}]", "mean": f"{c_rgb.mean_intensity:.1f}"},
    )
    save_comparison_panel(panel, output_dir / "01_rgb_to_grayscale.png")
    summary["benchmarks"].append({"step": "rgb_to_grayscale", "dynamic_range": c_rgb.dynamic_range})

    # 2. Low-contrast histogram & global equalization
    f_low = fixtures["low_contrast_faded"]
    eq_res = equalize_histogram(f_low.degraded_image)
    panel = render_comparison_panel(
        f_low.degraded_image,
        eq_res.image,
        title="02 - Histogram & Global Histogram Equalization",
        subtitle="Expands compressed [105, 165] intensities via discrete CDF lookup table",
        include_histograms=True,
        metrics={
            "range_before": str(eq_res.contrast_before.dynamic_range),
            "range_after": str(eq_res.contrast_after.dynamic_range),
            "p90_before": f"{eq_res.contrast_before.percentile_range_90:.1f}",
            "p90_after": f"{eq_res.contrast_after.percentile_range_90:.1f}",
        },
    )
    save_comparison_panel(panel, output_dir / "02_histogram_equalization.png")
    summary["benchmarks"].append(
        {
            "step": "equalize_histogram",
            "dynamic_range_before": eq_res.contrast_before.dynamic_range,
            "dynamic_range_after": eq_res.contrast_after.dynamic_range,
        }
    )

    # 3. Salt-and-pepper noise: Median 3x3 vs Median 5x5 vs Gaussian 3x3 (with Arabic dot survival)
    f_sp = fixtures["salt_and_pepper_arabic_dots"]
    med3 = median_filter(f_sp.degraded_image, kernel_size=3, border_mode=BorderMode.REFLECT)
    med5 = median_filter(f_sp.degraded_image, kernel_size=5, border_mode=BorderMode.REFLECT)
    gauss3 = gaussian_blur(f_sp.degraded_image, kernel_size=3, sigma=0.8)

    psnr_noisy = compute_psnr(f_sp.clean_gray, f_sp.degraded_image)
    psnr_med3 = compute_psnr(f_sp.clean_gray, med3)
    psnr_med5 = compute_psnr(f_sp.clean_gray, med5)
    psnr_gauss3 = compute_psnr(f_sp.clean_gray, gauss3)

    dots_med3 = compute_dot_survival_ratio(f_sp.dot_mask, threshold_otsu(med3).image)
    dots_med5 = compute_dot_survival_ratio(f_sp.dot_mask, threshold_otsu(med5).image)
    dots_gauss3 = compute_dot_survival_ratio(f_sp.dot_mask, threshold_otsu(gauss3).image)

    save_comparison_panel(
        render_comparison_panel(
            f_sp.degraded_image,
            med3,
            title="03a - Median Filter (3x3) on Salt-and-Pepper Arabic Dots",
            subtitle="Removes impulse noise while protecting 2x2 / 3x3 nuqta dots",
            include_difference=True,
            metrics={
                "PSNR_noisy": f"{psnr_noisy:.2f}dB",
                "PSNR_med3": f"{psnr_med3:.2f}dB",
                "PSNR_gauss3": f"{psnr_gauss3:.2f}dB",
                "dot_survival": f"{dots_med3:.2%}",
            },
        ),
        output_dir / "03a_median_3x3_salt_pepper.png",
    )
    save_comparison_panel(
        render_comparison_panel(
            f_sp.degraded_image,
            med5,
            title="03b - Median Filter (5x5) Warning: Erases Small Arabic Dots",
            subtitle="5x5 window (25 px) deletes 2x2 (4 px) nuqta dots",
            include_difference=True,
            metrics={
                "PSNR_med5": f"{psnr_med5:.2f}dB",
                "dot_survival_med3": f"{dots_med3:.2%}",
                "dot_survival_med5": f"{dots_med5:.2%}",
            },
        ),
        output_dir / "03b_median_5x5_dot_loss.png",
    )
    summary["benchmarks"].append(
        {
            "step": "denoise_salt_pepper",
            "psnr_noisy_db": round(psnr_noisy, 3),
            "psnr_median_3x3_db": round(psnr_med3, 3),
            "psnr_median_5x5_db": round(psnr_med5, 3),
            "psnr_gaussian_3x3_db": round(psnr_gauss3, 3),
            "dot_survival_median_3x3": round(dots_med3, 4),
            "dot_survival_median_5x5": round(dots_med5, 4),
            "dot_survival_gaussian_3x3": round(dots_gauss3, 4),
        }
    )

    # 4. Gaussian grain comparison
    f_gauss = fixtures["gaussian_grain"]
    gauss5 = gaussian_blur(f_gauss.degraded_image, kernel_size=5, sigma=1.1)
    med3_g = median_filter(f_gauss.degraded_image, kernel_size=3)
    psnr_g_noisy = compute_psnr(f_gauss.clean_gray, f_gauss.degraded_image)
    psnr_g_blur = compute_psnr(f_gauss.clean_gray, gauss5)
    psnr_g_med3 = compute_psnr(f_gauss.clean_gray, med3_g)
    save_comparison_panel(
        render_comparison_panel(
            f_gauss.degraded_image,
            gauss5,
            title="04 - Gaussian Smoothing (5x5, sigma=1.1) on Gaussian Noise",
            subtitle="2D convolution reference comparison against 3x3 median",
            include_difference=True,
            metrics={
                "PSNR_noisy": f"{psnr_g_noisy:.2f}dB",
                "PSNR_gauss5": f"{psnr_g_blur:.2f}dB",
                "PSNR_med3": f"{psnr_g_med3:.2f}dB",
            },
        ),
        output_dir / "04_gaussian_smoothing.png",
    )
    summary["benchmarks"].append(
        {
            "step": "gaussian_blur_5x5",
            "psnr_noisy_db": round(psnr_g_noisy, 3),
            "psnr_gaussian_5x5_db": round(psnr_g_blur, 3),
            "psnr_median_3x3_db": round(psnr_g_med3, 3),
        }
    )

    # 5. Otsu vs Adaptive Thresholding under uneven illumination
    f_illum = fixtures["uneven_illumination"]
    otsu_res = threshold_otsu(f_illum.degraded_image)
    adap_mean = adaptive_threshold(
        f_illum.degraded_image, block_size=31, c_offset=10.0, method=AdaptiveMethod.MEAN
    )
    adap_gauss = adaptive_threshold(
        f_illum.degraded_image, block_size=31, c_offset=10.0, method=AdaptiveMethod.GAUSSIAN
    )
    ov_otsu = compute_binary_overlap(f_illum.clean_binary_ink, otsu_res.image)
    ov_adap_m = compute_binary_overlap(f_illum.clean_binary_ink, adap_mean)
    ov_adap_g = compute_binary_overlap(f_illum.clean_binary_ink, adap_gauss)

    save_comparison_panel(
        render_comparison_panel(
            f_illum.degraded_image,
            otsu_res.image,
            title="05a - Global Otsu Thresholding on Uneven Illumination",
            subtitle="Single threshold fails in shadowed left margin",
            include_histograms=True,
            threshold_marker=otsu_res.threshold,
            metrics={
                "otsu_t": str(otsu_res.threshold),
                "eta": f"{otsu_res.separability:.3f}",
                "IoU": f"{ov_otsu['iou']:.3f}",
                "Dice": f"{ov_otsu['dice']:.3f}",
            },
        ),
        output_dir / "05a_otsu_uneven_illumination.png",
    )
    save_comparison_panel(
        render_comparison_panel(
            f_illum.degraded_image,
            adap_mean,
            title="05b - Adaptive Mean Thresholding (31x31, C=10) on Uneven Illumination",
            subtitle="Integral-image local threshold adapts cleanly across shadow gradient",
            include_histograms=False,
            metrics={
                "IoU_otsu": f"{ov_otsu['iou']:.3f}",
                "IoU_adap_mean": f"{ov_adap_m['iou']:.3f}",
                "IoU_adap_gauss": f"{ov_adap_g['iou']:.3f}",
            },
        ),
        output_dir / "05b_adaptive_mean_uneven_illumination.png",
    )
    summary["benchmarks"].append(
        {
            "step": "threshold_uneven_illumination",
            "otsu_threshold": otsu_res.threshold,
            "otsu_separability": round(otsu_res.separability, 4),
            "otsu_iou": round(ov_otsu["iou"], 4),
            "adaptive_mean_iou": round(ov_adap_m["iou"], 4),
            "adaptive_gaussian_iou": round(ov_adap_g["iou"], 4),
        }
    )

    # 6. Morphology on broken strokes & specks
    f_morph = fixtures["broken_strokes_and_specks"]
    opened = opening(f_morph.degraded_image, shape=StructuringElementShape.RECTANGLE, kernel_size=3)
    closed = closing(f_morph.degraded_image, shape=StructuringElementShape.RECTANGLE, kernel_size=3)
    eroded = erode(f_morph.degraded_image, shape=StructuringElementShape.CROSS, kernel_size=3)
    dilated = dilate(f_morph.degraded_image, shape=StructuringElementShape.CROSS, kernel_size=3)

    ov_raw_morph = compute_binary_overlap(f_morph.clean_binary_ink, f_morph.degraded_image)
    ov_closed = compute_binary_overlap(f_morph.clean_binary_ink, closed)
    ov_opened = compute_binary_overlap(f_morph.clean_binary_ink, opened)
    ov_dilated = compute_binary_overlap(f_morph.clean_binary_ink, dilated)
    ov_eroded = compute_binary_overlap(f_morph.clean_binary_ink, eroded)

    save_comparison_panel(
        render_comparison_panel(
            f_morph.degraded_image,
            closed,
            title="06 - Morphological Closing (3x3 Rectangle) on Broken Strokes",
            subtitle="Bridges 1-px hairline stroke gaps; opening/erosion/dilation also measured",
            include_difference=True,
            metrics={
                "IoU_broken": f"{ov_raw_morph['iou']:.3f}",
                "IoU_closing": f"{ov_closed['iou']:.3f}",
                "IoU_opening": f"{ov_opened['iou']:.3f}",
                "IoU_dilate": f"{ov_dilated['iou']:.3f}",
                "IoU_erode": f"{ov_eroded['iou']:.3f}",
            },
        ),
        output_dir / "06_morphology_closing.png",
    )
    summary["benchmarks"].append(
        {
            "step": "morphology_broken_strokes",
            "iou_broken": round(ov_raw_morph["iou"], 4),
            "iou_closing": round(ov_closed["iou"], 4),
            "iou_opening": round(ov_opened["iou"], 4),
            "iou_dilate": round(ov_dilated["iou"], 4),
            "iou_erode": round(ov_eroded["iou"], 4),
        }
    )

    # 7. Projection-profile deskew
    f_skew = fixtures["skewed_page_pos_5_5"]
    deskew_res = deskew_image(
        f_skew.degraded_image,
        min_angle_deg=-15.0,
        max_angle_deg=15.0,
        angle_step_deg=0.5,
    )
    sharp_before = compute_projection_sharpness(f_skew.degraded_image)
    sharp_after = compute_projection_sharpness(deskew_res.image)
    save_comparison_panel(
        render_comparison_panel(
            f_skew.degraded_image,
            deskew_res.image,
            title="07 - Projection-Profile Deskew (+5.5 deg synthetic tilt)",
            subtitle="Inverse-mapped bilinear rotation restores horizontal baselines without RTL flip",
            include_difference=False,
            metrics={
                "est_skew": f"{deskew_res.estimate.skew_angle_deg:+.2f} deg",
                "applied_rot": f"{deskew_res.estimate.correction_angle_deg:+.2f} deg",
                "proj_var_before": f"{sharp_before:.0f}",
                "proj_var_after": f"{sharp_after:.0f}",
            },
        ),
        output_dir / "07_deskew_projection_profile.png",
    )
    summary["benchmarks"].append(
        {
            "step": "deskew",
            "true_skew_deg": 5.5,
            "estimated_skew_deg": deskew_res.estimate.skew_angle_deg,
            "correction_angle_deg": deskew_res.estimate.correction_angle_deg,
            "confidence_ratio": round(deskew_res.estimate.confidence_ratio, 3),
            "projection_variance_before": round(sharp_before, 2),
            "projection_variance_after": round(sharp_after, 2),
        }
    )

    summary_path = output_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_self_test() -> int:
    """Verify P01 -> P02 pipeline execution, derived saving, and raw SHA-256 immutability."""
    clean_gray, _, _ = generate_clean_document_page(width=180, height=120, script_style="mixed")
    rgb = np.stack([clean_gray, clean_gray, clean_gray], axis=-1)

    with tempfile.TemporaryDirectory(prefix="miras_p02_selftest_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        raw_dir = tmp_root / "raw"
        processed_dir = tmp_root / "processed"
        raw_dir.mkdir()
        raw_png = raw_dir / "sample_raw.png"
        Image.fromarray(rgb, mode="RGB").save(raw_png, format="PNG")
        raw_sha_before = compute_file_sha256(raw_png)

        page = load_page(raw_png, page_index=0, config=IngestionConfig())
        for recipe_name in ("no_preprocessing.json", "tr_latin_print_default.json"):
            cfg = PipelineConfig.from_json_file(REPO_ROOT / "configs" / "preprocessing" / recipe_name)
            result = PreprocessingPipeline(cfg).run(page)
            png_out, json_out = save_pipeline_result(
                result, processed_dir, source_path=raw_png
            )
            sidecar = json.loads(json_out.read_text(encoding="utf-8"))
            assert sidecar["source_sha256"] == raw_sha_before
            assert sidecar["output_sha256"] == compute_file_sha256(png_out)

        raw_sha_after = compute_file_sha256(raw_png)
        assert raw_sha_before == raw_sha_after
        print(
            sanitize_text(
                f"Self-test PASSED | raw_sha256={raw_sha_before[:16]}... (unchanged) | "
                f"recipes_verified=[no_preprocessing, tr_latin_print_default]"
            )
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Phase P02 preprocessing visualization and self-test."""
    parser = argparse.ArgumentParser(
        description="MIRAS OCR Phase P02 preprocessing visual comparison and pipeline runner."
    )
    parser.add_argument("input_path", nargs="?", help="Optional raw image or PDF path.")
    parser.add_argument(
        "--synthetic-suite",
        action="store_true",
        help="Generate synthetic test pages and save before/after + histogram panels.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run a temporary P01->P02 end-to-end immutability smoke test.",
    )
    parser.add_argument(
        "--recipe",
        default=str(REPO_ROOT / "configs" / "preprocessing" / "tr_latin_print_default.json"),
        help="Path to preprocessing JSON recipe when running on input_path.",
    )
    parser.add_argument(
        "--page",
        type=int,
        default=0,
        help="0-based page index when ingesting input_path (default: 0).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "outputs" / "p02_visuals"),
        help="Output directory for derived visuals or processed outputs.",
    )
    parser.add_argument(
        "--save-visual",
        action="store_true",
        help="Also save a before/after visual panel when running on input_path.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.synthetic_suite:
        summary = run_synthetic_suite(Path(args.output_dir))
        print(sanitize_text("=== MIRAS OCR P02 Synthetic Benchmark Summary ==="))
        for item in summary["benchmarks"]:
            print(sanitize_text(json.dumps(item)))
        print(sanitize_text(f"Visual panels saved to: {Path(args.output_dir)}"))
        return 0

    if not args.input_path:
        parser.error("Provide an input_path, --synthetic-suite, or --self-test.")

    src_path = Path(args.input_path)
    page = load_page(src_path, page_index=args.page, config=IngestionConfig())
    cfg = PipelineConfig.from_json_file(args.recipe)
    result = PreprocessingPipeline(cfg).run(page)
    out_dir = Path(args.output_dir)
    png_out, json_out = save_pipeline_result(result, out_dir, source_path=src_path)
    if args.save_visual:
        panel = render_comparison_panel(
            page.image,
            result.output_image,
            title=f"Pipeline: {cfg.recipe_name}",
            include_histograms=(result.output_image.data.ndim == 2 and page.image.ndim == 2),
        )
        save_comparison_panel(panel, out_dir / f"{png_out.stem}_comparison.png")

    print(
        sanitize_text(
            f"Saved derived image '{png_out.name}' and sidecar '{json_out.name}' "
            f"(mode={result.output_image.mode.value})."
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
