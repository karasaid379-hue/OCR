"""Unit and acceptance tests for MIRAS OCR Phase P01 (image and PDF ingestion)."""

from __future__ import annotations

import getpass
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from PIL import Image, ImageOps
import pymupdf
import pytest

from src.ingestion import (
    AlphaPolicy,
    ColorMode,
    CorruptDocumentError,
    EmptyFileError,
    EncryptedDocumentError,
    IngestionConfig,
    IngestionLimits,
    InvalidConfigurationError,
    InvalidDimensionsError,
    InvalidPageIndexError,
    OrientationPolicy,
    PdfColorSpace,
    ResourceLimitExceededError,
    SourceFileNotFoundError,
    SourceFormat,
    UnsupportedColorModeError,
    UnsupportedFormatError,
    inspect_document,
    iter_document_pages,
    load_document,
    load_page,
)
from src.ingestion.validators import validate_dimensions
from tests.conftest import REPO_ROOT, create_multipage_pdf, make_asymmetric_rgb_image


def _file_fingerprint(path: Path) -> tuple[str, int, int]:
    """Return (sha256, size_bytes, st_mtime_ns) for immutability assertions."""
    stat = path.stat()
    digest = sha256(path.read_bytes()).hexdigest()
    return digest, stat.st_size, stat.st_mtime_ns


def test_png_rgb_channel_order_and_embedded_dpi(tmp_path: Path) -> None:
    """Verify RGB PNG loads with exact RGB (not BGR) channel order and embedded DPI."""
    png_path = tmp_path / "rgb_sample.png"
    make_asymmetric_rgb_image(16, 10).save(png_path, format="PNG", dpi=(300, 300))

    page = load_page(png_path)
    assert page.source_format == SourceFormat.PNG
    assert page.color_mode == ColorMode.RGB
    assert page.channel_count == 3
    assert page.channel_order == "RGB"
    assert page.width == 16
    assert page.height == 10
    assert page.image.shape == (10, 16, 3)
    assert page.image.dtype == np.uint8
    assert tuple(int(v) for v in page.image[0, 0]) == (255, 0, 0)
    assert tuple(int(v) for v in page.image[0, 15]) == (0, 255, 0)
    assert tuple(int(v) for v in page.image[9, 0]) == (0, 0, 255)
    assert page.dpi_info.dpi_source == "embedded_metadata"
    assert page.dpi_info.dpi_x == pytest.approx(300.0, abs=0.1)
    assert page.dpi_info.dpi_y == pytest.approx(300.0, abs=0.1)
    assert page.dpi_info.is_rasterized_pdf is False


def test_png_grayscale_and_missing_dpi_warning(tmp_path: Path) -> None:
    """Verify 8-bit grayscale PNG loads as 2D (H, W) array and warns when DPI is absent."""
    gray_arr = np.arange(80, dtype=np.uint8).reshape((8, 10))
    png_path = tmp_path / "gray_no_dpi.png"
    Image.fromarray(gray_arr, mode="L").save(png_path, format="PNG")

    page = load_page(png_path)
    assert page.color_mode == ColorMode.GRAY
    assert page.channel_count == 1
    assert page.channel_order == "GRAY"
    assert page.image.shape == (8, 10)
    assert np.array_equal(page.image, gray_arr)
    assert page.dpi_info.dpi_source == "unknown"
    assert page.dpi_info.dpi_x is None
    assert any("missing_dpi_metadata" in w for w in page.warnings)


def test_rgba_preserve_and_reject_policies(tmp_path: Path) -> None:
    """Verify RGBA alpha channel is preserved with warning or rejected per AlphaPolicy."""
    rgba_arr = np.full((6, 8, 4), 255, dtype=np.uint8)
    rgba_arr[2, 3] = [12, 34, 56, 128]
    rgba_path = tmp_path / "alpha_sample.png"
    Image.fromarray(rgba_arr, mode="RGBA").save(rgba_path, format="PNG", dpi=(150, 150))

    preserved = load_page(rgba_path, config=IngestionConfig(alpha_policy=AlphaPolicy.PRESERVE))
    assert preserved.color_mode == ColorMode.RGBA
    assert preserved.channel_count == 4
    assert preserved.channel_order == "RGBA"
    assert preserved.image.shape == (6, 8, 4)
    assert np.array_equal(preserved.image, rgba_arr)
    assert any("alpha_channel_present" in w and "min_alpha=128" in w for w in preserved.warnings)

    with pytest.raises(UnsupportedColorModeError, match="AlphaPolicy.REJECT"):
        load_page(rgba_path, config=IngestionConfig(alpha_policy=AlphaPolicy.REJECT))


def test_jpeg_and_bmp_rgb_and_grayscale(tmp_path: Path) -> None:
    """Verify JPEG (.jpg) and BMP (.bmp) load cleanly in RGB and GRAY modes."""
    jpg_rgb = tmp_path / "sample.jpg"
    jpg_gray = tmp_path / "sample_gray.jpeg"
    bmp_rgb = tmp_path / "sample.bmp"
    bmp_gray = tmp_path / "sample_gray.bmp"

    rgb_img = make_asymmetric_rgb_image(14, 12)
    gray_img = Image.fromarray(np.full((12, 14), 111, dtype=np.uint8), mode="L")

    rgb_img.save(jpg_rgb, format="JPEG", quality=95, dpi=(200, 200))
    gray_img.save(jpg_gray, format="JPEG", quality=95)
    rgb_img.save(bmp_rgb, format="BMP", dpi=(96, 96))
    gray_img.save(bmp_gray, format="BMP")

    p_jpg_rgb = load_page(jpg_rgb)
    assert p_jpg_rgb.source_format == SourceFormat.JPEG
    assert p_jpg_rgb.color_mode == ColorMode.RGB
    assert p_jpg_rgb.image.shape == (12, 14, 3)

    p_jpg_gray = load_page(jpg_gray)
    assert p_jpg_gray.source_format == SourceFormat.JPEG
    assert p_jpg_gray.color_mode == ColorMode.GRAY
    assert p_jpg_gray.image.shape == (12, 14)

    p_bmp_rgb = load_page(bmp_rgb)
    assert p_bmp_rgb.source_format == SourceFormat.BMP
    assert p_bmp_rgb.color_mode == ColorMode.RGB
    assert np.array_equal(p_bmp_rgb.image, np.asarray(rgb_img))

    p_bmp_gray = load_page(bmp_gray)
    assert p_bmp_gray.source_format == SourceFormat.BMP
    assert p_bmp_gray.color_mode == ColorMode.GRAY
    assert p_bmp_gray.image.shape == (12, 14)


def test_single_and_multipage_tiff(tmp_path: Path) -> None:
    """Verify single-page and 3-frame multi-page TIFF frame counts, dimensions, and pixels."""
    single_tif = tmp_path / "single.tif"
    make_asymmetric_rgb_image(12, 9).save(single_tif, format="TIFF", dpi=(300, 300))
    single_doc = load_document(single_tif)
    assert single_doc.metadata.source_format == SourceFormat.TIFF
    assert single_doc.metadata.total_page_count == 1
    assert single_doc.pages[0].width == 12
    assert single_doc.pages[0].height == 9

    f0 = Image.fromarray(np.full((8, 10, 3), 50, dtype=np.uint8), mode="RGB")
    f1 = Image.fromarray(np.full((12, 6), 120, dtype=np.uint8), mode="L")
    f2 = make_asymmetric_rgb_image(14, 7)

    multi_tif = tmp_path / "multipage.tiff"
    f0.save(multi_tif, format="TIFF", save_all=True, append_images=[f1, f2], dpi=(240, 240))

    doc = load_document(multi_tif)
    assert doc.metadata.total_page_count == 3
    assert [(p.page_index, p.width, p.height, p.color_mode) for p in doc.pages] == [
        (0, 10, 8, ColorMode.RGB),
        (1, 6, 12, ColorMode.GRAY),
        (2, 14, 7, ColorMode.RGB),
    ]
    assert np.array_equal(doc.pages[2].image, np.asarray(f2))


def test_exif_orientation_apply_ignore_and_mirror_warning(tmp_path: Path) -> None:
    """Verify EXIF orientation=6 rotation (JPEG & TIFF) and orientation=2 mirror warning."""
    raw_img = make_asymmetric_rgb_image(12, 8)
    exif_6 = raw_img.getexif()
    exif_6[0x0112] = 6

    for ext, fmt in (("jpg", "JPEG"), ("tiff", "TIFF")):
        rot_path = tmp_path / f"exif_rot6.{ext}"
        save_kwargs = {"format": fmt, "exif": exif_6.tobytes(), "dpi": (300, 300)}
        if fmt == "JPEG":
            save_kwargs["quality"] = 100
            save_kwargs["subsampling"] = 0
        raw_img.save(rot_path, **save_kwargs)

        applied = load_page(
            rot_path,
            config=IngestionConfig(orientation_policy=OrientationPolicy.APPLY_EXIF),
        )
        with Image.open(rot_path) as ref_im:
            expected_arr = np.asarray(ImageOps.exif_transpose(ref_im))
        assert applied.width == 8
        assert applied.height == 12
        assert applied.orientation_info.raw_exif_orientation == 6
        assert applied.orientation_info.orientation_applied is True
        assert applied.orientation_info.applied_transform == "exif_6_rot90_cw"
        assert np.array_equal(applied.image, expected_arr)

        ignored = load_page(
            rot_path,
            config=IngestionConfig(orientation_policy=OrientationPolicy.IGNORE_EXIF),
        )
        assert ignored.width == 12
        assert ignored.height == 8
        assert ignored.orientation_info.orientation_applied is False
        assert ignored.orientation_info.applied_transform == "none"
        if fmt == "TIFF":
            assert np.array_equal(ignored.image, np.asarray(raw_img))
        assert any("ignored_exif_orientation" in w for w in ignored.warnings)

    exif_2 = raw_img.getexif()
    exif_2[0x0112] = 2
    mirror_path = tmp_path / "exif_mirror2.tiff"
    raw_img.save(mirror_path, format="TIFF", exif=exif_2.tobytes())
    mirrored = load_page(mirror_path)
    assert mirrored.orientation_info.orientation_applied is True
    assert any("exif_mirror_transform_applied" in w for w in mirrored.warnings)


def test_multipage_pdf_rasterization_dpi_rotation_and_streaming(tmp_path: Path) -> None:
    """Verify multi-page PDF count, exact DPI pixel dimensions, source mode, and rotation."""
    pdf_path = create_multipage_pdf(tmp_path / "multi.pdf")

    meta = inspect_document(pdf_path)
    assert meta.source_format == SourceFormat.PDF
    assert meta.total_page_count == 3

    doc_300 = load_document(pdf_path)  # Default 300 DPI
    assert len(doc_300.pages) == 3
    p0, p1, p2 = doc_300.pages

    # Page 0: 72 x 144 pt @ 300 DPI -> 300 x 600 px
    assert (p0.width, p0.height) == (300, 600)
    assert p0.dpi_info.dpi_x == 300.0
    assert p0.dpi_info.dpi_source == "pdf_rasterization"
    assert p0.dpi_info.is_rasterized_pdf is True
    assert p0.dpi_info.pdf_source_mode == "native_text"

    # Page 1: 144 x 72 pt @ 300 DPI -> 600 x 300 px
    assert (p1.width, p1.height) == (600, 300)
    assert p1.dpi_info.pdf_source_mode == "scanned_image"

    # Page 2: 72 x 72 pt @ 300 DPI -> 300 x 300 px
    assert (p2.width, p2.height) == (300, 300)
    assert p2.dpi_info.pdf_source_mode == "mixed"

    # Custom 150 DPI override -> 150 x 300 px for page 0
    p0_150 = load_page(pdf_path, page_index=0, config=IngestionConfig(pdf_dpi=150))
    assert (p0_150.width, p0_150.height) == (150, 300)
    assert p0_150.dpi_info.dpi_x == 150.0

    # Grayscale & RGBA PDF rasterization modes + streaming subset
    streamed = list(
        iter_document_pages(
            pdf_path,
            page_indices=[2, 0],
            config=IngestionConfig(pdf_dpi=72, pdf_color_space=PdfColorSpace.GRAY),
        )
    )
    assert [(p.page_index, p.width, p.height, p.color_mode) for p in streamed] == [
        (2, 72, 72, ColorMode.GRAY),
        (0, 72, 144, ColorMode.GRAY),
    ]

    # PDF /Rotate 90 metadata and empty_or_vector detection
    rot_pdf = tmp_path / "rotated.pdf"
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=72, height=144)
        page.set_rotation(90)
        doc.save(str(rot_pdf))
    finally:
        doc.close()

    rot_page = load_page(rot_pdf, config=IngestionConfig(pdf_dpi=144))
    assert (rot_page.width, rot_page.height) == (288, 144)
    assert rot_page.dpi_info.pdf_source_mode == "empty_or_vector"
    assert rot_page.orientation_info.pdf_rotation_degrees == 90
    assert rot_page.orientation_info.orientation_applied is True
    assert rot_page.orientation_info.applied_transform == "pdf_rotate_90"


def test_validation_errors_corrupt_empty_unsupported_encrypted_and_indices(tmp_path: Path) -> None:
    """Verify clear typed errors for missing, empty, corrupt, mislabeled, encrypted, and bad indices."""
    with pytest.raises(SourceFileNotFoundError):
        load_page(tmp_path / "does_not_exist.png")
    with pytest.raises(SourceFileNotFoundError):
        load_page(tmp_path)  # Directory path

    empty_png = tmp_path / "empty.png"
    empty_png.write_bytes(b"")
    with pytest.raises(EmptyFileError):
        load_page(empty_png)

    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    with pytest.raises(EmptyFileError):
        load_page(empty_pdf)

    corrupt_png = tmp_path / "corrupt.png"
    corrupt_png.write_bytes(b"\x89PNG\r\n\x1a\nbroken_png_payload")
    with pytest.raises(CorruptDocumentError):
        load_page(corrupt_png)

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\n%%truncated_garbage")
    with pytest.raises(CorruptDocumentError):
        load_page(corrupt_pdf)

    # Unsupported extensions
    for bad_name in ("sample.gif", "sample.webp", "notes.txt", "no_extension"):
        bad_path = tmp_path / bad_name
        bad_path.write_bytes(b"dummy")
        with pytest.raises(UnsupportedFormatError):
            load_page(bad_path)

    # Mislabeled containers: GIF bytes saved as .png, PNG bytes saved as .pdf
    mislabeled_png = tmp_path / "actually_gif.png"
    Image.new("RGB", (8, 8), color=(1, 2, 3)).save(mislabeled_png, format="GIF")
    with pytest.raises(UnsupportedFormatError, match="Silent reinterpretation is disabled"):
        load_page(mislabeled_png)

    mislabeled_pdf = tmp_path / "actually_png.pdf"
    Image.new("RGB", (8, 8), color=(1, 2, 3)).save(mislabeled_pdf, format="PNG")
    with pytest.raises(UnsupportedFormatError, match="Silent reinterpretation is disabled"):
        load_page(mislabeled_pdf)

    # Unsupported color modes (CMYK, palette P, 1-bit 1, 16-bit I;16)
    cmyk_path = tmp_path / "cmyk.jpg"
    Image.new("CMYK", (8, 8), color=(0, 0, 0, 0)).save(cmyk_path, format="JPEG")
    with pytest.raises(UnsupportedColorModeError):
        load_page(cmyk_path)

    pal_path = tmp_path / "palette.png"
    Image.new("RGB", (8, 8), color=(10, 20, 30)).convert("P").save(pal_path, format="PNG")
    with pytest.raises(UnsupportedColorModeError):
        load_page(pal_path)

    bit1_path = tmp_path / "binary1.png"
    Image.new("1", (8, 8), color=1).save(bit1_path, format="PNG")
    with pytest.raises(UnsupportedColorModeError):
        load_page(bit1_path)

    i16_path = tmp_path / "uint16.png"
    Image.new("I;16", (8, 8), 1000).save(i16_path, format="PNG")
    with pytest.raises(UnsupportedColorModeError):
        load_page(i16_path)

    # Zero-dimension validation
    with pytest.raises(InvalidDimensionsError):
        validate_dimensions(0, 10, IngestionLimits())
    with pytest.raises(InvalidDimensionsError):
        validate_dimensions(10, 0, IngestionLimits())

    # Encrypted PDF
    enc_pdf = tmp_path / "encrypted.pdf"
    doc = pymupdf.open()
    try:
        doc.new_page(width=72, height=72).insert_text((10, 20), "Secret")
        doc.save(
            str(enc_pdf),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="user123",
            owner_pw="owner123",
        )
    finally:
        doc.close()
    with pytest.raises(EncryptedDocumentError):
        load_page(enc_pdf)

    # Invalid page indices (PNG and multi-page PDF) and eager iter_document_pages validation
    valid_png = tmp_path / "valid.png"
    make_asymmetric_rgb_image(8, 8).save(valid_png, format="PNG")
    with pytest.raises(InvalidPageIndexError):
        load_page(valid_png, page_index=1)
    with pytest.raises(InvalidPageIndexError):
        load_page(valid_png, page_index=-1)
    with pytest.raises(InvalidPageIndexError):
        load_page(valid_png, page_index=True)  # type: ignore[arg-type]

    valid_pdf = create_multipage_pdf(tmp_path / "valid_3.pdf")
    with pytest.raises(InvalidPageIndexError):
        load_page(valid_pdf, page_index=3)
    with pytest.raises(InvalidPageIndexError):
        iter_document_pages(valid_pdf, page_indices=[])
    with pytest.raises(SourceFileNotFoundError):
        iter_document_pages(tmp_path / "missing_eager.pdf")


def test_resource_limits_and_config_validation(tmp_path: Path) -> None:
    """Verify configurable caps raise ResourceLimitExceededError without silent downsampling."""
    with pytest.raises(InvalidConfigurationError):
        IngestionConfig(pdf_dpi=10)
    with pytest.raises(InvalidConfigurationError):
        IngestionConfig(pdf_dpi=True)  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigurationError):
        IngestionLimits(max_file_size_bytes=0)
    with pytest.raises(InvalidConfigurationError):
        IngestionLimits(min_pdf_dpi=300, max_pdf_dpi=150)

    png_path = tmp_path / "sized.png"
    make_asymmetric_rgb_image(40, 30).save(png_path, format="PNG")

    with pytest.raises(ResourceLimitExceededError, match="max_file_size_bytes"):
        load_page(png_path, config=IngestionConfig(limits=IngestionLimits(max_file_size_bytes=10)))

    with pytest.raises(ResourceLimitExceededError, match="Silent downsampling is disabled"):
        load_page(png_path, config=IngestionConfig(limits=IngestionLimits(max_dimension_px=35)))

    with pytest.raises(ResourceLimitExceededError, match="Silent downsampling is disabled"):
        load_page(png_path, config=IngestionConfig(limits=IngestionLimits(max_pixels_per_page=1000)))

    pdf_path = create_multipage_pdf(tmp_path / "capped.pdf")
    with pytest.raises(ResourceLimitExceededError, match="max_page_count"):
        load_document(pdf_path, config=IngestionConfig(limits=IngestionLimits(max_page_count=2)))

    with pytest.raises(ResourceLimitExceededError, match="Silent downsampling is disabled"):
        load_page(
            pdf_path,
            page_index=0,
            config=IngestionConfig(pdf_dpi=300, limits=IngestionLimits(max_dimension_px=400)),
        )

    with pytest.raises(ResourceLimitExceededError, match="max_total_pixel_bytes"):
        load_document(
            pdf_path,
            config=IngestionConfig(pdf_dpi=300, limits=IngestionLimits(max_total_pixel_bytes=200_000)),
        )


def test_source_file_immutability_and_array_read_only(tmp_path: Path) -> None:
    """Verify source files are never modified and returned NumPy arrays are write-locked."""
    png_path = tmp_path / "immutable.png"
    make_asymmetric_rgb_image(12, 10).save(png_path, format="PNG", dpi=(300, 300))
    pdf_path = create_multipage_pdf(tmp_path / "immutable.pdf")

    png_before = _file_fingerprint(png_path)
    pdf_before = _file_fingerprint(pdf_path)

    png_page = load_page(png_path)
    pdf_doc = load_document(pdf_path)

    assert _file_fingerprint(png_path) == png_before
    assert _file_fingerprint(pdf_path) == pdf_before
    assert png_page.source_sha256 == png_before[0]
    assert pdf_doc.metadata.source_sha256 == pdf_before[0]

    assert png_page.image.flags.writeable is False
    assert pdf_doc.pages[0].image.flags.writeable is False
    with pytest.raises(ValueError):
        png_page.image[0, 0, 0] = 0
    with pytest.raises(ValueError):
        pdf_doc.pages[0].image[0, 0, 0] = 0


def test_repeated_load_determinism_and_no_preprocessing_or_ocr(tmp_path: Path) -> None:
    """Verify repeated loads are deterministic and zero preprocessing or OCR occurs."""
    # Salt-and-pepper colored pixels must pass through PNG/BMP/TIFF completely unaltered
    rng = np.random.default_rng(12345)
    noisy_arr = rng.integers(0, 256, size=(14, 18, 3), dtype=np.uint8)
    png_path = tmp_path / "noisy.png"
    Image.fromarray(noisy_arr, mode="RGB").save(png_path, format="PNG", dpi=(300, 300))

    p1 = load_page(png_path)
    p2 = load_page(png_path)
    assert np.array_equal(p1.image, noisy_arr)
    assert np.array_equal(p1.image, p2.image)
    assert p1.to_metadata_dict() == p2.to_metadata_dict()

    pdf_path = create_multipage_pdf(tmp_path / "det.pdf")
    d1 = load_document(pdf_path)
    d2 = load_document(pdf_path)
    assert len(d1.pages) == len(d2.pages)
    for page_a, page_b in zip(d1.pages, d2.pages):
        assert np.array_equal(page_a.image, page_b.image)
        assert page_a.to_metadata_dict() == page_b.to_metadata_dict()

    # Static check: no prohibited OCR engines or PyMuPDF OCR wrapper referenced in src/ingestion
    ingestion_dir = REPO_ROOT / "src" / "ingestion"
    prohibited_tokens = ("get_textpage_ocr", "pytesseract", "easyocr", "paddleocr", "kraken")
    for py_file in ingestion_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8").lower()
        for token in prohibited_tokens:
            assert token not in text, f"Prohibited token {token!r} found in {py_file.name}"


def test_cli_smoke_script_self_test_real_files_and_privacy(tmp_path: Path) -> None:
    """Verify scripts/ingest_smoke.py CLI on --self-test, explicit files, errors, and privacy."""
    proc = subprocess.run(
        [sys.executable, "scripts/ingest_smoke.py", "--self-test", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["self_test"] is True
    assert len(payload["documents"]) == 2
    assert payload["documents"][0]["metadata"]["source_format"] == "PNG"
    assert payload["documents"][1]["metadata"]["source_format"] == "PDF"
    assert payload["documents"][1]["metadata"]["total_page_count"] == 2

    # Privacy check on CLI output
    home_str = str(Path.home())
    user_str = getpass.getuser()
    host_str = platform.node()
    for sensitive in (home_str, user_str, host_str):
        if sensitive:
            assert sensitive.lower() not in proc.stdout.lower()
            assert sensitive.lower() not in proc.stderr.lower()

    # Explicit multi-page PDF path with custom DPI and --page flag
    pdf_path = create_multipage_pdf(tmp_path / "cli_sample.pdf")
    proc_pdf = subprocess.run(
        [sys.executable, "scripts/ingest_smoke.py", str(pdf_path), "--dpi", "150", "--page", "0", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_pdf.returncode == 0, f"stderr: {proc_pdf.stderr}"
    pdf_json = json.loads(proc_pdf.stdout)
    assert len(pdf_json["pages"]) == 1
    assert pdf_json["pages"][0]["width"] == 150
    assert pdf_json["pages"][0]["height"] == 300

    # Unsupported extension returns exit code 2 with understandable error
    bad_file = tmp_path / "unsupported.webp"
    bad_file.write_bytes(b"not_supported")
    proc_bad = subprocess.run(
        [sys.executable, "scripts/ingest_smoke.py", str(bad_file)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 2
    assert "UnsupportedFormatError" in proc_bad.stderr
