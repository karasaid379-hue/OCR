# MIRAS OCR – Phase P01: Image and PDF Ingestion Guide

This document explains how **Phase P01 (Image and PDF Ingestion)** works, defines the internal page contract (`IngestedPage`), documents safety limits, and introduces the core image/PDF concepts needed before **Phase P02 (Image Preprocessing)**.

---

## 1. Beginner Guide: Core Concepts

### 1.1. Pixels and Digital Images
A digital raster image is a 2D grid of **pixels** (*picture elements*). If a scanned page is `2480` pixels wide and `3508` pixels tall, it has `3508` rows (height `H`) and `2480` columns (width `W`).
In MIRAS OCR, ingested pages use 8-bit unsigned integers (`np.uint8`), meaning each value is an integer from `0` (black) to `255` (white / maximum intensity).

### 1.2. Channels, Color Modes, and Why `RGB` vs. `BGR` Matters
- **`GRAY` (1 channel):** One brightness number per pixel (`[0, 255]`). Array shape: `(H, W)`.
- **`RGB` (3 channels):** Three numbers `(Red, Green, Blue)` per pixel in that exact order. Array shape: `(H, W, 3)`.
- **`RGBA` (4 channels):** Adds `Alpha` (`[0, 255]`), where `0` is fully transparent and `255` is fully opaque. Array shape: `(H, W, 4)`.

> **Why MIRAS OCR enforces `RGB` / `RGBA` / `GRAY`:**
> Pillow, PyMuPDF, and Matplotlib use **`RGB`**, whereas OpenCV's `cv2.imread` historically uses **`BGR`**. Mixing `BGR` into an `RGB` pipeline swaps red ink/seals into blue and corrupts grayscale luminance weights (`0.299 R` vs `0.114 B`). P01 enforces `RGB` / `RGBA` / `GRAY` and explicitly records `channel_order` on every page.

> **Why P01 does not convert `RGB` or `RGBA` to grayscale:**
> Luminance grayscale conversion (`0.299 R + 0.587 G + 0.114 B`) is an image-processing algorithm we will implement from scratch in **Phase P02**. Keeping P01 strictly separate guarantees raw pixels are never altered prematurely. Under the default `AlphaPolicy.PRESERVE`, `RGBA` images keep all 4 channels untouched and emit a warning; under `AlphaPolicy.REJECT`, `RGBA` fails explicitly.

### 1.3. NumPy Arrays and Memory Consumption
Human geometry writes `(width, height)`, whereas matrices and NumPy index **`(row, column)` = `(height, width)`**:
- `GRAY`: `(H, W)`, `uint8`
- `RGB`: `(H, W, 3)`, `uint8`
- `RGBA`: `(H, W, 4)`, `uint8`

Uncompressed RAM usage is:
$$\text{Memory (bytes)} = H \times W \times C \times 1\text{ byte}$$
An A4 RGB scan at `300 DPI` (`2480 × 3508 × 3`) uses `~26.1 MB` of uncompressed RAM even if its compressed `.jpg` on disk is under `1 MB`. Loading 500 pages into memory at once would exceed `13 GB` RAM—exceeding free RAM on a 16 GB laptop—which is why P01 enforces explicit caps and offers `iter_document_pages()` for page-by-page streaming.

### 1.4. DPI, Rasterization, and Why PDFs Must Become Images Before OCR
A **PDF** is not a grid of pixels; it is a page-description container holding vector drawing commands, fonts, coordinates in typographic **points** (`1 inch = 72 points`), and/or embedded compressed images.

Our Phase P02 image filters (median blur, Otsu threshold, deskew), Phase P03 layout/line segmentation, and Phase P05 Convolutional Neural Network (`CRNN`) operate mathematically on regular **2D pixel arrays**. Therefore, PDF pages must be **rasterized** onto a pixel grid at an explicit **DPI (Dots / Pixels Per Inch)**:
$$W_{\text{px}} = \left\lceil W_{\text{pt}} \times \frac{\text{DPI}}{72} \right\rceil, \qquad H_{\text{px}} = \left\lceil H_{\text{pt}} \times \frac{\text{DPI}}{72} \right\rceil$$

- At `72 DPI` (`1 px/pt`), small Arabic/Ottoman dots (*nuqta*) and diacritics (*harakat*) collapse into 1 blurry pixel.
- At **`300 DPI`** (`~4.17 px/pt`, our documented default), strokes, dots, and diacritics remain clearly separated.
- P01 also records `pdf_source_mode` (`native_text`, `scanned_image`, `mixed`, or `empty_or_vector`) as metadata without performing OCR.

### 1.5. Orientation Policy vs. RTL Text Integrity
Cameras and scanners sometimes store pixels sideways alongside an **EXIF Orientation tag** (`0x0112`), and PDFs can define a `/Rotate` angle (`0°`, `90°`, `180°`, `270°`).
- Under `OrientationPolicy.APPLY_EXIF` (default), P01 applies EXIF rotations/transposes and records the transform in `OrientationInfo`.
- Under `OrientationPolicy.IGNORE_EXIF`, raw pixel layout is kept untouched and a warning is emitted if a non-default EXIF tag exists.
- **RTL rule (`AGENTS.md`):** We never horizontally flip an upright Arabic or Ottoman scan to look left-to-right. If a rare EXIF mirror tag (`2, 4, 5, 7`) is encountered, P01 emits an explicit warning so the operator can verify scan integrity.

---

## 2. Internal Page Representation (`IngestedPage`)

Every successful load returns an immutable `IngestedPage` (`src/ingestion/models.py`):

| Field | Type | Description |
|---|---|---|
| `image` | `np.ndarray` | Read-only (`writeable=False`), C-contiguous `np.uint8` pixel buffer |
| `width`, `height` | `int` | Pixel dimensions matching `image.shape[1]`, `image.shape[0]` |
| `color_mode` | `ColorMode` | `GRAY`, `RGB`, or `RGBA` |
| `channel_count` | `int` | `1`, `3`, or `4` |
| `channel_order` | `str` | `"GRAY"`, `"RGB"`, or `"RGBA"` (never `"BGR"`) |
| `source_file_name` | `str` | Privacy-sanitized basename (no directory paths) |
| `source_sha256` | `str` | Hex SHA-256 of the unmodified source file |
| `source_format` | `SourceFormat` | `PNG`, `JPEG`, `TIFF`, `BMP`, or `PDF` |
| `page_index`, `total_page_count` | `int` | 0-based page index and total pages in source |
| `dpi_info` | `DpiInfo` | Embedded or rasterization DPI, PDF point size, and `pdf_source_mode` |
| `orientation_info` | `OrientationInfo` | Policy, raw EXIF/PDF rotation, and applied transform |
| `warnings` | `tuple[str, ...]` | Non-fatal warnings (missing DPI, RGBA alpha, ignored/mirror EXIF) |

---

## 3. Configurable Resource Limits (`IngestionLimits`)

All defaults below can be overridden via `IngestionLimits(...)` inside `IngestionConfig`:

| Limit Field | Default | Purpose |
|---|---|---|
| `max_file_size_bytes` | `200 * 1024 * 1024` (`200 MiB`) | Rejects oversized input files before decoding |
| `max_page_count` | `500` | Caps pages per PDF or multi-page TIFF |
| `max_dimension_px` | `12_000` | Blocks extreme width/height headers without silent downsampling |
| `max_pixels_per_page` | `80_000_000` (`80 MP`) | Prevents single-page decompression bombs (~240 MB RGB max) |
| `max_total_pixel_bytes` | `512 * 1024 * 1024` (`512 MiB`) | Caps cumulative RAM in `load_document()` (use `iter_document_pages()` to stream larger documents) |
| `min_pdf_dpi` / `max_pdf_dpi` | `72` / `1200` | Bounds configurable PDF rasterization DPI (default `pdf_dpi=300`) |

---

## 4. Supported Formats & Structured Exceptions

- **Supported inputs:** `.png`, `.jpg`/`.jpeg`, `.tif`/`.tiff` (single and multi-page), `.bmp`, `.pdf`.
- **Rejected inputs:** Unsupported extensions (e.g., `.gif`, `.webp`, `.txt`), mislabeled container headers (e.g., GIF renamed `.png`), empty (`0`-byte) files, corrupt streams, encrypted PDFs, zero-sized images, unsupported color modes (`CMYK`, `P`, `1`, `I;16`), and out-of-range page indices raise typed subclasses of `IngestionError` (`src/ingestion/exceptions.py`).

---

## 5. Quick CLI & Test Commands (Windows PowerShell in `c:\OCR`)

```powershell
# Run the built-in self-test (synthesizes temporary PNG + multi-page PDF)
.\.venv\Scripts\python.exe scripts\ingest_smoke.py --self-test
.\.venv\Scripts\python.exe scripts\ingest_smoke.py --self-test --json

# Inspect a real file at custom PDF DPI (read-only; source file is never modified)
.\.venv\Scripts\python.exe scripts\ingest_smoke.py path\to\document.pdf --dpi 300 --page 0

# Run P00 and P01 unit tests
.\.venv\Scripts\python.exe -m pytest -v tests\unit\test_p00_environment.py tests\unit\test_p01_ingestion.py
```
