# MIRAS OCR – Live Demo Walkthrough (CLI + Local Web UI)

This walkthrough demonstrates an end-to-end MIRAS OCR session across **LTR Turkish (`tr_latin_print`)** and **RTL Ottoman/Arabic (`ottoman_print` / `ar_modern_print`)** using both the local Web UI (`http://127.0.0.1:8780/`) and the Phase P12/P14 CLI tools.

---

## Prerequisites (Windows PowerShell in `c:\OCR`)

Verify the CUDA/Python environment before starting:

```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py --require-cuda
```

*(If running without an NVIDIA GPU, omit `--require-cuda` and pass `--device cpu` below.)*

---

## Part 1: Local Web UI Walkthrough (`http://127.0.0.1:8780/`)

### Step 1 — Launch the Local Workstation

```powershell
.\.venv\Scripts\python.exe scripts\run_miras_app.py --host 127.0.0.1 --port 8780
```

Open `http://127.0.0.1:8780/` in a local browser. The startup health indicator (`GET /api/health`) displays the active compute device (`cuda` or `cpu`), workspace path (`outputs/p13_web_workspace`), and indexed counts.

> **Important:** The UI explicitly marks loaded checkpoints as `synthetic_pipeline_validation`, marks uncalibrated CTC probabilities honestly, and keeps `quran_mushaf_future` locked (`HTTP 403`).

### Step 2 — Upload a Document & Select Profile (Tab 1: Upload / Workspace)

1. Choose an approved source (`src_synth_tr_demo_001` for Turkish LTR or `src_synth_ota_print_demo_001` for Ottoman RTL) or register a local-inspection source (`POST /api/sources`).
2. Select the matching profile (`tr_latin_print` or `ottoman_print` / `ar_modern_print`).
3. Upload a PNG/JPG/TIFF/PDF page (`POST /api/documents/upload`). The backend preserves the exact binary bytes (`source_original.<ext>`) with SHA-256 verification.

### Step 3 — Inspect Preprocessing & Layout Segmentation (Tab 2: Inspect / Segment)

1. Run **Preprocess Preview** (`no_preprocessing` default vs. `tr_latin_print_default` or `arabic_ottoman_conservative`) to compare original vs. derived grayscale/deskewed renders without touching the original file.
2. Click **Segment Layout** (`POST /api/documents/{doc_id}/pages/{page_id}/segment`) to inspect detected bounding boxes/polygons, stream labels (`primary`, `footnote`, `marginalia`), and `requires_manual_review` flags.

### Step 4 — Recognize, Review & Edit Diplomatically (Tab 3: Recognize / Edit)

1. Click **Run Page Recognition** (`POST /api/documents/{doc_id}/pages/{page_id}/recognize`). A serialized background job processes line crops with the profile-bound CRNN and auto-indexes the results into SQLite FTS5.
2. Observe RTL text displayed inside `dir="rtl"` containers in logical Unicode order (`0..N-1`) without mirroring.
3. Click any line, edit `text_raw` inline (for example fixing a punctuation mark or diacritic), and click **Save Correction** (`PUT /api/documents/{doc_id}/pages/{page_id}/lines/{line_id}`).
4. Expand **Correction History** (`.../history`) to verify that `initial_ocr_text_raw` remains preserved alongside the new `review_status="corrected"` revision.

### Step 5 — Multi-Script Search & Structured Export (Tab 4: Search / Export)

1. Search Turkish using `strict` tier (`"ilim"` matches `"İlim"`, never `"ILIM"`) or Ottoman/Arabic using `broad` tier (`"مدرسه"` or `"مكتب"` matches `"مکتبِ"` while keeping `ة != ه` and `ٮ` unguessed). Notice HarfBuzz-safe yellow highlighting (`background-color` only).
2. Export the document in `JSON` (`p12_document_ocr_bundle_v1`), diplomatic/normalized `TXT`, `CSV`, `JSONL`, or standalone side-by-side `HTML` (`GET /api/documents/{doc_id}/export?format=...`). Non-`public_open` documents are automatically redacted (`[REDACTED_NON_PUBLIC_SOURCE]`).

---

## Part 2: Reproducible CLI Walkthrough (PowerShell in `c:\OCR`)

```powershell
# 1. Index a recognized Ottoman matbu page into a local SQLite FTS5 database
.\.venv\Scripts\python.exe scripts\index_ocr_outputs.py `
  --db data\indices\demo_miras.sqlite `
  --input outputs\p09_ottoman_print_experiment\reports\sample_page_prediction.json `
  --source-id src_synth_ota_print_demo_001

# 2. Run a broad multi-script search and export an inspectable HTML hit report
.\.venv\Scripts\python.exe scripts\search_ocr_index.py `
  --db data\indices\demo_miras.sqlite `
  --query "خزينه" `
  --tier broad `
  --output-html outputs\p14_demo_search_hits.html

# 3. Export the indexed document across all P12 formats (JSON, TXT, CSV, JSONL, HTML)
.\.venv\Scripts\python.exe scripts\export_ocr_results.py `
  --db data\indices\demo_miras.sqlite `
  --document-id doc_ota_print_synth_018_p01 `
  --output-dir outputs\p14_demo_exports `
  --formats all

# 4. Run the Phase P14 system benchmark & verification suite
.\.venv\Scripts\python.exe scripts\run_p14_system_benchmark.py --self-test
```
