# MIRAS OCR – Phase P13: Web UI and End-to-End Application Integration

## 1. Overview & Purpose

Phase P13 connects all previously built and verified MIRAS OCR/HTR modules (**P00–P12**) into a single, local, auditable web application without adding external web-framework bloat or modifying the underlying CRNN recognition engine:

- **Backend API & State (`src/api/`)**: Python standard library `http.server.ThreadingHTTPServer` bound strictly to `127.0.0.1` or `localhost`, orchestrating:
  - **P01 (`src/ingestion/`)**: PNG, JPG, TIFF, BMP, and multi-page PDF validation, rasterization, native PDF text detection (`source_mode`), and SHA-256 provenance.
  - **P02 (`src/image_processing/`)**: From-scratch preprocessing recipe preview (`no_preprocessing` default + profile-safe candidates) with per-step timing audit.
  - **P03 (`src/layout_analysis/`)**: Layout & diacritic-safe line segmentation (`tr_latin_ltr_default` vs. `arabic_ottoman_rtl_conservative`), region/line polygons, reading-order streams (`primary`, `footnote`, `marginalia`), and `requires_manual_review` flags.
  - **P04 (`src/datasets/`, `src/annotation/`)**: Profile registry (`project_profiles.yaml`), workspace-local source governance, `SPECIAL_TOKENS_V1`, and `validate_raw_transcription`.
  - **P05–P11 (`src/model/`, `src/recognition/`)**: Profile-bound CRNN + BiLSTM + CTC inference (`LineRecognizer`) with lazy LRU caching and zero cross-profile checkpoint fallback.
  - **P12 (`src/search/`, `src/export/`)**: Local SQLite FTS5 indexing, `update_line_transcription` (preserving `initial_ocr_text_raw` + `line_correction_history`), multi-script strict/broad search with HarfBuzz-safe highlights, privacy redaction, and JSON/TXT/CSV/JSONL/HTML exporters.
- **Frontend (`interface/`)**: Dependency-free HTML5, CSS3, and vanilla JavaScript 4-tab workstation (`index.html`, `styles.css`, `app.js`).
- **Launcher (`scripts/run_miras_app.py`)**: CLI entry point with `--self-test`, `--host`, `--port` (default `8780`), `--workspace`, `--device`, and `--checkpoint`.

---

## 2. Quick Start (Windows PowerShell in `c:\OCR`)

1. **Run the headless end-to-end self-test**:
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_miras_app.py --self-test
   ```
   Expected output: `[PASS] Phase P13 web application HTTP self-test passed (...)`.

2. **Launch the interactive local web workstation**:
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_miras_app.py --host 127.0.0.1 --port 8780
   ```
   Open `http://127.0.0.1:8780/` in your browser. Press `Ctrl+C` in PowerShell to stop the server cleanly.

3. **Optional CLI flags**:
   - `--workspace outputs\p13_web_workspace` — Derived workspace location (must never be inside `data/raw/`).
   - `--device auto|cpu|cuda` — Inference device preference (`auto` selects CUDA when available).
   - `--checkpoint profile_id=path\to\best_checkpoint.pt` — Register and set a custom default checkpoint for a profile (repeatable).
   - `--no-auto-discover` — Disable scanning `outputs/*/runs/*/best_checkpoint.pt` and `models/checkpoints/*.pt`.

---

## 3. Architecture & Data Flow

```text
Browser (interface/index.html + styles.css + app.js)
        │  HTTP JSON / PNG / Multipart / Export (127.0.0.1:8780 only)
        ▼
src/api/server.py  (ThreadingHTTPServer, binary multipart parser, security headers)
        │
        ▼
src/api/workspace.py  (MirasAppService, RLock-guarded SQLite & workspace state)
   ├── src/api/registry.py   (Profiles, Checkpoint Discovery, LRU LineRecognizer Cache)
   ├── src/api/jobs.py       (1-worker ThreadPoolExecutor serialized OCR/HTR queue)
   └── P01–P12 Modules       (Ingestion -> Preprocessing -> Layout -> CRNN -> FTS5 -> Export)
```

### Workspace Directory Structure (Strictly Outside `data/raw/`)
- `<workspace>/uploads/<doc_id>/source_original.<ext>` — Bit-for-bit immutable uploaded bytes.
- `<workspace>/derived/<doc_id>/<page_id>/` — `original.png`, cached `prep_<recipe>.png` + JSON sidecars, `layout.json` (`p03_page_layout_v1`), `recognition.json` (`p06_page_recognition_v1`).
- `<workspace>/registry/workspace_sources.csv` — Workspace-local copy of `SOURCE_REGISTRY_TEMPLATE.csv` so newly registered local inspection sources never mutate repository templates.
- `<workspace>/index/miras_search.sqlite3` — Phase P12 SQLite FTS5 search & audit database.
- `<workspace>/state/documents.json` — Atomic JSON document/page state store.

---

## 4. Profile & Checkpoint Availability Matrix

| Profile ID | Language / Script | Direction | Task | Status Badge in UI | Notes |
|---|---|---|---|---|---|
| `tr_latin_print` | `tr` / `Latn` | LTR | OCR | `synthetic_pipeline_validation` | Auto-discovers `outputs/p06_tr_latin_experiment/...` (synthetic validation only) |
| `ar_modern_print` | `ar` / `Arab` | RTL | OCR | `synthetic_pipeline_validation` | Auto-discovers `outputs/p07_ar_modern_experiment/...` (synthetic validation only) |
| `ar_historical_print` | `ar` / `Arab` | RTL | OCR | `synthetic_pipeline_validation` | Auto-discovers `outputs/p08_ar_historical_experiment/...` (synthetic validation only) |
| `ottoman_print` | `ota` / `Arab` | RTL | OCR | `synthetic_pipeline_validation` | Auto-discovers `outputs/p09_ottoman_print_experiment/...` (synthetic validation only) |
| `ottoman_handwritten` | `ota` / `Arab` | RTL | HTR | `synthetic_pipeline_validation` | Auto-discovers `outputs/p10_ottoman_htr_experiment/...`, defaults to lowest `val_cer` run; real archival HTR pending paleographic sign-off |
| `ar_handwritten` | `ar` / `Arab` | RTL | HTR | `synthetic_pipeline_validation` | Auto-discovers `outputs/p11_ar_handwritten_experiment/...`, defaults to lowest `val_cer` run; real archival HTR pending licensed manuscripts |
| `quran_mushaf_future` | `ar` / `Arab` | RTL | OCR | `locked_specialist_future` | Explicitly locked (`HTTP 403`) until specialist Uthmani orthography policy & dataset are approved |

- **No Cross-Profile Fallback**: If a profile has no checkpoint loaded, recognition returns `HTTP 422` (`checkpoint_unavailable`) rather than substituting another profile's weights.
- **Uncalibrated Confidence**: Line confidence values are mean CTC probabilities and are labeled as uncalibrated assistive signals, never accuracy guarantees.

---

## 5. API Contract (`p13_api_v1`)

| Method & Endpoint | Description |
|---|---|
| `GET /`, `/styles.css`, `/app.js` | Serve static frontend assets from `interface/` |
| `GET /api/health` | Runtime device (`cuda`/`cpu`), index summary counts, upload/retention limits |
| `GET /api/profiles` | All 7 profiles, discovered checkpoints (lowest `val_cer` default), P02 recipes, P03 layout configs |
| `POST /api/checkpoints/register` | Validate (`weights_only=True`) and register a local `.pt` checkpoint (`409` on profile mismatch) |
| `GET /api/sources`, `POST /api/sources` | List sources or register a new local inspection source in workspace CSV |
| `GET /api/documents`, `POST /api/documents/upload` | List documents or upload PNG/JPG/TIFF/BMP/PDF via binary `multipart/form-data` or JSON `content_base64` (`201`, `400`, `403`, `413`) |
| `GET /api/documents/{doc_id}`, `DELETE /api/documents/{doc_id}` | Fetch metadata or remove document, derived files, and SQLite index entries |
| `GET /api/documents/{doc_id}/pages/{page_id}/image.png` | Original PNG or `?recipe=<name>` preprocessed PNG |
| `GET /api/documents/{doc_id}/pages/{page_id}/crop.png` | Zoomed line crop PNG (`?x_min=&y_min=&x_max=&y_max=`) |
| `POST /api/documents/{doc_id}/pages/{page_id}/preprocess` | Execute P02 preprocessing recipe and return step timings + preview URL |
| `POST /api/documents/{doc_id}/pages/{page_id}/segment` | Run P03 layout segmentation and persist `layout.json` |
| `GET /api/documents/{doc_id}/pages/{page_id}/layout` | Retrieve stored `p03_page_layout_v1` layout JSON |
| `POST /api/documents/{doc_id}/pages/{page_id}/recognize` | Enqueue full-page or single-line (`line_id`/`bbox`) CRNN job (`202` async; `?sync=true` returns `200`) |
| `GET /api/jobs`, `GET /api/jobs/{job_id}` | Poll background recognition job status and results |
| `GET /api/documents/{doc_id}/pages/{page_id}/lines` | List page lines with 4 text tiers, `initial_ocr_text_raw`, coordinates, and confidence |
| `PUT /api/documents/{doc_id}/pages/{page_id}/lines/{line_id}` | Save diplomatic edit via P12 `update_line_transcription` (preserves `initial_ocr_text_raw`) |
| `GET /api/documents/{doc_id}/pages/{page_id}/lines/{line_id}/history` | Retrieve immutable `line_correction_history` revisions |
| `GET /api/search`, `POST /api/search` | Multi-script P12 search (`strict`, `broad`, `normalized`, `raw`) + HarfBuzz-safe `highlighted_html` |
| `GET /api/documents/{doc_id}/export` | Export `json`, `txt` (`diplomatic`/`normalized`), `csv`, `jsonl`, or `html` with privacy redaction |

---

## 6. Security, Privacy & Upload Retention Policy

1. **Localhost-Only Binding**: `create_miras_http_server` refuses any host other than `127.0.0.1` or `localhost`.
2. **Source & Profile Governance**: Restricted sources (`license_status=restricted` or `permitted_uses=none`) and `quran_mushaf_future` return `HTTP 403`.
3. **Privacy Redaction**: Any source with `access_control_policy != 'public_open'` or `contains_personal_or_private_data=true` automatically redacts text and file paths to `[REDACTED_NON_PUBLIC_SOURCE]` in shared exports (`JSON`, `TXT`, `CSV`, `JSONL`, `HTML`) and search results.
4. **Upload Validation & Binary Integrity**:
   - Multipart uploads are parsed in pure binary mode so raw PNG/PDF SHA-256 digests match bit-for-bit.
   - Uploads are validated by file signature via P01 `inspect_document` (rejecting spoofed extensions, corrupt files, encrypted PDFs, and oversized payloads with `400`/`413`).
   - All server filenames are generated safely (`source_original.<ext>`); `..` and unsafe path segments are rejected with `400`/`404`.
   - Error JSON responses never expose stack traces or raw OS paths.
5. **Upload Retention & Cleanup**:
   - Uploaded documents and derived artifacts are retained in `<workspace>` (default retention window: `168` hours / 7 days).
   - Users can delete individual documents via `DELETE /api/documents/{doc_id}` (or the **Delete** button in Tab 1), or programmatically invoke `MirasAppService.cleanup_expired_uploads(max_age_hours=...)`.

---

## 7. Known Limitations

- All currently auto-discovered checkpoints in `outputs/p06_*` through `outputs/p11_*` are **synthetic validation checkpoints**; real archival manuscript accuracy requires licensed, specialist-reviewed real-world datasets.
- Very wide merged lines whose scaled width exceeds a model's `max_image_width` (`2048 px` at height `64 px`) are rejected without distortion (`disallow_width_clamping=True`) and must be split or cropped before recognition.
- Native-text PDFs display their embedded text preview in Tab 1 (`native_text_preview`) as non-OCR metadata; OCR/HTR recognition still operates on the rasterized page image lines.
