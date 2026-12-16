# MIRAS OCR

An educational, research-oriented, multilingual **OCR / HTR** system built **from scratch** (no ready-made OCR/HTR engines or pretrained OCR weights such as Tesseract, EasyOCR, PaddleOCR, or pretrained TrOCR).

> **Project Status:** **Phases P00–P14** are complete! All core pipelines—image/PDF ingestion (`P01`), from-scratch preprocessing (`P02`), layout segmentation (`P03`), governance & annotation (`P04`), custom CRNN+BiLSTM+CTC (`P05–P11`), multi-script SQLite FTS5 search & export (`P12`), localhost REST API & 4-tab Web UI (`P13`), and final system verification & benchmarking (`P14`)—are implemented and verified. Synthetic GPU and rendered open-corpus benchmarks are measured on RTX 4060 Laptop GPU; **real archival Ottoman & Arabic HTR acceptance remains blocked** pending licensed archival handwritten manuscripts and paleographic reviewer sign-off, and **`quran_mushaf_future` remains specialist-locked**.

---

## Core Architectural Principles

- **From-Scratch Recognition Engine:** Custom PyTorch CRNN (`CNN` + `BiLSTM` + `CTC`) initialized from random weights with fixed seeds, plus from-scratch NumPy/Python image preprocessing and layout segmentation algorithms.
- **Strict OCR vs. HTR Separation:** Printed-text recognition (`OCR`) and handwritten-text recognition (`HTR`) are modeled, split, and evaluated separately—printed weights are never assumed to solve handwriting.
- **Diplomatic `text_raw` Immutability:** Verbatim transcriptions (`text_raw`) are stored in logical Unicode reading order and never overwritten. Derived `text_normalized`, `text_search_strict`, and `text_search_broad` tiers live in separate fields, while `update_line_transcription` preserves `initial_ocr_text_raw`.
- **RTL Logical Unicode Order:** Arabic-derived scripts (`ar`, `ota`) keep upright page/line image orientation (never flipped horizontally); sequence reversal happens solely on CNN feature widths inside the CRNN.
- **Paleographic & Linguistic Boundaries:** Ottoman *Rik'a* (`ottoman_rika`) and Arabic *Ruq'ah* (`ar_ruqah`) are never merged; ambiguous dotless historical *rasm* `ٮ` (`U+066E`) is never guessed; and Latin transliteration/translation is excluded from automatic OCR/HTR indexing.
- **Source & Privacy Governance Gates:** `SOURCE_REGISTRY_TEMPLATE.csv` enforces license eligibility before training or indexing (`review_required` / `restricted` require explicit local-inspection opt-in), and non-`public_open` outputs are automatically redacted (`[REDACTED_NON_PUBLIC_SOURCE]`).

---

## Supported Recognition Profiles

Defined in [project_profiles.yaml](project_profiles.yaml):

| Profile ID | Language / Script | Direction | Task / Modality | Diplomatic & Normalization Policies | Current Status |
|---|---|---|---|---|---|
| `tr_latin_print` | `tr` / `Latn` | LTR | `OCR` / `printed` | `tr_latin_diplomatic_v1` / `tr_latin_norm_v1` | Implemented; validated on 12-doc synthetic GPU baseline + P12 search/export |
| `ottoman_print` | `ota` / `Arab` | RTL | `OCR` / `printed` | `ottoman_diplomatic_v1` / `ottoman_norm_v1` | Implemented; validated on 20-doc synthetic *matbu* GPU baseline + P12 search/export |
| `ottoman_handwritten` | `ota` / `Arab` | RTL | `HTR` / `handwritten` | `ottoman_htr_diplomatic_v1` / `ottoman_norm_v1` | Pipeline validated on 12-writer synthetic GPU ablation; **real archival acceptance blocked** pending manuscripts & reviewer sign-off |
| `ar_modern_print` | `ar` / `Arab` | RTL | `OCR` / `printed` | `ar_diplomatic_v1` / `ar_standard_norm_v1` | Implemented; validated on 20-doc synthetic HarfBuzz GPU baseline + P12 search/export |
| `ar_historical_print` | `ar` / `Arab` | RTL | `OCR` / `printed` | `ar_historical_diplomatic_v1` / `ar_historical_norm_v1` | Implemented; validated on 20-doc synthetic historical GPU baseline + P12 search/export |
| `ar_handwritten` | `ar` / `Arab` | RTL | `HTR` / `handwritten` | `ar_htr_diplomatic_v1` / `ar_historical_norm_v1` | Pipeline validated on 15-writer multi-tradition synthetic GPU ablation; **real archival acceptance blocked** pending licensed manuscripts & sign-off |
| `quran_mushaf_future` | `ar` / `Arab` | RTL | `OCR` / `printed` | `quran_specialist_pending` | **Specialist-locked** (`eligible_for_general_training=false`); blocked from general training and indexing |

---

## Phase Roadmap & Implementation Status (P00–P14)

| Phase | Scope | Primary Package(s) | Status |
|---|---|---|---|
| **P00** | Environment setup, CUDA verification, privacy redaction, `.gitignore` | `scripts/check_environment.py` | Implemented |
| **P01** | Image & PDF ingestion, rasterization, native-text detection, SHA-256 | `src/ingestion/` | Implemented |
| **P02** | From-scratch image preprocessing (grayscale, filters, Otsu/adaptive, morphology, deskew) | `src/image_processing/` | Implemented |
| **P03** | Layout analysis, diacritic-safe line segmentation, streams, reading-order graph | `src/layout_analysis/` | Implemented |
| **P04** | Source registry, leakage-safe splitting, local annotation server & audit trail | `src/datasets/`, `src/annotation/` | Implemented |
| **P05** | Custom CRNN + BiLSTM + CTC architecture, RTL width reversal, versioned charsets | `src/model/` | Implemented |
| **P06** | `tr_latin_print` baseline training, inference, CER/WER metrics, error analysis | `src/training/`, `src/recognition/`, `src/evaluation/` | Implemented |
| **P07** | `ar_modern_print` Arabic Unicode inspection, HarfBuzz RTL display, evaluation | `src/unicode_text/` | Implemented |
| **P08** | `ar_historical_print` diplomatic policy, 6-axis stratification, P07-vs-P08 comparison | `src/datasets/`, `src/evaluation/` | Implemented |
| **P09** | `ottoman_print` *matbu* OCR (`ottoman_arabic_print_v1.1.0`), specialist confusion audit | `src/datasets/`, `src/evaluation/` | Implemented |
| **P10** | `ottoman_handwritten` HTR style-scope gate, writer-disjoint splits, aug v2, redaction | `src/datasets/`, `src/evaluation/`, `src/training/` | Implemented (synthetic-validated) |
| **P11** | `ar_handwritten` HTR tradition separation, disputed-GT review gallery, non-transfer audit | `src/datasets/`, `src/evaluation/` | Implemented (synthetic-validated) |
| **P12** | Multi-script 4-tier normalization, local SQLite FTS5 index, governance & JSON/TXT/CSV/HTML exports | `src/search/`, `src/export/` | Implemented |
| **P13** | Local web interface (`interface/`) & end-to-end API integration (`src/api/`) | `interface/`, `src/api/` | Implemented |
| **P14** | System verification, CPU/CUDA profiling, benchmark synthesis & academic report | `src/evaluation/`, `docs/`, `scripts/` | Implemented |

---

## Measured Benchmark Highlights (P14 Verification, Synthetic/Rendered Validation Only)

Measured on Windows 11 (`Python 3.13.16`, `torch 2.14.1+cu130`, `NVIDIA GeForce RTX 4060 Laptop GPU`, `8187.5 MiB` VRAM); see [docs/p14_final_technical_report.md](docs/p14_final_technical_report.md) for full caveats, ablation runs, and stage breakdowns:

| Profile | Baseline Held-Out Test micro CER (Scope) | V2 Rendered Open-Corpus Test CER | Line Latency CPU / CUDA (ms, b=1) | CUDA Batch-16 Throughput (lines/s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| `tr_latin_print` | `0.3465` (32 synthetic lines) | `0.0301` (`v2.1`, 3,305 lines) | `33.79 / 18.11` | `299.93` | `303.80` |
| `ar_modern_print` | `0.1217` (81 synthetic lines) | — | `35.50 / 17.23` | `348.95` | `302.54` |
| `ar_historical_print` | `0.1523` (81 synthetic lines) | — | `47.75 / 18.17` | `310.84` | `302.57` |
| `ottoman_print` | `0.0802` (81 synthetic lines) | `0.0134` (`v2`, 3,123 lines) | `38.05 / 17.07` | `312.92` | `302.66` |
| `ottoman_handwritten` | `0.0233` (80 synthetic pseudo-HTR) | — | `32.48 / 15.72` | `298.65` | `302.67` |
| `ar_handwritten` | `0.0863` (128 synthetic pseudo-HTR) | — | `31.50 / 16.22` | `316.71` | `302.54` |

---

## Repository Structure

```text
c:\OCR\
├── configs/                  # Augmentation, charset, layout, model, preprocessing, training & JSON schemas
├── docs/                     # Phase P00–P12 beginner guides, style scopes, and transcription guidelines
├── scripts/                  # CLI entry points and --self-test runners for P00–P12
├── src/
│   ├── annotation/           # Diplomatic transcription policy, local annotation web server & storage
│   ├── datasets/             # Profile registry, source registry, splits, HTR/historical audits, synthetic corpora
│   ├── evaluation/           # CER/WER alignment, stratified analysis, error galleries & privacy redaction
│   ├── export/               # P12 schema validators and JSON / TXT / CSV / JSONL / HTML exporters
│   ├── image_processing/     # From-scratch NumPy grayscale, histogram, filters, thresholding, morphology, deskew
│   ├── ingestion/            # Image/PDF validation, EXIF handling, rasterization, SHA-256 provenance
│   ├── layout_analysis/      # Connected components, projections, diacritic-safe line crops, reading order
│   ├── model/                # Custom CRNN backbone, BiLSTM, CTC loss/decoder, charsets, checkpoints
│   ├── recognition/          # Line-level & page-level OCR inference preserving text_raw
│   ├── search/               # P12 4-tier multi-script normalization, governance gates, SQLite FTS5 engine
│   ├── training/             # Reproducible training loop, diagnostics, OOM handling
│   └── unicode_text/         # Arabic/Ottoman code-point audit, joining positions, HarfBuzz RTL rendering
├── tests/
│   ├── unit/                 # P00–P12 unit tests
│   ├── rtl_unicode/          # RTL logical order, mixed Bidi, HarfBuzz & combining-mark tests
│   └── integration/          # End-to-end P03–P12 pipeline integration tests
├── MIRAS_OCR_MASTER_PLAN.md  # Full technical specification
├── project_profiles.yaml     # Machine-readable recognition profile definitions
├── SOURCE_REGISTRY_TEMPLATE.csv # Source license, style, and access-control inventory
└── requirements.txt          # Single pinned dependency manifest (Python 3.13 + PyTorch cu130 + PyMuPDF)
```

---

## Quickstart Setup & Phase P12 Usage (Windows PowerShell in `c:\OCR`)

### 1. Environment Setup

```powershell
# Create and activate virtual environment (Python 3.13.x 64-bit)
py -3.13 -m venv .venv

# Install pinned dependencies (PyTorch CUDA 13.0 + NumPy + Pillow + PyMuPDF + pytest)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Verify CUDA + PyTorch + privacy-safe environment diagnostics
.\.venv\Scripts\python.exe scripts\check_environment.py --require-cuda
```

*(CPU-only fallback instructions are documented inside [requirements.txt](requirements.txt) and [docs/environment_setup.md](docs/environment_setup.md).)*

### 2. Indexing, Multi-Script Search & Export (Phase P12)

```powershell
# Index an approved P06 page recognition JSON into a local SQLite FTS5 index
.\.venv\Scripts\python.exe scripts\index_ocr_outputs.py --db data\indices\miras.sqlite --input outputs\p09_ottoman_print_experiment\reports\sample_page_prediction.json --source-id src_synth_ota_print_demo_001

# Search using opt-in broad Ottoman/Arabic normalization and export an HTML hit inspector
.\.venv\Scripts\python.exe scripts\search_ocr_index.py --db data\indices\miras.sqlite --query "مدرسه" --tier broad --output-html outputs\p12_search_hits.html

# Export an indexed document to JSON, diplomatic/normalized TXT, CSV, JSONL, and HTML
.\.venv\Scripts\python.exe scripts\export_ocr_results.py --db data\indices\miras.sqlite --document-id doc_ota_print_synth_018_p01 --output-dir outputs\p12_exports --formats all
```

---

## Key Documents

- [AGENTS.md](AGENTS.md) — Engineering rules, from-scratch policy, and mandatory phase workflow
- [MIRAS_OCR_MASTER_PLAN.md](MIRAS_OCR_MASTER_PLAN.md) — Full technical specification and 15-phase roadmap
- [docs/environment_setup.md](docs/environment_setup.md) — Hardware/software assessment, Windows PowerShell setup, and beginner explanations
- [docs/p01_ingestion.md](docs/p01_ingestion.md) — Phase P01 image/PDF ingestion architecture, data contracts, limits, and beginner guide
- [docs/p02_preprocessing.md](docs/p02_preprocessing.md) — Phase P02 from-scratch preprocessing algorithms, pipeline order rules, and beginner guide
- [docs/p03_layout_segmentation.md](docs/p03_layout_segmentation.md) — Phase P03 layout analysis, diacritic-safe line segmentation, reading order, and beginner guide
- [docs/p04_data_governance_and_annotation.md](docs/p04_data_governance_and_annotation.md) — Phase P04 source registry, local annotation tool, leakage-safe splitting, and augmentation policy
- [docs/p05_crnn_architecture.md](docs/p05_crnn_architecture.md) — Phase P05 custom CRNN + BiLSTM + CTC architecture, RTL ordering, vocabularies, and beginner guide
- [docs/p06_tr_latin_ocr_baseline.md](docs/p06_tr_latin_ocr_baseline.md) — Phase P06 `tr_latin_print` training, validation/test isolation, CER/WER math, error analysis, and beginner guide
- [docs/p07_ar_modern_print_ocr.md](docs/p07_ar_modern_print_ocr.md) — Phase P07 `ar_modern_print` Arabic Unicode, contextual joining, *harakat*, RTL/Bidi display, GPU baseline, and Arabic error analysis guide
- [docs/p08_ar_historical_print_ocr.md](docs/p08_ar_historical_print_ocr.md) — Phase P08 `ar_historical_print` historical Arabic diplomacy, provenance metadata, 6-axis stratified evaluation, policy error gallery, controlled P07-vs-P08 comparison, and real-corpus blocker report
- [docs/p09_ottoman_print_ocr.md](docs/p09_ottoman_print_ocr.md) — Phase P09 `ottoman_print` Ottoman *matbu* OCR profile, OCR vs. transcription vs. transliteration vs. modernization guide, specialist confusion audit, and controlled P09-vs-P07/P08 comparison
- [docs/p10_ottoman_htr.md](docs/p10_ottoman_htr.md) — Phase P10 `ottoman_handwritten` Ottoman Turkish HTR workflow, writer-disjoint splitting, augmentation v2, training diagnostics, stratified evaluation, privacy redaction, and synthetic GPU ablation summary (real-data acceptance blocked pending manuscripts & reviewer sign-off)
- [docs/p10_ottoman_htr_style_scope.md](docs/p10_ottoman_htr_style_scope.md) — Phase P10 Ottoman HTR style scope register, *Rik'a* vs. Arabic *Ruq'ah* terminology separation, and `pending_reviewer` decision record
- [docs/p11_ar_handwritten_htr.md](docs/p11_ar_handwritten_htr.md) — Phase P11 `ar_handwritten` Arabic HTR workflow, multi-style/tradition separation, disputed ground-truth review, synthetic GPU ablation summary, and printed-vs-HTR non-transfer comparison (real-data acceptance blocked pending licensed manuscripts & reviewer sign-off)
- [docs/p11_ar_handwritten_style_scope.md](docs/p11_ar_handwritten_style_scope.md) — Phase P11 Arabic HTR style & tradition register (`ar_naskh`, `ar_ruqah`, `ar_maghrebi`, `ar_thuluth`, `ar_kufic`), single-sample inference guard, and support thresholds
- [docs/p12_search_indexing_and_export.md](docs/p12_search_indexing_and_export.md) — Phase P12 diplomatic vs. search normalization, local SQLite FTS5 indexing, privacy redaction, and JSON/TXT/CSV/JSONL/HTML export guide
- [docs/p13_web_ui_and_integration.md](docs/p13_web_ui_and_integration.md) — Phase P13 localhost web UI (`interface/`), API service (`src/api/`), profile/checkpoint honesty badges, security/retention policy, and end-to-end user guide
- [docs/p14_final_technical_report.md](docs/p14_final_technical_report.md) — Phase P14 final academic/technical report, ablation synthesis, CPU/CUDA benchmarks, and real-corpus blockers
- [docs/demo_walkthrough.md](docs/demo_walkthrough.md) — Step-by-step live demo walkthrough for the Web UI (`http://127.0.0.1:8780/`) and CLI pipelines
- [docs/transcription_guidelines.md](docs/transcription_guidelines.md) — Diplomatic transcription rules, Unicode preservation, `SPECIAL_TOKENS_V1` (including `[[INSERTION:<text>]]`), P08 historical Arabic addendum, P09 Ottoman *matbu* addendum (`ottoman_diplomatic_v1`), P10 Ottoman HTR addendum (`ottoman_htr_diplomatic_v1`), and P11 Arabic HTR addendum (`ar_htr_diplomatic_v1` & disputed-GT adjudication)
- [project_profiles.yaml](project_profiles.yaml) & [SOURCE_REGISTRY_TEMPLATE.csv](SOURCE_REGISTRY_TEMPLATE.csv) — Profile definitions and source/license registry template
- [requirements.txt](requirements.txt) — Single-source pinned dependency manifest (`Python 3.13` + `PyTorch cu130` + `PyMuPDF`)

---

## Quick Verification (PowerShell in `c:\OCR`)

```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py --require-cuda
.\.venv\Scripts\python.exe scripts\ingest_smoke.py --self-test
.\.venv\Scripts\python.exe scripts\preprocess_visualize.py --self-test
.\.venv\Scripts\python.exe scripts\preprocess_visualize.py --synthetic-suite --output-dir outputs\p02_visuals
.\.venv\Scripts\python.exe scripts\segment_layout.py --self-test
.\.venv\Scripts\python.exe scripts\segment_layout.py --synthetic-suite --output-dir outputs\p03_layout
.\.venv\Scripts\python.exe scripts\validate_source_registry.py --self-test
.\.venv\Scripts\python.exe scripts\validate_source_registry.py --registry SOURCE_REGISTRY_TEMPLATE.csv
.\.venv\Scripts\python.exe scripts\run_annotation_tool.py --self-test
.\.venv\Scripts\python.exe scripts\build_dataset_splits.py --self-test
.\.venv\Scripts\python.exe scripts\smoke_crnn_model.py --self-test
.\.venv\Scripts\python.exe scripts\prepare_tr_synthetic_experiment.py --self-test
.\.venv\Scripts\python.exe scripts\prepare_ar_synthetic_experiment.py --self-test
.\.venv\Scripts\python.exe scripts\prepare_ar_historical_synthetic_experiment.py --self-test
.\.venv\Scripts\python.exe scripts\prepare_ottoman_synthetic_experiment.py --self-test
.\.venv\Scripts\python.exe scripts\prepare_ottoman_htr_synthetic_experiment.py --self-test
.\.venv\Scripts\python.exe scripts\prepare_ar_htr_synthetic_experiment.py --self-test
.\.venv\Scripts\python.exe scripts\build_writer_aware_htr_splits.py --self-test
.\.venv\Scripts\python.exe scripts\analyze_htr_training_run.py --self-test
.\.venv\Scripts\python.exe scripts\validate_dataset_manifest.py --self-test
.\.venv\Scripts\python.exe scripts\train_line_ocr.py --self-test
.\.venv\Scripts\python.exe scripts\predict_line_ocr.py --self-test
.\.venv\Scripts\python.exe scripts\evaluate_line_ocr.py --self-test
.\.venv\Scripts\python.exe scripts\compare_historical_vs_modern_arabic.py --self-test
.\.venv\Scripts\python.exe scripts\compare_ottoman_vs_arabic_profiles.py --self-test
.\.venv\Scripts\python.exe scripts\compare_arabic_htr_vs_printed_ocr.py --self-test
.\.venv\Scripts\python.exe scripts\index_ocr_outputs.py --self-test
.\.venv\Scripts\python.exe scripts\search_ocr_index.py --self-test
.\.venv\Scripts\python.exe scripts\export_ocr_results.py --self-test
.\.venv\Scripts\python.exe scripts\run_miras_app.py --self-test
.\.venv\Scripts\python.exe scripts\run_p14_system_benchmark.py --self-test
.\.venv\Scripts\python.exe -m pytest -v
```
