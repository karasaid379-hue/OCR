# MIRAS OCR

An educational, research-oriented, multilingual **OCR / HTR** system built **from scratch** (no ready-made OCR/HTR engines or pretrained OCR weights).

> **Project Status:** **Phase P00 (Environment)**, **Phase P01 (Image & PDF Ingestion, `src/ingestion/`)**, **Phase P02 (From-Scratch Image Preprocessing, `src/image_processing/`)**, **Phase P03 (Layout Analysis & Line Segmentation, `src/layout_analysis/`)**, **Phase P04 (Dataset Registry, Annotation Workflow & Data Governance, `src/datasets/` & `src/annotation/`)**, **Phase P05 (Custom CRNN + BiLSTM + CTC Model Architecture, `src/model/`)**, **Phase P06 (`tr_latin_print` Baseline Training, Inference & Evaluation Pipeline, `src/training/`, `src/recognition/`, `src/evaluation/`)**, **Phase P07 (`ar_modern_print` Modern Arabic Printed OCR, `src/unicode_text/`, RTL HarfBuzz display, and Arabic error analysis)**, **Phase P08 (`ar_historical_print` Historical Arabic Printed OCR profile, diplomatic policy `ar_historical_diplomatic_v1`, 6-axis stratified evaluation, policy error gallery, and controlled P07-vs-P08 comparison)**, **Phase P09 (`ottoman_print` Ottoman Turkish Printed/Matbu OCR profile, `ottoman_arabic_print_v1.1.0`, diplomatic policy `ottoman_diplomatic_v1`, specialist confusion/policy gallery, and controlled P09-vs-P07/P08 comparison)**, **Phase P10 (`ottoman_handwritten` Ottoman Turkish HTR workflow, style-scope governance, writer-aware splitting, handwriting augmentation v2, training diagnostics, stratified HTR evaluation, and privacy redaction)**, **Phase P11 (`ar_handwritten` Arabic Handwritten HTR profile, `ar_htr_diplomatic_v1`, style/tradition separation, single-sample inference guard, style-support matrix, writer-disjoint style-stratified splitting, disputed-GT review gallery, and P11-vs-P07/P08 printed non-transfer comparison)**, and **Phase P12 (Multi-Script Search, SQLite FTS5 Indexing & Structured Export Layer, `src/search/` & `src/export/`)** are implemented (validated on clearly labeled 12-doc Turkish, 20-doc modern Arabic, 20-doc historical Arabic, 20-doc Ottoman *matbu*, 12-writer Ottoman HTR, and 15-writer multi-tradition Arabic HTR synthetic GPU experiments; real archival Ottoman & Arabic HTR acceptance remains **blocked** pending licensed archival handwritten manuscripts and paleographic reviewer sign-off). Web UI & Application Integration (P13+) have not been started yet.

## Supported Profiles (Planned Architecture)

MIRAS OCR separates **printed-text OCR** from **handwritten-text HTR** and maintains independent metadata, character inventories, normalization policies, and model checkpoints per profile:

1. `tr_latin_print` — Modern Turkish printed text (Latin script, LTR)
2. `ottoman_print` — Ottoman Turkish printed text (Arabic-derived script, RTL)
3. `ottoman_handwritten` — Ottoman Turkish handwritten text (HTR, single defined style first, RTL)
4. `ar_modern_print` — Modern Arabic printed text (RTL)
5. `ar_historical_print` — Historical Arabic printed text (RTL)
6. `ar_handwritten` — Historical Arabic handwritten text (HTR, styles separated in metadata/experiments, RTL)
7. `quran_mushaf_future` — Future specialist Quran/Mushaf profile (outside initial MVP; locked from general training until dedicated specialist policy and validation are approved)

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
- [docs/transcription_guidelines.md](docs/transcription_guidelines.md) — Diplomatic transcription rules, Unicode preservation, `SPECIAL_TOKENS_V1` (including `[[INSERTION:<text>]]`), P08 historical Arabic addendum, P09 Ottoman *matbu* addendum (`ottoman_diplomatic_v1`), P10 Ottoman HTR addendum (`ottoman_htr_diplomatic_v1`), and P11 Arabic HTR addendum (`ar_htr_diplomatic_v1` & disputed-GT adjudication)
- [project_profiles.yaml](project_profiles.yaml) & [SOURCE_REGISTRY_TEMPLATE.csv](SOURCE_REGISTRY_TEMPLATE.csv) — Profile definitions and source/license registry template
- [requirements.txt](requirements.txt) — Single-source pinned dependency manifest (`Python 3.13` + `PyTorch cu130` + `PyMuPDF`)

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
.\.venv\Scripts\python.exe -m pytest -v
```
