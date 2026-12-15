# Phase P11 — Arabic Handwritten Text Recognition (`ar_handwritten`)

> [!IMPORTANT]
> **Real-Data Acceptance Status: BLOCKED / `data-limited` (Pipeline Complete; Real Manuscripts & Reviewer Sign-Off Pending)**
>
> As of Phase P11 completion, **no licensed archival or modern Arabic handwritten scans or paleographic reviewer sign-off exist locally** (`style_scope_decision.decision_status = "pending_reviewer"`). External datasets (`AraMS-28k`, `OpenITI MAKHZAN`, `KHATT`) remain strictly at `license_status = "review_required"` in [SOURCE_REGISTRY_TEMPLATE.csv](file:///c:/OCR/SOURCE_REGISTRY_TEMPLATE.csv). Therefore:
> - All Phase P11 pipeline components (profile, schemas, diplomatic guidelines, single-sample style guard, style-support matrix, writer-disjoint style-stratified splitting, diacritic-safe cropping audit, stratified HTR evaluation, disputed ground-truth review workflow, and printed-vs-HTR reference comparison) are implemented and unit/integration tested.
> - All training, validation ablations, and held-out test metrics reported below come from a **clearly labeled 15-writer multi-tradition synthetic pseudo-handwriting corpus** (`ar_htr_synth_exp_v0.1.0`) built strictly to verify pipeline mechanics, writer-disjoint splitting, and evaluation stratification.
> - **Do not treat synthetic validation results as real Arabic manuscript HTR accuracy or production readiness.** All synthetic cohorts are explicitly marked **`experimental` (`experimental_synthetic_pipeline_only`)**, and unrepresented styles (`ar_thuluth`, `ar_kufic`) are explicitly marked **`unsupported`**.

---

## 1. Beginner Guide: Arabic HTR Design Principles

1. **Printed Arabic OCR (`P07`/`P08`) Does Not Transfer to Arabic Handwriting (`P11`):**
   - Printed typefaces repeat uniform glyphs along straight baselines. Handwritten Arabic varies continuously across scribes (`writer_id`), reed-pen (*qalam*) nib width, baseline curvature, cursive ligature compression, and dot (*nuqta*) placement.
   - In our controlled reference benchmark on the exact same `128` held-out lines, the P07 (`ar_modern_print`) checkpoint scored **`75.23%` raw CER (`108.17%` WER)** and P08 (`ar_historical_print`) scored **`74.13%` raw CER (`117.13%` WER)**, compared to **`8.63%` raw CER (`27.66%` WER)** for the dedicated `ar_handwritten` CRNN trained from random initialization.
2. **Keeping Styles & Source Traditions Distinguishable (No Single-Sample Inference):**
   - `ar_handwritten` records `handwriting_style` (`ar_naskh`, `ar_ruqah`, `ar_maghrebi`, `ar_thuluth`, `ar_kufic`, or `unverified_arabic_style`) and `source_tradition` per document.
   - Arabic *Ruq'ah* (`ar_ruqah`, `language_code="ar"`) is **never** merged with Ottoman *Rik'a* (`ottoman_rika`, `language_code="ota"`).
   - `src/datasets/arabic_htr_audit.py` enforces **no single-sample style inference**: setting `style_verified=true` is rejected when `style_evidence_source="single_sample_ambiguous"` or when `multi_folio_paleographic_review` inspects `< 2` samples.
3. **Diplomatic Logical Unicode Transcription (`ar_htr_diplomatic_v1`):**
   - Line crops retain vertical padding above and below the baseline (`verify_crop_retains_vertical_margins`) so consonant dots and *harakat* are never clipped, without requiring character-by-character segmentation.
   - `text_raw` preserves exact logical RTL Unicode `NFC` order, visible *harakat* (`ً ٌ ٍ َ ُ ِ ّ ْ ٓ ٔ ٕ ٰ`), *hamza* carriers, `ة/ه/ھ`, `ى/ي`, Maghrebi pointing (`ڢ` `U+06A2`, `ڧ` `U+06A7`), unpointed *rasm* (`ٮ`, `ٯ`, `ں`), abbreviations (`اهـ`, `الخ`), and `SPECIAL_TOKENS_V1` verbatim—**never** restoring missing dots, vowels, or words from linguistic context.
   - `text_normalized` (`ar_historical_norm_v1`, NFC + whitespace collapse), `text_search` (diacritic/tatweel-stripped), and `text_search_historical_folded` (`ڢ->ف`, `ڧ/ٯ->ق`, `أ/إ/آ->ا`, never guessing 5-way ambiguous `ٮ`) are stored and evaluated as **separate** fields.
4. **RTL Feature-Sequence Ordering & Identity-Preserving Augmentation:**
   - Page and line images are never horizontally or vertically mirrored (`allow_horizontal_flip=false`, `allow_vertical_flip=false`). After CNN feature extraction, the width axis is reversed right-to-left inside the CRNN before the BiLSTM so time steps align with logical Unicode order.
5. **Human-Review Procedure for Disputed Ground Truth:**
   - Lines where human transcribers disagree are tagged `dispute_status = "disputed_pending_adjudication"` with `>= 2` `disputed_candidate_readings` in `p11_ar_htr_line_metadata_v1`, isolated from clean `recognition_error` counts, routed to senior paleographic folio adjudication (`adjudicator_id != annotator_id`), and redacted for non-`public_open` manuscripts.

---

## 2. Architecture & Data Flow

```text
Source Registry (review_required external candidates excluded by default)
   │
   ▼
[arabic_htr_audit.py]  ──► Rejects Ottoman styles/letters, single-sample style inference,
   │                       guessed metadata, PII writer names; computes style_support_matrix
   ▼
[htr_writer_split.py]  ──► Style-stratified writer-disjoint clustering across train/val/test
   │                       (0 writer/doc/dHash overlap; labels small/synthetic styles experimental)
   ▼
[validation.py]        ──► Verifies ar_handwritten_v1 (90 chars), NFC combining order,
   │                       diacritic-safe crops, and CTC length headroom T >= L + R
   ▼
[train_line_ocr.py]    ──► Custom CRNN + BiLSTM + CTC trained from random init (seed=42)
   │                       ──► [htr_diagnostics.py]: stability + Gini class imbalance audit
   ▼
[evaluate_line_ocr.py] ──► [arabic_htr_analysis.py]: Raw vs. NFC vs. Search vs. Hist-Folded metrics,
                           breakdowns by writer, style, source, tradition, scan quality, line length,
                           disputed-GT review gallery, & [compare_arabic_htr_vs_printed_ocr.py]
```

### Key Artifacts Implemented or Extended
- **Profile, Schemas & Audit:** [configs/profiles/ar_handwritten.json](file:///c:/OCR/configs/profiles/ar_handwritten.json) (`p11_profile_config_v1`), [configs/schemas/ar_htr_document_metadata.schema.json](file:///c:/OCR/configs/schemas/ar_htr_document_metadata.schema.json) (`p11_ar_htr_document_metadata_v1`), [configs/schemas/ar_htr_line_metadata.schema.json](file:///c:/OCR/configs/schemas/ar_htr_line_metadata.schema.json) (`p11_ar_htr_line_metadata_v1`), and [src/datasets/arabic_htr_audit.py](file:///c:/OCR/src/datasets/arabic_htr_audit.py). Locked charset [configs/charsets/ar_handwritten_v1.json](file:///c:/OCR/configs/charsets/ar_handwritten_v1.json) (`v1.0.0`, `90` chars) was kept untouched.
- **Policies & Governance:** [docs/transcription_guidelines.md](file:///c:/OCR/docs/transcription_guidelines.md) (Section 8: `ar_htr_diplomatic_v1` + 5-step disputed-GT human review), [docs/p11_ar_handwritten_style_scope.md](file:///c:/OCR/docs/p11_ar_handwritten_style_scope.md), and [SOURCE_REGISTRY_TEMPLATE.csv](file:///c:/OCR/SOURCE_REGISTRY_TEMPLATE.csv) (external `AraMS-28k`, `MAKHZAN`, `KHATT` candidates kept at `review_required`). Marginalia / complex reading-order handling remains explicitly deferred to documented future work.
- **Line Preprocessing & Training Configs:** [ar_htr_line_grayscale_contrast.json](file:///c:/OCR/configs/preprocessing/lines/ar_htr_line_grayscale_contrast.json), [ar_htr_line_adaptive_binarize.json](file:///c:/OCR/configs/preprocessing/lines/ar_htr_line_adaptive_binarize.json), and 7 training configs (`configs/training/ar_htr_*.json`).
- **Writer-Aware Style-Stratified Splitting & Validation:** [src/datasets/htr_writer_split.py](file:///c:/OCR/src/datasets/htr_writer_split.py), [scripts/build_writer_aware_htr_splits.py](file:///c:/OCR/scripts/build_writer_aware_htr_splits.py) (`--profile ar_handwritten`), and [src/datasets/validation.py](file:///c:/OCR/src/datasets/validation.py).
- **Synthetic Multi-Tradition Corpus & Evaluation:** [src/datasets/ar_htr_synthetic_corpus.py](file:///c:/OCR/src/datasets/ar_htr_synthetic_corpus.py), [scripts/prepare_ar_htr_synthetic_experiment.py](file:///c:/OCR/scripts/prepare_ar_htr_synthetic_experiment.py), [src/evaluation/arabic_htr_analysis.py](file:///c:/OCR/src/evaluation/arabic_htr_analysis.py), [src/evaluation/metrics.py](file:///c:/OCR/src/evaluation/metrics.py), [src/evaluation/error_analysis.py](file:///c:/OCR/src/evaluation/error_analysis.py), [scripts/evaluate_line_ocr.py](file:///c:/OCR/scripts/evaluate_line_ocr.py), and [scripts/compare_arabic_htr_vs_printed_ocr.py](file:///c:/OCR/scripts/compare_arabic_htr_vs_printed_ocr.py).

---

## 3. Synthetic Multi-Tradition Validation & Ablation Study

### 3.1 Corpus Composition (`ar_htr_synth_exp_v0.1.0`)
Generated via [scripts/prepare_ar_htr_synthetic_experiment.py](file:///c:/OCR/scripts/prepare_ar_htr_synthetic_experiment.py) (`seed=42`):
- **15 Synthetic Writers (`30` docs, `60` pages, `480` trainable lines, `0` clipped vertical crops)** + **6 excluded governance records** (`review_required`, `restricted`, `ottoman_handwritten`, `ar_modern_print`, and `2` `SPECIAL_TOKENS_V1` lines):
  - `ar_naskh` (**11 writers**, `mashriqi_naskh_codex_synthetic`): `train=224` (`7` writers), `val=64` (`2` writers), `test=64` (`2` writers).
  - `ar_ruqah` (**2 writers**, `epistolary_ruqah_archive_synthetic`): `train=32` (`1` writer), `val=0`, `test=32` (`1` unseen writer) — explicitly flagged **`experimental`**.
  - `ar_maghrebi` (**2 writers**, `maghrebi_codex_synthetic`): `train=32` (`1` writer), `val=0`, `test=32` (`1` unseen writer) — explicitly flagged **`experimental`**.
  - `ar_thuluth`, `ar_kufic`, `unverified_arabic_style` (`0` writers / `0` lines) — explicitly flagged **`unsupported`**.
- **Integrity Checks (`validate_dataset_manifest.py`):**
  - `ar_handwritten_v1` coverage in `train`: **90 / 90 (`100%`)**, `0` unseen eval characters.
  - Non-NFC lines: **0**, Shadda-before-vowel: **0**, Orphaned combining marks: **0**, Diacritics metadata mismatches: **0**.
  - Minimum CTC headroom `T_i / (L_i + R_i)`: **2.556x** (`H=64`).
  - Note: `1` synthetic line in `train` (`page_ar_htr_synth_001_p01::line_0006`) carries `dispute_status="disputed_pending_adjudication"` (`test` had `0` disputed lines; disputed-GT gallery & redaction behavior are covered directly by unit tests in `tests/unit/test_p11_ar_htr_evaluation_and_disputes.py`).

### 3.2 Validation-Only Ablation Results (CUDA GPU, Seed 42, Early Stopping `val_cer`)
All 6 runs trained from random initialization (`pretrained_ocr_weights_used = False`) on an NVIDIA GeForce RTX 4060 Laptop GPU (`batch_size=16`, `learning_rate=0.001`, 40 epochs). The `test` split remained **strictly untouched** during model selection.

| Run ID | Model Config | Params | Height / Preprocessing | Augmentation | Best Epoch | Best `val_cer` | `val_wer` | Best `val_loss` | Outcome |
|---|---|---:|---|---|---|---|---:|---:|---|
| `ar_htr_small_v1` | `crnn_htr_small_v1` | 2,202,939 | `H=64`, `no_preprocessing` | `handwritten_v1` | 38 | **0.1039** | 0.3276 | 0.2876 | **Validation Winner** |
| `ar_htr_baseline_v1` | `crnn_base_v1` | 8,751,643 | `H=64`, `no_preprocessing` | `handwritten_v1` | 36 | 0.1555 | 0.3500 | 0.5709 | Baseline reference |
| `ar_htr_augv2_v1` | `crnn_base_v1` | 8,751,643 | `H=64`, `no_preprocessing` | `handwritten_v2` | 40 | 0.2091 | 0.4586 | 0.7043 | Harder shear/elastic in 40ep |
| `ar_htr_noaug_v1` | `crnn_base_v1` | 8,751,643 | `H=64`, `no_preprocessing` | None | 37 | 0.2107 | 0.4776 | 0.6240 | Higher overfit (`0.0477` train CER) |
| `ar_htr_h96_v1` | `crnn_htr_h96_v1` | 9,275,931 | `H=96`, `no_preprocessing` | `handwritten_v1` | 38 | 0.2406 | 0.5483 | 0.6568 | Slower convergence at 288 train lines |
| `ar_htr_grayscale_contrast_v1` | `crnn_base_v1` | 8,751,643 | `H=64`, `ar_htr_line_grayscale_contrast` | `handwritten_v1` | 39 | 0.2409 | 0.5414 | 0.8869 | Hist-eq amplified background grain |

**Training Diagnostics (`analyze_htr_training_run.py` on `ar_htr_small_v1`):**
- `0` non-finite epochs, train/val spikes `0 / 1`, max-grad clip saturation `2/40 (5.0%)`, mean-grad saturation `0/40 (0.0%)`.
- Best-epoch train-vs-val CER gap: `train_cer=0.0425` vs `val_cer=0.1039` (`+0.0614`).
- Training character frequency Gini: `0.6669`, top-5 char share `38.35%`, `24` rare tokens (`<20` occurrences). Eval error rate strongly tracked training frequency: `rare_<20` = `92.31%`, `medium_20_99` = `81.56%`, `frequent_>=100` = `16.43%`.

### 3.3 Single Held-Out `test` Evaluation (`ar_htr_small_v1`, 128 Lines / 4 Unseen Writers)
- **Overall Metrics (Separate Raw vs. Normalized/Search Views):**
  - `overall_raw_diacritic_sensitive`: CER = **0.0863 (8.63%)**, Macro CER = **0.0893**, WER = **0.2766 (27.66%)**, Macro WER = **0.3202**, Exact Match = **0/128**, Punctuation-detached WER = **0.2380**.
  - `overall_normalized_nfc`: CER = **0.0894**, WER = **0.2766**.
  - `search_diacritic_insensitive` & `search_historical_archaic_folded`: CER = **0.0941**, WER = **0.2609** (Punctuation-detached search WER = **0.2259**).
- **Stratified Breakdowns (`ar_htr_stratified_report.md`):**
  - **By Style (`support_label=experimental` for all 3 synthetic cohorts):** `ar_naskh` (64 lines) Raw CER **0.0798**, WER **0.2021**; `ar_maghrebi` (32 lines) Raw CER **0.0821**, WER **0.2544**; `ar_ruqah` (32 lines) Raw CER **0.1053**, WER **0.5867**. (`ar_thuluth`, `ar_kufic`, `unverified_arabic_style` = **`unsupported`**.)
  - **By Writer:** `writer_synth_10` (`0.0682`), `writer_synth_14` (`0.0821`), `writer_synth_05` (`0.0911`), `writer_synth_13` (`0.1053`).
  - **By Scan Quality:** `faded_ink_and_stain` (`64` lines, CER `0.0857`, WER `0.3158`) vs. `aged_parchment_low_contrast` (`64` lines, CER `0.0870`, WER `0.2390`).
  - **By Line Length:** `medium_21_45` (`87` lines, CER `0.0796`, WER `0.2354`) vs. `long_46_plus` (`41` lines, CER `0.0980`, WER `0.3682`).
  - **By Legibility & Manuscript Type:** `partly_legible` (`70` lines, CER `0.0806`), `clear` (`57` lines, CER `0.0875`), `difficult` (`1` line, CER `0.3864`); `codex_treatise` (`0.0682`), `maghrebi_treatise` (`0.0821`), `commentary_sharh` (`0.0911`), `epistle_risala` (`0.1053`).
- **Preprocessing Recipe Ablation on Held-Out `test`:** `no_preprocessing` = **0.0863** vs. `ar_htr_line_adaptive_binarize` = **0.1071** vs. `ar_htr_line_grayscale_contrast` = **0.9424** (global histogram equalization mismatched un-equalized training contrast).
- **Controlled Printed-OCR Reference Comparison (`compare_arabic_htr_vs_printed_ocr.py`):**
  - `ar_handwritten`: **0.0863** CER (`0.2766` WER)
  - `ar_historical_print` (P08): **0.7413** CER (`1.1713` WER; missing `ں ھ`)
  - `ar_modern_print` (P07): **0.7523** CER (`1.0817` WER; missing `٭ ٮ ٯ ڢ ڧ ں ھ`)
- **Full-Page Segmentation & Single-Line Inference Smoke Checks:**
  - Page `page_ar_htr_synth_009_p01`: P03 detected **8/8** lines (`delta=0`), oracle crop CER/WER = `0.0571 / 0.1458`, end-to-end segmented page CER/WER = `0.0842 / 0.1979`.
  - `predict_line_ocr.py` on `page_ar_htr_synth_009_p01_line_0001.png`: predicted `'ء آ أ ؤ إ ئ ا ب ة ت ث ج  خ د ذ ر ز س ش. ()'` (`confidence=0.9151`).

---

## 4. Reproducible Commands (Windows PowerShell from `c:\OCR`)

```powershell
# 1. Registry, split, generator, and comparison self-tests
.\.venv\Scripts\python.exe scripts\validate_source_registry.py --registry SOURCE_REGISTRY_TEMPLATE.csv
.\.venv\Scripts\python.exe scripts\build_writer_aware_htr_splits.py --self-test
.\.venv\Scripts\python.exe scripts\prepare_ar_htr_synthetic_experiment.py --self-test
.\.venv\Scripts\python.exe scripts\compare_arabic_htr_vs_printed_ocr.py --self-test

# 2. Generate & validate 15-writer synthetic corpus
.\.venv\Scripts\python.exe scripts\prepare_ar_htr_synthetic_experiment.py --output-dir outputs\p11_ar_handwritten_experiment --num-writers 15 --docs-per-writer 2 --pages-per-document 2 --lines-per-page 8 --seed 42
.\.venv\Scripts\python.exe scripts\validate_dataset_manifest.py --manifest outputs\p11_ar_handwritten_experiment\manifests\ar_htr_synth_v0.1.0.json --data-root outputs\p11_ar_handwritten_experiment --profile ar_handwritten --document-metadata outputs\p11_ar_handwritten_experiment\manifests\ar_htr_document_metadata.json --output-dir outputs\p11_ar_handwritten_experiment\reports

# 3. Train validation winner (ar_htr_small_v1), evaluate once on test, diagnose & compare vs. P07/P08
.\.venv\Scripts\python.exe scripts\train_line_ocr.py --config configs\training\ar_htr_small_v1.json --manifest outputs\p11_ar_handwritten_experiment\manifests\ar_htr_synth_v0.1.0.json --data-root outputs\p11_ar_handwritten_experiment --output-dir outputs\p11_ar_handwritten_experiment\runs\ar_htr_small_v1 --device cuda
.\.venv\Scripts\python.exe scripts\evaluate_line_ocr.py --checkpoint outputs\p11_ar_handwritten_experiment\runs\ar_htr_small_v1\best_checkpoint.pt --manifest outputs\p11_ar_handwritten_experiment\manifests\ar_htr_synth_v0.1.0.json --data-root outputs\p11_ar_handwritten_experiment --document-metadata outputs\p11_ar_handwritten_experiment\manifests\ar_htr_document_metadata.json --htr-line-metadata outputs\p11_ar_handwritten_experiment\manifests\ar_htr_line_metadata.json --writer-split-audit outputs\p11_ar_handwritten_experiment\manifests\writer_split_audit.json --split test --preprocessing-recipe no_preprocessing --compare-recipes no_preprocessing ar_htr_line_grayscale_contrast ar_htr_line_adaptive_binarize --device cuda --output-dir outputs\p11_ar_handwritten_experiment\reports
.\.venv\Scripts\python.exe scripts\analyze_htr_training_run.py --run-dir outputs\p11_ar_handwritten_experiment\runs\ar_htr_small_v1 --manifest outputs\p11_ar_handwritten_experiment\manifests\ar_htr_synth_v0.1.0.json --evaluation-report outputs\p11_ar_handwritten_experiment\reports\evaluation_report.json --output-dir outputs\p11_ar_handwritten_experiment\reports
.\.venv\Scripts\python.exe scripts\compare_arabic_htr_vs_printed_ocr.py --htr-checkpoint outputs\p11_ar_handwritten_experiment\runs\ar_htr_small_v1\best_checkpoint.pt --modern-print-checkpoint outputs\p07_ar_modern_experiment\runs\ar_modern_baseline_v1\best_checkpoint.pt --historical-print-checkpoint outputs\p08_ar_historical_experiment\runs\ar_historical_baseline_v1\best_checkpoint.pt --htr-manifest outputs\p11_ar_handwritten_experiment\manifests\ar_htr_synth_v0.1.0.json --data-root outputs\p11_ar_handwritten_experiment --document-metadata outputs\p11_ar_handwritten_experiment\manifests\ar_htr_document_metadata.json --htr-line-metadata outputs\p11_ar_handwritten_experiment\manifests\ar_htr_line_metadata.json --split test --device cuda --output-dir outputs\p11_ar_handwritten_experiment\reports\printed_vs_htr_comparison

# 4. Run full P00-P11 pytest suite
.\.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider
```

---

## 5. Next Steps to Unblock Real Arabic HTR Acceptance
1. Verify CC BY-NC-SA 4.0 / academic terms and acquire licensed manuscript subsets (`AraMS-28k` Naskh/Ruq'ah/Maghrebi, `OpenITI MAKHZAN` Arabic manuscripts, or `KHATT` kept strictly separate from historical traditions).
2. Obtain paleographic reviewer sign-off (`approved_by_paleographic_reviewer`) with multi-folio evidence (`style_sample_count_inspected >= 2` or catalog/colophon attestation) for each target style.
3. Annotate diplomatic ground-truth line crops (`ar_htr_diplomatic_v1`) with `p11_ar_htr_line_metadata_v1` dispute/legibility sidecars, build real writer-disjoint splits via `build_writer_aware_htr_splits.py --profile ar_handwritten`, and train/evaluate from scratch on genuine manuscript lines.
