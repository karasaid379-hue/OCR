# Phase P10 — Ottoman Turkish Handwritten Text Recognition (`ottoman_handwritten`)

> [!IMPORTANT]
> **Real-Data Acceptance Status: BLOCKED (Workflow Complete; Real Manuscripts Pending)**
>
> As of Phase P10 completion, **no licensed archival Ottoman handwritten scans or paleographic reviewer sign-off exist locally** (`style_scope_decision.decision_status = "pending_reviewer"`). Therefore:
> - All pipeline components (profile, schemas, diplomatic guidelines, writer-aware splitting, handwriting augmentation, diagnostics, stratified HTR evaluation, and privacy redaction) are implemented and unit/integration tested.
> - All training, validation ablations, and held-out test metrics reported below come from a **clearly labeled 12-writer synthetic pseudo-handwriting corpus** (`ottoman_htr_synth_exp_v0.1.0`) built strictly to verify pipeline mechanics, writer-disjoint splitting, and validation-only ablation selection.
> - **Do not treat synthetic validation results as real Ottoman *Rik'a* HTR accuracy or production readiness.** Real Phase P10 HTR acceptance requires licensed archival scans, human diplomatic transcriptions, and paleographic reviewer confirmation of the target style.

---

## 1. Beginner Guide: Why Ottoman HTR Is Different from Printed OCR

If you are new to document recognition, five foundational distinctions govern Phase P10:

1. **Printed OCR vs. Handwritten HTR (Never Interchangeable):**
   - Printed *matbu* text (Phase P09) has uniform letterforms, consistent baselines, and predictable word spacing.
   - Handwritten text (*HTR*) exhibits writer-specific slant, variable stroke width from reed pen (*kalem*) nib angle, ligature compression, overlapping ascenders/descenders across lines, and irregular ink contrast. Printed model weights (`crnn_base_v1` trained on Phase P09) do **not** transfer reliably to handwriting and are never used as pretrained OCR checkpoints here.
2. **Why We Split by Writer (`writer_disjoint` vs. `writer_seen`):**
   - If lines or documents from the **same writer** appear in both `train` and `test`, a neural network can memorize that writer's personal stroke habits and report artificially low CER.
   - A genuine generalization test holds out unseen **writers** (`writer_disjoint`). When a real collection has too few writers to hold out completely, `src/datasets/htr_writer_split.py` requires an explicit opt-in (`--allow-writer-seen`) and stamps `WRITER-SEEN` warning banners across all audit and evaluation reports so writer-seen metrics are never misrepresented as writer-independent performance.
3. **Why Ottoman *Rik'a* (`ottoman_rika`) Is Not Identical to Arabic *Ruq'ah* (`ar_ruqah`):**
   - Although historically related, Ottoman Chancery *Rik'a* and modern Arabic *Ruq'ah* differ in stroke proportions, ligature conventions, dot placement habits, and Ottoman-specific letter forms (`پ`, `چ`, `ژ`, `گ`, `ڭ`, `ی` / `ى`, `ہ` / `ه`). Conflating them silently corrupts style metadata. P10 enforces strict separation (`ottoman_rika` vs. rejected `ar_ruqah`) and requires unknown styles to remain `unverified_ottoman_style` until a paleographic reviewer signs off.
4. **Diplomatic HTR vs. Transliteration vs. Modernization:**
   - **Diplomatic HTR (P10 raw transcription):** Records the exact Arabic-script characters, spelling, diacritics, abbreviations, insertions (`[[INSERTION:<text>]]`), deletions (`[[UNCLEAR]]` / markup per policy), and uncertainty markers (`[[ILLEGIBLE]]`) without altering historical orthography.
   - **Search Normalization:** Separate non-destructive normalized strings (`search_diacritic_insensitive`, `search_ottoman_canonical_folded`) sit alongside raw text strictly for search/retrieval indexing—never overwriting `raw_transcription`.
   - **Latin Transliteration / Modern Turkish Normalization:** Downstream tasks outside line-level raw HTR; never silently baked into HTR ground truth.
5. **Separating Recognition Errors from Handwriting Ambiguity & Uncertain Ground Truth:**
   - Not every mismatch between prediction and reference means the neural network "failed." On historical manuscripts, ink damage, omitted dots (*rasm* ambiguity), or unverified transcriber guesses mean some errors stem from **ambiguous handwriting** or **uncertain ground truth**. P10 separates evaluated lines into four categories: `exact_match`, `recognition_error`, `ambiguous_handwriting`, and `uncertain_ground_truth`.

---

## 2. Profile Scope, Style Governance & Diplomatic Annotation

### 2.1 Profile & Style Scope Artifacts
- **Profile Config:** [configs/profiles/ottoman_handwritten.json](file:///c:/OCR/configs/profiles/ottoman_handwritten.json) (`p10_profile_config_v1`) — defines `profile_id = "ottoman_handwritten"`, `script = "Arab"`, `reading_direction = "rtl"`, `modality = "handwritten"`, `charset_id = "ottoman_arabic_htr_v1"` (112 tokens), default `style_scope_decision.decision_status = "pending_reviewer"`, and analysis-only writer/style metadata policy (no complex writer conditioning in CRNN).
- **Style Scope Register:** [docs/p10_ottoman_htr_style_scope.md](file:///c:/OCR/docs/p10_ottoman_htr_style_scope.md) — records the paleographic terminology decision (`ottoman_rika` != `ar_ruqah`), the `pending_reviewer` status, the documented legacy fixture note for `src_synth_ota_htr_demo_001` in [SOURCE_REGISTRY_TEMPLATE.csv](file:///c:/OCR/SOURCE_REGISTRY_TEMPLATE.csv) (kept untouched so Phase P04 regression tests stay intact), and `ں` (`U+06BA`, unpointed noon) inventory policy.
- **Diplomatic Transcription Rules:** [docs/transcription_guidelines.md](file:///c:/OCR/docs/transcription_guidelines.md) (Section 7: `ottoman_htr_diplomatic_v1`) + [src/annotation/policy.py](file:///c:/OCR/src/annotation/policy.py), which additively extends `SPECIAL_TOKENS_V1` with `[[INSERTION:<text>]]` while preserving full backward compatibility with Phases P04–P09.

### 2.2 Schemas, Validation Gate & Sidecar Line Metadata
Because real archival handwriting requires richer provenance than Phase P04's core schemas without breaking Phases P04–P09, P10 introduces two companion schemas and validators in [src/datasets/ottoman_htr_audit.py](file:///c:/OCR/src/datasets/ottoman_htr_audit.py):

1. **Document Metadata Schema** ([configs/schemas/ottoman_htr_document_metadata.schema.json](file:///c:/OCR/configs/schemas/ottoman_htr_document_metadata.schema.json), `p10_ottoman_htr_document_metadata_v1`):
   - Enforces `style_scope_decision` (`target_style`, `decision_status`, reviewer audit fields).
   - Tracks `writer_id` (pseudonymous pattern—rejects personal names like spaces/non-pseudonymous PII), `writer_verified`, `handwriting_style` (rejects `ar_ruqah`), `style_verified`, `period`, `region`, `document_type`, `pen_ink`, `writing_quality`, `source_institution`, `license_status`, `access_control_policy` (`public_open`, `restricted_research`, `private_personal`), and `reviewer_id`.
   - Gate helper (`check_htr_style_scope_gate` / `enforce_htr_style_scope_gate`) blocks real-data HTR runs while `decision_status == "pending_reviewer"`, allowing synthetic pipeline validation only when explicitly tagged `not_applicable_synthetic_pipeline_validation`.
2. **Line Sidecar Metadata Schema** ([configs/schemas/ottoman_htr_line_metadata.schema.json](file:///c:/OCR/configs/schemas/ottoman_htr_line_metadata.schema.json), `p10_ottoman_htr_line_metadata_v1`):
   - Stores per-line `legibility` (`clear`, `partly_legible`, `difficult`, `mostly_illegible`), `transcription_confidence` (`high`, `medium`, `low`, `unverified`), `contains_abbreviation`, `contains_insertion`, `contains_deletion`, `ambiguity_notes`, and `reviewer_ambiguity_flag` without mutating Phase P04's `annotation_page.schema.json`.

---

## 3. Architecture & Data Flow Across Phase P10 Modules

```
Real Scans / Synthetic Corpus
   │
   ▼
[ottoman_htr_audit.py] ──► Enforces style-scope gate, non-PII writer_id,
   │                       no guessed/ar_ruqah metadata, access policy
   ▼
[htr_writer_split.py]  ──► Groups pages by verified writer_id (else document fallback)
   │                       ├─ Default: strict writer_disjoint (+ leakage verification)
   │                       └─ Opt-in --allow-writer-seen: emits WRITER-SEEN banner
   ▼
[augmentation.py]      ──► Realistic HTR perturbations (v2 config):
   │                       slant_shear, stroke_width, small_elastic, mild rotation
   │                       (flips strictly forbidden; diacritic dot preservation tested)
   ▼
[train_line_ocr.py]    ──► CRNN + BiLSTM + CTC trained from random init (no pretrained OCR)
   │                       ──► [htr_diagnostics.py]: stability + Gini class imbalance audit
   ▼
[evaluate_line_ocr.py] ──► [htr_analysis.py]: writer/source/style/legibility/doc_type/
                           confidence metrics, error-type split, ambiguity gallery,
                           and privacy redaction for non-public manuscripts
```

### Key Modules Implemented or Extended
- **Writer-Aware Splitting:** [src/datasets/splitter.py](file:///c:/OCR/src/datasets/splitter.py) (`SplitConfig.writer_grouping`, literal `"unknown"` writer exclusion from cross-doc writer unioning, `document_dhash_cluster_writer_seen_v1`), [src/datasets/htr_writer_split.py](file:///c:/OCR/src/datasets/htr_writer_split.py) (`build_writer_aware_htr_splits`, producing `p10_writer_split_audit_v1`), and CLI [scripts/build_writer_aware_htr_splits.py](file:///c:/OCR/scripts/build_writer_aware_htr_splits.py).
- **Manifest Validation Extension:** [src/datasets/validation.py](file:///c:/OCR/src/datasets/validation.py) derives `enforce_writer_disjoint` from `split_policy`, adds per-split distinct `writers` counts, audits `htr_dotless_rasm_letters` and `ottoman_handwritten` character groups, and attaches `ottoman_htr_metadata_summary`.
- **Handwriting Augmentation (`v2`):** [configs/augmentation/rtl_arabic_script_handwritten_v2.json](file:///c:/OCR/configs/augmentation/rtl_arabic_script_handwritten_v2.json) and [src/datasets/augmentation.py](file:///c:/OCR/src/datasets/augmentation.py) add three identity-preserving handwriting transforms:
  - `slant_shear` (`±0.14` horizontal shear),
  - `stroke_width` (pure-NumPy `2x2` grayscale morphological dilation/erosion blend avoiding the `ImageMode.BINARY` constraint of P02's binary morphology ops),
  - `small_elastic` (separable Gaussian-smoothed displacement field + bilinear interpolation with bounded displacement).
  - Horizontal and vertical flips remain strictly forbidden (`0.0`).
- **Training Stability & Class Imbalance Diagnostics:** [src/training/htr_diagnostics.py](file:///c:/OCR/src/training/htr_diagnostics.py) and [scripts/analyze_htr_training_run.py](file:///c:/OCR/scripts/analyze_htr_training_run.py) compute non-finite epoch counts, train/val loss spikes (`>1.5x` prior step), gradient-clipping saturation, train-vs-val generalization gap, character frequency Gini coefficient, top-5 character concentration, rare character inventory (`<20` occurrences), and evaluation error rates bucketed by training frequency (`rare_<20`, `medium_20_99`, `frequent_>=100`).
- **Stratified HTR Evaluation, Ambiguity Gallery & Privacy Redaction:** [src/evaluation/htr_analysis.py](file:///c:/OCR/src/evaluation/htr_analysis.py), [src/evaluation/metrics.py](file:///c:/OCR/src/evaluation/metrics.py), [src/evaluation/error_analysis.py](file:///c:/OCR/src/evaluation/error_analysis.py), and [scripts/evaluate_line_ocr.py](file:///c:/OCR/scripts/evaluate_line_ocr.py):
  - Separated `is_ottoman_htr` from `is_ottoman_print` so HTR runs are titled **Phase P10 Ottoman Turkish Handwritten (HTR)** rather than mislabeled as Ottoman *matbu*.
  - Stratified CER/WER/exact-match by `writer_id`, `source_id`, `handwriting_style`, `legibility`, `document_type`, and `transcription_confidence`.
  - Automated `awaiting_human_review` ambiguity candidate queue covering Ottoman dot/rasm confusions, kef variants, and ligature clusters.
  - Redacts raw text, predicted text, and image paths to `[REDACTED - <access_control_policy>]` for `restricted_research` and `private_personal` documents in exported examples and HTML galleries (`redact_non_public_line_dict`).

---

## 4. Synthetic Pseudo-Handwriting Validation & Ablation Study

### 4.1 Synthetic Corpus Composition (`ottoman_htr_synth_exp_v0.1.0`)
Generated via [src/datasets/ottoman_htr_synthetic_corpus.py](file:///c:/OCR/src/datasets/ottoman_htr_synthetic_corpus.py) and [scripts/prepare_ottoman_htr_synthetic_experiment.py](file:///c:/OCR/scripts/prepare_ottoman_htr_synthetic_experiment.py) (`seed=42`):
- **12 Synthetic Writers:** 2 documents/writer, 2 pages/document, 10 lines/page = **480 approved lines** (`26,013` characters, `3,795` words) + **10 excluded governance records** covering 7 synthetic control states.
- **Writer-Disjoint Splits (`writer_regime = "writer_disjoint"`, `0` overlapping writers):**
  - `train`: 8 writers (`writer_synth_02`, `03`, `04`, `06`, `08`, `09`, `10`, `11`), 16 docs, 32 pages, **320 lines** (`17,356` chars, `2,536` words).
  - `val`: 2 writers (`writer_synth_05`, `writer_synth_12`), 4 docs, 8 pages, **80 lines** (`4,362` chars, `635` words).
  - `test`: 2 writers (`writer_synth_01`, `writer_synth_07`), 4 docs, 8 pages, **80 lines** (`4,295` chars, `624` words).
- **Corpus Integrity Checks:**
  - `ottoman_arabic_htr_v1` coverage in `train`: **112 / 112** tokens (`100%`).
  - Non-NFC lines: **0**, Shadda-before-vowel lines: **0**, Orphaned combining-mark lines: **0**, Diacritics metadata mismatches: **0**.
  - Scaled CTC headroom ratio (`T_i / (L_i + R_i)`): minimum **1.915x** (`H=64`).
  - Also generated a `+16px` padded sibling manifest for padding ablation (`ottoman_htr_pad16_v1`).

### 4.2 Validation-Only Ablation Results (CUDA GPU, Seed 42, Early Stopping `val_cer`)
All 6 runs trained from scratch (`pretrained_ocr_weights_used = False`) on an NVIDIA GeForce RTX 4060 Laptop GPU (`batch_size=16`, `learning_rate=0.001`, up to 45 epochs, warmup 15, patience 12). The `test` split was **never inspected** during ablation selection.

| Run ID | Model Config | Params | Height / Padding | Augmentation | Best Epoch | Best `val_cer` | `val_wer` at Best | Best `val_loss` | Outcome |
|---|---|---:|---|---|---|---|---:|---:|---|
| `ottoman_htr_h96_v1` | `crnn_htr_h96_v1` | 9,287,217 | `H=96`, unpadded | `handwritten_v1` | 35 | **0.1105** | 0.648819 | 1.376607 | **Validation Winner** |
| `ottoman_htr_small_v1` | `crnn_htr_small_v1` | 2,208,593 | `H=64`, unpadded | `handwritten_v1` | 43 | 0.121275 | 0.729134 | 0.749664 | Strong compact capacity |
| `ottoman_htr_baseline_v1` | `crnn_base_v1` | 8,762,929 | `H=64`, unpadded | `handwritten_v1` | 44 | 0.131820 | 0.620472 | 0.688926 | Baseline reference |
| `ottoman_htr_augv2_v1` | `crnn_base_v1` | 8,762,929 | `H=64`, unpadded | `handwritten_v2` | 43 | 0.210225 | 0.629921 | 1.207640 | Harder shear/elastic in 45ep |
| `ottoman_htr_pad16_v1` | `crnn_base_v1` | 8,762,929 | `H=64`, `+16px` pad | `handwritten_v1` | 45 | 0.273269 | 0.670866 | 1.313897 | Vertical/horizontal pad hurt at 45ep |
| `ottoman_htr_noaug_v1` | `crnn_base_v1` | 8,762,929 | `H=64`, unpadded | None | 43 | 0.293214 | 0.645669 | 1.473187 | Overfit without augmentation |

**Training Diagnostics (`analyze_htr_training_run.py`):**
- `ottoman_htr_baseline_v1`: 0 non-finite epochs, train/val spikes `0 / 1`, max-grad clip saturation `8 / 45 (17.8%)`, mean-grad saturation `0 / 45`, best-epoch train-vs-val CER gap `+0.1219` (`0.0099` train vs `0.1318` val), training char frequency Gini `0.7189`, top-5 char share `40.00%`, `35` rare tokens (`<20` occurrences).
- `ottoman_htr_h96_v1` (with `test` error attribution): 0 non-finite epochs, train/val spikes `0 / 1`, max-grad clip saturation `1 / 45 (2.2%)`, mean-grad saturation `0 / 45`, best-epoch train-vs-val CER gap `+0.1023` (`0.0082` train vs `0.1105` val). Evaluation error rate correlated strongly with training frequency bucket: `rare_<20` = **78.33%** mean listed error rate (19 errors), `medium_20_99` = **36.30%** (53 errors), `frequent_>=100` = **13.89%** (5 errors).

### 4.3 Single Held-Out `test` Evaluation of Validation Winner (`ottoman_htr_h96_v1`)
Evaluated once on the 2 held-out synthetic writers (`writer_synth_01`, `writer_synth_07`, 80 lines / 4,295 chars / 624 words):

- **Overall Metrics (`SYNTHETIC_PIPELINE_VALIDATION` / `WRITER-DISJOINT`):**
  - `overall_raw`: CER = **0.0233 (2.33%)**, Macro CER = **0.0236**, WER = **0.1010 (10.10%)**, Macro WER = **0.1088**, Exact Match = **26 / 80 (32.50%)**, Punctuation-detached WER = **0.0794**.
  - `search_diacritic_insensitive` & `search_ottoman_canonical_folded`: CER = **0.0320 (3.20%)**, WER = **0.0994 (9.94%)**, Exact Match = **27 / 80 (33.75%)**, Punctuation-detached WER = **0.0782**.
- **Stratified Breakdowns:**
  - By Writer: `writer_synth_01` (40 lines) -> Raw CER `0.0176`, WER `0.0791`, Exact `19/40 (47.50%)`; `writer_synth_07` (40 lines) -> Raw CER `0.0293`, WER `0.1234`, Exact `7/40 (17.50%)`.
  - By Legibility: `clear` (52 lines) -> Raw CER `0.0268`; `partly_legible` (19 lines) -> Raw CER `0.0175`; `difficult` (9 lines) -> Raw CER `0.0122`.
  - By Document Type: `arzuhal` (40 lines) -> Raw CER `0.0271`; `mektup` (40 lines) -> Raw CER `0.0195`.
  - By Error Type: `exact_match = 26 (32.50%)`, `recognition_error = 38 (47.50%, CER 0.0355)`, `ambiguous_handwriting = 16 (20.00%, CER 0.0293)`, `uncertain_ground_truth = 0`.
  - Lam-Alif (`لا`) accuracy: `10 / 10`; lines with abbreviation marker (`39`): Raw CER `0.0176` vs without (`41`): `0.0287`.
- **Full-Page Segmentation & End-to-End Page Smoke Check (`page_ota_htr_synth_001_p01`):**
  - Detected `10 / 10` lines (`delta = 0`), oracle line-crop CER/WER = `0.0132 / 0.0814`, end-to-end segmented CER/WER = `0.0148 / 0.0698`.
  - Single-line inference (`predict_line_ocr.py` on `page_ota_htr_synth_001_p01_line_0001.png`): predicted `'پَاشَا چَشْمَہسِی، گُوزَلْ مَکْتَبْ وَ ژُورْنَالْ مَژْدَہ.'`, confidence `0.9370132684707642`.

> [!WARNING]
> **Two Honest Observations About the Synthetic Numbers:**
> 1. **Why `test` CER (`2.33%`) was much lower than `val` CER (`11.05%`):** Each synthetic split contains only 2 writers. `val` included `writer_synth_12` rendered in monospaced Courier (`cour.ttf`), which differs drastically from proportional Arabic fonts in `train` and `test`, whereas `test` used proportional `times.ttf` / `calibrib.ttf` styles well represented in `train`.
> 2. **Why `clear` had slightly higher CER (`2.68%`) than `difficult` (`1.22%`):** In this 80-line synthetic test split, `difficult` happened to fall more often on shorter, frequent-word phrases, while rare numeric/symbol anchor lines fell under `clear`, matching the `78.33%` error rate observed in the `rare_<20` character bucket.

---

## 5. Reproducible Commands (Windows PowerShell from `c:\OCR`)

```powershell
# 1. Self-tests for Phase P10 scripts
.\.venv\Scripts\python.exe scripts\build_writer_aware_htr_splits.py --self-test
.\.venv\Scripts\python.exe scripts\prepare_ottoman_htr_synthetic_experiment.py --self-test
.\.venv\Scripts\python.exe scripts\analyze_htr_training_run.py --self-test
.\.venv\Scripts\python.exe scripts\evaluate_line_ocr.py --self-test

# 2. Generate and validate the 12-writer synthetic pipeline corpus
.\.venv\Scripts\python.exe scripts\prepare_ottoman_htr_synthetic_experiment.py --output-dir outputs\p10_ottoman_htr_experiment --num-writers 12 --docs-per-writer 2 --pages-per-document 2 --lines-per-page 10 --seed 42
.\.venv\Scripts\python.exe scripts\validate_dataset_manifest.py --manifest outputs\p10_ottoman_htr_experiment\manifests\dataset_manifest.jsonl --source-registry outputs\p10_ottoman_htr_experiment\manifests\source_registry.csv --model-config configs\models\crnn_base_v1.json --htr-doc-metadata outputs\p10_ottoman_htr_experiment\manifests\htr_document_metadata.json --report-out outputs\p10_ottoman_htr_experiment\reports\dataset_validation_report.md

# 3. Train validation winner (H=96), diagnose training run, and evaluate once on held-out test
.\.venv\Scripts\python.exe scripts\train_line_ocr.py --manifest outputs\p10_ottoman_htr_experiment\manifests\dataset_manifest.jsonl --training-config configs\training\ottoman_htr_h96_v1.json --output-dir outputs\p10_ottoman_htr_experiment\runs\ottoman_htr_h96_v1
.\.venv\Scripts\python.exe scripts\analyze_htr_training_run.py --run-dir outputs\p10_ottoman_htr_experiment\runs\ottoman_htr_h96_v1 --manifest outputs\p10_ottoman_htr_experiment\manifests\dataset_manifest.jsonl
.\.venv\Scripts\python.exe scripts\evaluate_line_ocr.py --checkpoint outputs\p10_ottoman_htr_experiment\runs\ottoman_htr_h96_v1\best_checkpoint.pt --manifest outputs\p10_ottoman_htr_experiment\manifests\dataset_manifest.jsonl --split test --htr-line-metadata outputs\p10_ottoman_htr_experiment\manifests\htr_line_metadata.json --writer-split-audit outputs\p10_ottoman_htr_experiment\manifests\writer_split_audit.json --output-dir outputs\p10_ottoman_htr_experiment\reports

# 4. Run Phase P10 unit, RTL Unicode, and integration tests
.\.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider tests\unit\test_p10_htr_metadata_and_style_scope.py tests\unit\test_p10_writer_aware_split.py tests\unit\test_p10_handwriting_augmentation.py tests\unit\test_p10_htr_evaluation.py tests\rtl_unicode\test_p10_htr_rtl_policy.py tests\integration\test_p10_ottoman_htr_end_to_end.py
```

---

## 6. Next Steps to Unblock Real Ottoman *Rik'a* HTR
1. Acquire licensed Ottoman handwritten manuscript scans (excluding restricted/private pages from public git/logs).
2. Obtain paleographic reviewer sign-off defining the exact target style (e.g., *Rik'a* chancery variant) and update `style_scope_decision.decision_status` from `pending_reviewer` to `approved`.
3. Create diplomatic ground-truth annotations (`raw_transcription` + `p10_ottoman_htr_line_metadata_v1` sidecars) and pseudonymous `p10_ottoman_htr_document_metadata_v1` records.
4. Build real writer-disjoint splits via [scripts/build_writer_aware_htr_splits.py](file:///c:/OCR/scripts/build_writer_aware_htr_splits.py) and re-run baseline + validation ablations on genuine handwritten lines.
