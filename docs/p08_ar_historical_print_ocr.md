# MIRAS OCR – Phase P08: Historical Arabic Printed OCR (`ar_historical_print`)

This guide documents **Phase P08** (`ar_historical_print`): a dedicated historical Arabic printed-text OCR profile, diplomatic transcription policy (`ar_historical_diplomatic_v1`), provenance/metadata schema, physical degradation simulation, 6-axis stratified evaluation, policy-consulted error gallery, and controlled comparison against Phase P07 (`ar_modern_print`).

> **Honest Scope, Real-Corpus Status & Blocker:** No license-approved real historical Arabic book scans or philologist-reviewed ground truth exist in `c:\OCR\data\` yet. External candidate collections surveyed in [SOURCE_REGISTRY_TEMPLATE.csv](file:///c:/OCR/SOURCE_REGISTRY_TEMPLATE.csv) (`src_ext_makhzan_candidate_001` for OpenITI MAKHZAN `CC BY-NC-SA 4.0` and `src_ext_bulaq_early_print_candidate_002` for 19th-century Bulaq/Beirut archival imprints) remain strictly gated at `license_status=review_required` and were **neither downloaded nor used for training**. Therefore, the Phase P08 GPU experiment was conducted on an **explicitly labeled synthetic multi-tradition historical benchmark** (`20` documents, `60` pages, `540` approved main lines rendered via PyMuPDF's HarfBuzz + UAX #9 engine with verified 100%-coverage fonts and simulated paper aging, foxing, verso bleed-through, and broken-type dropout). Real historical Arabic OCR remains **blocked on license-approved archival scan acquisition and human philological reviewer sign-off**.

---

## 1. Why `ar_historical_print` Is Strictly Separate from `ar_modern_print`

1. **Printing Technologies & Typefaces:** Historical Arabic imprints span early lead movable type (e.g., 19th-century Bulaq/Cairo and Beirut presses with worn edges and uneven ink transfer) and stone/plate lithography (*taş baskı*), as well as regional Maghrebi pointing conventions.
2. **Archaic & Regional Typography (`ar_historical_print_v1`, `95` chars + `<CTC_BLANK>` = `96` classes):**
   - Extends modern Arabic letters with dotless *rasm* forms (`ٮ` `U+066E`, `ٯ` `U+066F`), Maghrebi *feh* (`ڢ` `U+06A2`) and *qaf* (`ڧ` `U+06A7`), and five-pointed rubric stars (`٭` `U+066D`).
   - Preserves superscript dagger *alef* (`ٰ` `U+0670`, e.g., `هٰذَا`, `ذٰلِكَ`, `رَحْمٰنُ`, `إِبْرٰهِيمُ`), letterpress *tatweel* (`ـ`), visible *harakat*, historical *hamza* spellings (`مسئلة`), and unexpanded classical abbreviations (`اهـ`, `الخ`).
3. **Script $\neq$ Language & Main Text $\neq$ Marginalia:**
   - Arabic script was also used for Ottoman Turkish (`ota`), Persian (`fa`), and Urdu (`ur`). Language is **never** inferred solely from script; every document records verified `language_code == "ar"` and `language_verification_note` inside `p08_historical_document_metadata_v1` ([historical_document_metadata.schema.json](file:///c:/OCR/configs/schemas/historical_document_metadata.schema.json)).
   - Handwritten reader marginalia belongs to HTR profiles (`ar_handwritten` / `ottoman_handwritten`), and `stream="marginalia"` / unresolved `[[...]]` special-token lines (`[[LACUNA]]`, `[[ILLEGIBLE]]`, `[[UNCERTAIN:...]]`) remain preserved in `p04_page_annotations_v1` ground truth while `SplitConfig(allowed_streams=("primary", "footnote"), exclude_special_token_lines=True)` excludes them from CTC training splits.
4. **Non-Destructive Diplomatic Separation:**
   - `text_raw`: Verbatim diplomatic UTF-8 transcription.
   - `text_normalized` (`ar_historical_norm_v1`): Unicode `NFC` + collapsed ASCII spaces only (never modernizes spelling or replaces `ٮ ٯ ڢ ڧ ٭ ٰ`).
   - `text_search`: Strips *harakat* and *tatweel* only.
   - `text_search_historical_folded` ([arabic_unicode.py](file:///c:/OCR/src/unicode_text/arabic_unicode.py)): Opt-in secondary search helper folding unambiguous `ڢ -> ف`, `ڧ/ٯ -> ق`, and `أ/إ/آ -> ا`, while **never** guessing 5-way-ambiguous `ٮ` (`U+066E`) and **never** collapsing `ة/ه` or `ى/ي`.

---

## 2. Phase P08 Architecture & Deliverables

- **Profile & Configs:** [configs/profiles/ar_historical_print.json](file:///c:/OCR/configs/profiles/ar_historical_print.json), [configs/charsets/ar_historical_print_v1.json](file:///c:/OCR/configs/charsets/ar_historical_print_v1.json), [configs/schemas/historical_document_metadata.schema.json](file:///c:/OCR/configs/schemas/historical_document_metadata.schema.json), [configs/training/ar_historical_print_baseline_v1.json](file:///c:/OCR/configs/training/ar_historical_print_baseline_v1.json), [configs/training/ar_historical_print_smoke_v1.json](file:///c:/OCR/configs/training/ar_historical_print_smoke_v1.json), [configs/preprocessing/lines/ar_historical_line_grayscale_contrast.json](file:///c:/OCR/configs/preprocessing/lines/ar_historical_line_grayscale_contrast.json), [configs/preprocessing/lines/ar_historical_line_bleed_adaptive_binarize.json](file:///c:/OCR/configs/preprocessing/lines/ar_historical_line_bleed_adaptive_binarize.json).
- **Transcription Policy & Source Registry:** Section 5 of [docs/transcription_guidelines.md](file:///c:/OCR/docs/transcription_guidelines.md) (`ar_historical_diplomatic_v1`) and [SOURCE_REGISTRY_TEMPLATE.csv](file:///c:/OCR/SOURCE_REGISTRY_TEMPLATE.csv).
- **Governance, Unicode & Audit Modules:** [src/datasets/historical_audit.py](file:///c:/OCR/src/datasets/historical_audit.py), [src/datasets/ar_historical_synthetic_corpus.py](file:///c:/OCR/src/datasets/ar_historical_synthetic_corpus.py), [src/datasets/splitter.py](file:///c:/OCR/src/datasets/splitter.py), [src/datasets/validation.py](file:///c:/OCR/src/datasets/validation.py), [src/unicode_text/arabic_unicode.py](file:///c:/OCR/src/unicode_text/arabic_unicode.py).
- **Stratified Evaluation & Controlled Comparison:** [src/evaluation/metrics.py](file:///c:/OCR/src/evaluation/metrics.py), [src/evaluation/error_analysis.py](file:///c:/OCR/src/evaluation/error_analysis.py), [src/evaluation/historical_comparison.py](file:///c:/OCR/src/evaluation/historical_comparison.py), [scripts/compare_historical_vs_modern_arabic.py](file:///c:/OCR/scripts/compare_historical_vs_modern_arabic.py).

---

## 3. Baseline Synthetic Historical GPU Experiment (`outputs/p08_ar_historical_experiment/`)

- **Hardware / Software:** Windows 11, Python `3.13.16`, PyTorch `2.14.1+cu130`, `NVIDIA GeForce RTX 4060 Laptop GPU` (`8187.5 MiB` VRAM).
- **Dataset (`ar_hist_synth_exp_v0.1.0`):** `20` synthetic documents (`60` pages, `540` approved main lines, `25,533` chars, `3,873` words) across `4` print traditions (`historical_bulaq_naskh`, `lithograph_dense_naskh`, `maghrebi_early_print`, `levant_scholarly_naskh`), `3` damage levels (`low`, `moderate`, `severe`), and `3` vocalization regimes (`absent`, `partial`, `present`), split at document level into `train=378` (`14` docs), `val=81` (`3` docs), `test=81` (`3` docs).
  - **Governance Controls Excluded (`5` records):** unreviewed `src_ext_makhzan_candidate_001` (`review_required`), `ottoman_print` (`ota`) control page, `stream="marginalia"` reader note, and `[[LACUNA]]`/`[[UNCERTAIN:مكتوب]]` damaged line.
  - **Coverage & NFC Audit:** `95/95` `ar_historical_print_v1` characters covered in `train`; `0` non-NFC lines; `0` diacritics metadata mismatches; minimum CTC headroom `2.031x`.
- **Training (`ar_historical_print_baseline_v1`, `8,754,208` params, `pretrained_ocr_weights_used=False`, `init_seed=42`):**
  - Epoch `1`: `train_loss=4.9686`, `train_cer=0.9688`, `val_loss=7.3564`, `val_cer=0.9736`, `val_wer=1.0000`
  - Epoch `83` (**best `val_cer` checkpoint**): `train_loss=0.0661`, `train_cer=0.0038`, `val_loss=0.5086`, `val_cer=0.1151`, `val_wer=0.3671`
- **Validation-Only Preprocessing Tuning (`split="val"`, `81` lines):**
  - `no_preprocessing`: `raw_CER=0.1151 (11.51%)`, `raw_WER=0.3671` (**selected winner**)
  - `ar_historical_line_bleed_adaptive_binarize`: `raw_CER=0.1205 (12.05%)`, `raw_WER=0.3808`
  - `ar_historical_line_grayscale_contrast`: `raw_CER=0.8452 (84.52%)`, `raw_WER=1.0000`
- **Held-Out Test Set (`split="test"`, `81` lines, `3,809` chars, `568` words across `doc_ar_hist_synth_001`, `doc_ar_hist_synth_003`, `doc_ar_hist_synth_011`):**
  - **Raw Diplomatic (`no_preprocessing`):** `micro_cer=0.1523 (15.23%)`, `macro_cer=0.1571`, `micro_wer=0.4560 (45.60%)`, `exact_line_match=2/81 (2.47%)`, `punctuation_detached_raw_wer=0.2919`
  - **Normalized (`ar_historical_norm_v1`, NFC):** `micro_cer=0.1552 (15.52%)`, `micro_wer=0.4560`
  - **Search (`text_search`, diacritic/tatweel-insensitive):** `micro_cer=0.1195 (11.95%)`, `micro_wer=0.2993 (29.93%)`, `punctuation_detached_search_wer=0.1946`
  - **Stratified Breakdown (`test` raw micro CER):**
    - *By Period / Region / Typeface:* `19th_c_early_movable_type_1820_1880` / `cairo_bulaq` / `historical_bulaq_naskh` (`27` lines): `0.1236`; `late_19th_c_maghrebi_print_1880_1920` / `fez_maghreb` / `maghrebi_early_print` (`54` lines): `0.1707`.
    - *By Source:* `src_synth_ar_hist_bulaq_001` (`27` lines): `0.1236`; `src_synth_ar_hist_maghreb_003` (`54` lines): `0.1707`.
    - *By Scan Quality / Damage Level:* `clean_archival_300dpi` / `low` (`54` lines): `0.1526`; `ink_bleed_and_damaged_impression` / `severe` (`27` lines): `0.1517`.
    - *By Diacritic Density:* `dense_gt_0.25` (`43` lines): `0.1331`; `sparse_0.01_to_0.25` (`11` lines): `0.1513`; `unvocalized_0.00` (`27` lines): `0.1927`.
  - **Full-Page RTL Segmentation (`page_ar_hist_synth_001_p01`):** `9/9` lines detected (`delta=0`, `arabic_ottoman_rtl_conservative`), `oracle_crop_cer=0.1085`, `end_to_end_page_cer=0.1381`.
  - **Policy-Consulted Error Gallery (`human_reviewed_error_gallery.md`):** `exact_diplomatic_match=2`, `policy_compliant_nfc_or_spacing_equivalence=0`, `diacritic_or_tatweel_difference_only=6`, `historical_orthographic_or_archaic_variant_confusion=0`, `true_visual_recognition_error=73`.

---

## 4. Controlled Comparison: `ar_historical_print` (P08) vs. `ar_modern_print` (P07)

Evaluated independently on the identical `81` held-out `test` lines (`no_preprocessing`):

| Subset | Lines | `ar_historical_print` Raw CER | `ar_modern_print` Raw CER |
|---|---:|---:|---:|
| **All held-out historical `test` lines** | 81 | **0.1523 (15.23%)** | 0.5356 (53.56%) |
| Lines WITH archaic/Maghrebi chars (`ٮ ٯ ڢ ڧ ٭`) | 53 | **0.1856 (18.56%)** | 0.6395 (63.95%) |
| Lines WITHOUT archaic chars (shared modern vocab) | 28 | **0.0956 (9.56%)** | 0.3591 (35.91%) |

This controlled comparison quantitatively isolates both reasons a modern Arabic model cannot substitute for `ar_historical_print`: (1) `ar_modern_print_v1` (`90` chars) cannot emit historical/Maghrebi code points (`ٮ ٯ ڢ ڧ ٭`), and (2) even on lines with `0` archaic characters, aged paper, verso bleed-through, broken type, and historical phrasing cause a `+26.35` percentage-point CER jump on the modern model.

---

## 5. Reproducible Commands (Windows PowerShell in `c:\OCR`)

```powershell
# 1. Validate source registry
.\.venv\Scripts\python.exe scripts\validate_source_registry.py --registry SOURCE_REGISTRY_TEMPLATE.csv

# 2. Generate the labeled 20-doc (540-line + governance controls) historical Arabic benchmark
.\.venv\Scripts\python.exe scripts\prepare_ar_historical_synthetic_experiment.py --output-dir outputs\p08_ar_historical_experiment --seed 42

# 3. Validate manifest, archaic charset coverage, NFC audit, and historical document metadata
.\.venv\Scripts\python.exe scripts\validate_dataset_manifest.py --manifest outputs\p08_ar_historical_experiment\manifests\ar_historical_print_synth_v0.1.0.json --data-root outputs\p08_ar_historical_experiment --document-metadata outputs\p08_ar_historical_experiment\document_metadata.json --profile ar_historical_print --output-dir outputs\p08_ar_historical_experiment\reports

# 4. Train ar_historical_print CRNN from random initialization on CUDA GPU (train + val only)
.\.venv\Scripts\python.exe scripts\train_line_ocr.py --config configs\training\ar_historical_print_baseline_v1.json --manifest outputs\p08_ar_historical_experiment\manifests\ar_historical_print_synth_v0.1.0.json --data-root outputs\p08_ar_historical_experiment --output-dir outputs\p08_ar_historical_experiment\runs\ar_historical_baseline_v1 --device cuda

# 5. Tune historical preprocessing recipes strictly on val
.\.venv\Scripts\python.exe scripts\evaluate_line_ocr.py --checkpoint outputs\p08_ar_historical_experiment\runs\ar_historical_baseline_v1\best_checkpoint.pt --manifest outputs\p08_ar_historical_experiment\manifests\ar_historical_print_synth_v0.1.0.json --data-root outputs\p08_ar_historical_experiment --document-metadata outputs\p08_ar_historical_experiment\document_metadata.json --split val --compare-recipes no_preprocessing ar_historical_line_grayscale_contrast ar_historical_line_bleed_adaptive_binarize --device cuda --output-dir outputs\p08_ar_historical_experiment\reports\val_tuning

# 6. Run held-out line/page RTL inference, stratified test evaluation + error gallery, and controlled comparison
.\.venv\Scripts\python.exe scripts\predict_line_ocr.py --checkpoint outputs\p08_ar_historical_experiment\runs\ar_historical_baseline_v1\best_checkpoint.pt --profile ar_historical_print --image outputs\p08_ar_historical_experiment\crops\page_ar_hist_synth_001_p01_line_0001.png --device cuda --output-json outputs\p08_ar_historical_experiment\reports\sample_line_prediction.json
.\.venv\Scripts\python.exe scripts\predict_line_ocr.py --checkpoint outputs\p08_ar_historical_experiment\runs\ar_historical_baseline_v1\best_checkpoint.pt --profile ar_historical_print --page-image outputs\p08_ar_historical_experiment\pages\doc_ar_hist_synth_001_p01.png --device cuda --output-json outputs\p08_ar_historical_experiment\reports\sample_page_prediction.json
.\.venv\Scripts\python.exe scripts\evaluate_line_ocr.py --checkpoint outputs\p08_ar_historical_experiment\runs\ar_historical_baseline_v1\best_checkpoint.pt --manifest outputs\p08_ar_historical_experiment\manifests\ar_historical_print_synth_v0.1.0.json --data-root outputs\p08_ar_historical_experiment --document-metadata outputs\p08_ar_historical_experiment\document_metadata.json --split test --preprocessing-recipe no_preprocessing --compare-recipes no_preprocessing ar_historical_line_grayscale_contrast ar_historical_line_bleed_adaptive_binarize --device cuda --output-dir outputs\p08_ar_historical_experiment\reports
.\.venv\Scripts\python.exe scripts\compare_historical_vs_modern_arabic.py --historical-checkpoint outputs\p08_ar_historical_experiment\runs\ar_historical_baseline_v1\best_checkpoint.pt --modern-checkpoint outputs\p07_ar_modern_experiment\runs\ar_modern_baseline_v1\best_checkpoint.pt --historical-manifest outputs\p08_ar_historical_experiment\manifests\ar_historical_print_synth_v0.1.0.json --data-root outputs\p08_ar_historical_experiment --document-metadata outputs\p08_ar_historical_experiment\document_metadata.json --split test --historical-recipe no_preprocessing --modern-recipe no_preprocessing --device cuda --output-dir outputs\p08_ar_historical_experiment\reports\controlled_comparison
```
