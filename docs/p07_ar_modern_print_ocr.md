# MIRAS OCR – Phase P07: Modern Arabic Printed OCR (`ar_modern_print`)

This guide explains **Phase P07** for beginners: how MIRAS OCR extends the custom **CRNN + BiLSTM + CTC** pipeline to **modern printed Arabic (`ar_modern_print`)** while keeping Turkish (`tr_latin_print`) completely untouched, preserving **logical Unicode order** and **diplomatic *harakat*/*tatweel***, and handling **RTL feature ordering** and **bidirectional text** transparently.

> **Honest Scope & Dataset Limitation:** No license-approved real scanned modern Arabic books exist in `c:\OCR\data\` yet. Therefore, the Phase P07 baseline experiment was run on an **explicitly labeled synthetic multi-document corpus** (`20` documents, `60` pages, `540` approved lines rendered via `PyMuPDF`'s built-in **HarfBuzz + UAX #9 Bidi** engine across `Times New Roman`, `Arial`, `Tahoma`, and `Dubai`). This proves end-to-end Arabic shaping, RTL CRNN convergence on GPU, Unicode preservation, and error analysis—**not** production accuracy on real historical or modern paper scans (Master Plan targets `300+` real lines for a prototype and `3,000+` real lines for development).

---

## 1. Beginner Guide: Arabic Unicode, Joining, *Harakat*, and Bidirectional Text

### 1.1. Canonical Base Unicode vs. Visual Contextual Joining (*Ittisal*)
In Arabic script, a letter changes visual shape depending on whether it stands alone or connects to neighbors on its right and/or left—for example, `ع` (`U+0639`):
- **Isolated:** `ع` | **Initial:** `عـ` | **Medial:** `ـعـ` | **Final:** `ـع`

**Critical rule:** UTF-8 stores **only one canonical base code point** (`U+0639`). The font shaper (OpenType / HarfBuzz) computes the visual glyph shape from surrounding joining classes:
1. **Dual-joining (`D`):** Connects on both sides (`ب ت ث ج ح خ س ش ص ض ط ظ ع غ ف ق ك ل م ن ه ي ئ`).
2. **Right-joining (`R`):** Connects only to the preceding letter on the right and breaks connection to the left (`ا أ إ آ د ذ ر ز و ؤ ة ى`).
3. **Non-joining (`U`):** Never connects (`ء`).
4. **Join-causing (*Tatweel* / *Kashida*, `ـ` `U+0640`):** Stretches the baseline between connected letters (`كـتـاب`); preserved verbatim in `text_raw`.
5. **Mandatory *Lam-Alif* Ligature (`لا`, `لأ`, `لإ`, `لآ`):** Rendered visually as one intertwined glyph, but stored in Unicode and predicted by CTC as **two consecutive characters** (`ل` followed by `ا/أ/إ/آ`).

Legacy **Arabic Presentation Forms (`U+FB50–U+FDFF`, `U+FE70–U+FEFF`)** hard-code positional shapes, break search and OpenType mark positioning, and are strictly rejected by `CharacterSet`.

### 1.2. Dots (*I'jam*) vs. Diacritics (*Harakat*) and Combining Classes (`ccc`)
- **Consonant dots (*nuqat* / *i'jam*):** Distinguish letters sharing the same body (*rasm*), such as `ب / ت / ث` or `ج / ح / خ`. Each dotted letter is its own distinct base Unicode code point.
- **Vowel and pronunciation marks (*harakat*):** *Fatha* (`َ` `U+064E`), *damma* (`ُ` `U+064F`), *kasra* (`ِ` `U+0650`), *tanween* (`ً ٌ ٍ`), *shadda* (`ّ` `U+0651`), *sukun* (`ْ` `U+0652`), and *superscript alef* (`ٰ` `U+0670`) are **non-spacing combining marks (`Mn`)** stored **immediately after** their base letter:
  $$\text{"كِتَابٌ"} = [\text{'ك'},\ \text{'ِ'},\ \text{'ت'},\ \text{'َ'},\ \text{'ا'},\ \text{'ب'},\ \text{'ٌ'}]$$
- **Combining-order (`ccc`) trap:** Keyboard input often enters `base + shadda (ccc=33) + fatha (ccc=30)`, whereas Unicode `NFC` puts `fatha (ccc=30)` before `shadda (ccc=33)`. Both look identical on screen, yet raw code-point equality treats them as two edits! `src/unicode_text/arabic_unicode.py` audits `NFC` consistency so annotation-order inconsistencies are flagged separately from visual model errors.

### 1.3. Logical Order vs. Visual Order & Un-Mirrored RTL CRNN Flow
- **Logical order** stores characters in **reading order** (`index 0` = first letter read, which sits on the **physical right** of an Arabic page).
- **Visual order** is the left-to-right `x`-pixel coordinate order on the rendered line.
- **Why images are never mirrored:** Flipping an Arabic scan horizontally creates unreadable mirror-writing (`ك`, `ج`, `؟` backwards). Instead:
  1. The upright line image enters `CRNNBackboneCNN`, producing `T_i = \lfloor W_i / 4 \rfloor` horizontal feature columns `[0 .. T_i - 1]` from left to right.
  2. `apply_reading_direction(..., "rtl")` reverses **only the valid columns `[T_i - 1 .. 0]`** per line, putting the physical right edge at time step `t = 0` while leaving batch right-padding untouched at `[T_i .. T_{\max} - 1]`.
  3. The packed BiLSTM and CTC decoder emit **logical Unicode code points directly** into `text_raw`.

### 1.4. Bidirectional Text (UAX #9), Numerals, and Mixed-Direction Limitations
Under the **Unicode Bidirectional Algorithm (UAX #9)**:
- **Arabic letters** flow right-to-left (`R`).
- **Numbers—both Western (`2026`) and Eastern Arabic-Indic (`١٤٤٧`)—flow visually left-to-right** (most-significant digit on the left) inside an RTL sentence! Because RTL column reversal scans right-to-left, multi-digit numbers arrive at the BiLSTM in reverse visual order (`6, 2, 0, 2` before `2, 0, 2, 6`). Short numbers can be learned within the BiLSTM's bidirectional window, while long unseen numbers remain challenging for single-pass CTC (confirmed in our error analysis: `61/64` held-out test lines with multi-digit runs had at least one digit error).
- **Paired delimiters (`(`, `)`, `«`, `»`)** have `Bidi_Mirrored=Yes`: logical `"("` renders visually on the right of `(2026)` and logical `")"` on the left.
- **Script isolation policy:** `ar_modern_print_v1` (`90` chars + `<CTC_BLANK>`) intentionally forbids Ottoman/Persian/Urdu letters (`پ چ ژ گ ڭ`) and Latin alphabetics (`A–Z`, `a–z`). Mixed-script academic lines with inline Latin words require dedicated Bidi run segmentation in a later phase rather than mixing alphabets.
- **Display caveat:** Plain LTR terminals (`cmd.exe` / PowerShell) often reorder or fail to shape raw Arabic stdout; always inspect outputs in an RTL-aware HTML preview (`rtl_predictions_preview.html` with `dir="rtl"` / `<bdi dir="rtl">`) or a Unicode Bidi-aware editor.

### 1.5. Non-Destructive Normalization Policy (`text_raw` vs. `text_normalized` vs. `text_search`)
- `text_raw`: Verbatim logical UTF-8 transcription / OCR output preserving *harakat*, *tatweel*, *hamza* forms (`ء آ أ ؤ إ ئ ا`), `ة` vs. `ه`, `ى` vs. `ي`, and numerals.
- `text_normalized` (`ar_standard_norm_v1`): Unicode `NFC` + collapsed ASCII spaces/tabs; **still preserves** *harakat*, *tatweel*, `ة`/`ه`, `ى`/`ي`, and *hamza* variants.
- `text_search`: Separate search-only field stripping *harakat* and *tatweel* (plus opt-in `normalize_arabic_alef_variants_for_search` folding `أ إ آ → ا`), while **never** silently merging `ة ↔ ه` or `ى ↔ ي` and **never** overwriting `text_raw`.

---

## 2. Phase P07 Architecture & Reviewer Checklist

- **Profile & Configs:** [configs/profiles/ar_modern_print.json](file:///c:/OCR/configs/profiles/ar_modern_print.json), [configs/charsets/ar_modern_print_v1.json](file:///c:/OCR/configs/charsets/ar_modern_print_v1.json), [configs/training/ar_modern_print_baseline_v1.json](file:///c:/OCR/configs/training/ar_modern_print_baseline_v1.json), [configs/augmentation/rtl_arabic_script_printed_v1.json](file:///c:/OCR/configs/augmentation/rtl_arabic_script_printed_v1.json), [configs/layout/arabic_ottoman_rtl_conservative.json](file:///c:/OCR/configs/layout/arabic_ottoman_rtl_conservative.json).
- **Unicode & Display (`src/unicode_text/`):** [arabic_unicode.py](file:///c:/OCR/src/unicode_text/arabic_unicode.py) (code-point inspection, contextual joining positions, `NFC` combining-mark audit, search-only normalization helpers) and [rtl_display.py](file:///c:/OCR/src/unicode_text/rtl_display.py) (PyMuPDF HarfBuzz + UAX #9 rendering and `dir="rtl"` HTML preview export).
- **P03 RTL Page Segmentation Fix (`src/layout_analysis/connected_components.py`):** Weighted body-glyph scale estimation by component area (preventing dense *harakat*/dots from shrinking `median_body_height_px` on vocalized Arabic pages) and counted contiguous rule bands in `_classify_large_component` (preventing normal connected Arabic words from being misclassified as `TABLE_GRID`).
- **Human Arabic Reviewer Conventions (Approved Defaults for Real Corpus Import):**
  1. Always transcribe every visible *haraka* and *tatweel* verbatim in `text_raw` (`ar_diplomatic_v1`).
  2. Keep `ar_modern_print_v1` strictly isolated to Arabic script; exclude or split lines containing inline Latin citations until Bidi run segmentation is added.
  3. Inspect `dataset_validation_report.md` combining-mark warnings (`shadda` before vowel / non-NFC) and `diacritics_status` (`present`, `partial`, `absent`) mismatches before training.

---

## 3. Baseline Synthetic GPU Experiment Results (`outputs/p07_ar_modern_experiment/`)

- **Hardware / Software:** Windows 11, Python `3.13.16`, PyTorch `2.14.1+cu130`, `NVIDIA GeForce RTX 4060 Laptop GPU` (`8187.5 MiB` VRAM).
- **Dataset (`ar_synth_exp_v0.1.0`):** `20` synthetic docs (`60` pages, `540` approved lines, `23,979` chars, `3,585` words) split at document level into `train=378` (`14` docs), `val=81` (`3` docs), `test=81` (`3` docs); `1` unreviewed candidate page excluded automatically by governance; `90/90` `ar_modern_print_v1` chars covered in `train`; `0` non-NFC lines; minimum CTC headroom `2.018x`.
- **Training Trajectory (`ar_modern_print_baseline_v1`, `8,751,643` params, `pretrained_ocr_weights_used=False`, `init_seed=42`):**
  - Epoch `1`: `train_loss=4.9917`, `train_cer=0.9753`, `val_loss=4.5503`, `val_cer=0.9785`, `val_wer=1.0000`
  - Epoch `72` (**best `val_cer` checkpoint**): `train_loss=0.0809`, `train_cer=0.0048`, `val_loss=0.6112`, `val_cer=0.1380`, `val_wer=0.4221`
- **Validation-Only Preprocessing Tuning (`split="val"`, `81` lines):**
  - `no_preprocessing`: `raw_CER=0.1380 (13.80%)`, `raw_WER=0.4221` (**selected winner**)
  - `ar_modern_line_adaptive_binarize`: `raw_CER=0.1455 (14.55%)`, `raw_WER=0.4353`
  - `ar_modern_line_grayscale_contrast`: `raw_CER=0.1645 (16.45%)`, `raw_WER=0.5272`
- **Held-Out Test Set (`split="test"`, `81` lines, `3,385` chars, `537` words across `doc_ar_synth_007`, `doc_ar_synth_008`, `doc_ar_synth_017`):**
  - **Raw (diacritic-sensitive, `no_preprocessing`):** `micro_cer=0.1217 (12.17%)`, `macro_cer=0.1237`, `micro_wer=0.3203 (32.03%)`, `exact_line_match=2/81 (2.47%)`, `punctuation_detached_raw_wer=0.2011`
  - **Normalized (`ar_standard_norm_v1`, NFC):** `micro_cer=0.1232 (12.32%)`, `micro_wer=0.3203`
  - **Search (diacritic- & tatweel-insensitive, separate metric):** `micro_cer=0.1167 (11.67%)`, `micro_wer=0.2700 (27.00%)`, `punctuation_detached_search_wer=0.1711`
  - **Search (Alef + diacritic-insensitive):** `micro_cer=0.1163 (11.63%)`, `micro_wer=0.2700`
  - **By Vocalization Status:** `absent` (`54` lines) `raw_CER=0.1118` (`search_CER=0.1072`); `present` (`27` lines) `raw_CER=0.1355` (`raw_WER=0.4199`, `search_WER=0.3094`).
  - **By Joining Position:** `isolated` `3.50%`, `initial` `6.63%`, `final` `9.56%`, `medial` `10.75%`.
  - **Preprocessing Comparison on `test`:** `no_preprocessing` (`12.17%`) strongly beat `ar_modern_line_adaptive_binarize` (`27.59%`) and `ar_modern_line_grayscale_contrast` (`56.90%`), confirming that global histogram equalization and hard thresholding amplify grain and break delicate Arabic dots and *harakat* on degraded or unseen fonts.
  - **Full-Page RTL Segmentation (`page_ar_synth_007_p01`):** `9/9` lines detected (`delta=0`, `arabic_ottoman_rtl_conservative`), `oracle_crop_cer=0.1020`, `end_to_end_page_cer=0.1224`.
  - **Sample Held-Out Test Predictions:**
    - *Exact match (`doc_ar_synth_017/line_0006`):* `آثار المكتبة: على الصفحة، لـ / لـ / لـ (23).`
    - *Exact match (`doc_ar_synth_008/line_0001`):* `نسبة النجاح ٩٨٪ (0123456789) - ٠١٢٣٤٥٦٧٨٩.`
    - *Lowest-CER partial match (`CER=0.0164`, 1 digit error):* REF `آثَارُ المَكْتَبَةُ: عَلَى الصَّفْحَةِ، لـٓ / لـٔ / لـٕ (93).` → PRED `آثَارُ المَكْتَبَةُ: عَلَى الصَّفْحَةِ، لـٓ / لـٔ / لـٕ (83).`

---

## 4. Reproducible Commands (Windows PowerShell in `c:\OCR`)

```powershell
# 1. Validate source registry
.\.venv\Scripts\python.exe scripts\validate_source_registry.py --registry SOURCE_REGISTRY_TEMPLATE.csv

# 2. Generate the labeled 20-doc (540-line) synthetic modern Arabic dataset
.\.venv\Scripts\python.exe scripts\prepare_ar_synthetic_experiment.py --output-dir outputs\p07_ar_modern_experiment --seed 42

# 3. Validate manifest, charset coverage, diacritic distribution & NFC combining audit
.\.venv\Scripts\python.exe scripts\validate_dataset_manifest.py --manifest outputs\p07_ar_modern_experiment\manifests\ar_modern_print_synth_v0.1.0.json --data-root outputs\p07_ar_modern_experiment --profile ar_modern_print --output-dir outputs\p07_ar_modern_experiment\reports

# 4. Train CRNN from random initialization on CUDA GPU (train + val only)
.\.venv\Scripts\python.exe scripts\train_line_ocr.py --config configs\training\ar_modern_print_baseline_v1.json --manifest outputs\p07_ar_modern_experiment\manifests\ar_modern_print_synth_v0.1.0.json --data-root outputs\p07_ar_modern_experiment --output-dir outputs\p07_ar_modern_experiment\runs\ar_modern_baseline_v1 --device cuda

# 5. Tune preprocessing recipes strictly on val
.\.venv\Scripts\python.exe scripts\evaluate_line_ocr.py --checkpoint outputs\p07_ar_modern_experiment\runs\ar_modern_baseline_v1\best_checkpoint.pt --manifest outputs\p07_ar_modern_experiment\manifests\ar_modern_print_synth_v0.1.0.json --data-root outputs\p07_ar_modern_experiment --document-metadata outputs\p07_ar_modern_experiment\document_metadata.json --split val --compare-recipes no_preprocessing ar_modern_line_grayscale_contrast ar_modern_line_adaptive_binarize --device cuda --output-dir outputs\p07_ar_modern_experiment\reports\val_tuning

# 6. Run held-out line and full RTL page inference
.\.venv\Scripts\python.exe scripts\predict_line_ocr.py --checkpoint outputs\p07_ar_modern_experiment\runs\ar_modern_baseline_v1\best_checkpoint.pt --profile ar_modern_print --image outputs\p07_ar_modern_experiment\crops\page_ar_synth_007_p01_line_0001.png --device cuda --output-json outputs\p07_ar_modern_experiment\reports\sample_line_prediction.json
.\.venv\Scripts\python.exe scripts\predict_line_ocr.py --checkpoint outputs\p07_ar_modern_experiment\runs\ar_modern_baseline_v1\best_checkpoint.pt --profile ar_modern_print --page-image outputs\p07_ar_modern_experiment\pages\doc_ar_synth_007_p01.png --device cuda --output-json outputs\p07_ar_modern_experiment\reports\sample_page_prediction.json

# 7. Evaluate held-out test split once and export RTL HTML preview
.\.venv\Scripts\python.exe scripts\evaluate_line_ocr.py --checkpoint outputs\p07_ar_modern_experiment\runs\ar_modern_baseline_v1\best_checkpoint.pt --manifest outputs\p07_ar_modern_experiment\manifests\ar_modern_print_synth_v0.1.0.json --data-root outputs\p07_ar_modern_experiment --document-metadata outputs\p07_ar_modern_experiment\document_metadata.json --split test --preprocessing-recipe no_preprocessing --compare-recipes no_preprocessing ar_modern_line_grayscale_contrast ar_modern_line_adaptive_binarize --device cuda --output-dir outputs\p07_ar_modern_experiment\reports
```
