# MIRAS OCR – Final Technical & Academic Project Report (Phases P00–P14)

**Project:** MIRAS OCR — Multilingual, Research-Oriented OCR & HTR System Built from Scratch  
**Date:** December 16, 2026  
**Scope Notice:** All accuracy and runtime figures in this report were measured on **synthetic or rendered open-corpus pipeline-validation datasets** using a single workstation (`NVIDIA GeForce RTX 4060 Laptop GPU`, `8187.5 MiB` VRAM, Windows 11, Python `3.13.16`, PyTorch `2.14.1+cu130`). Real archival Ottoman and Arabic HTR acceptance remains **blocked** pending licensed archival manuscripts and paleographic reviewer sign-off, and `quran_mushaf_future` remains **specialist-locked**.

---

## 1. Abstract & Problem Formulation

Generic off-the-shelf OCR tools conflate scripts, normalize away linguistic distinctions, and rely on opaque pretrained checkpoints. **MIRAS OCR** addresses six distinct printed and handwritten document traditions from scratch (no Tesseract, EasyOCR, PaddleOCR, Kraken, or pretrained `transformers` weights), organizing them under strict profile isolation, diplomatic transcription preservation, and reproducible evaluation:

1. **Modern Turkish Printed (`tr_latin_print`, `Latn`, LTR):** Generic ASCII lowercasing corrupts Turkish dotted `İ` (`U+0130`) $\leftrightarrow$ `i` (`U+0069`) and dotless `I` (`U+0049`) $\leftrightarrow$ `ı` (`U+0131`), changing lexical meaning (*ılık* vs. *ilik*). Historical/classical Turkish prints (e.g., *Risale-i Nur* editions) also preserve circumflex vowels (`â`, `î`, `û`).
2. **Modern Arabic Printed (`ar_modern_print`, `Arab`, RTL):** Arabic script is contextually joined and read right-to-left while stored in logical Unicode order (`0..N-1`). Optional *harakat* (short vowels, *shadda*, *sukun*, *tanween*), *hamza* carriers (`أ إ آ ؤ ئ ء`), *ta marbuta* vs. *ha* (`ة` vs. `ه`), and *alif maqsura* vs. *ya* (`ى` vs. `ي`) carry grammatical and semantic distinctions that naive preprocessing or destructive normalization erases.
3. **Historical Arabic Printed (`ar_historical_print`, `Arab`, RTL):** 19th- and early-20th-century Bulaq movable type, lithographs, and Maghrebi prints introduce ink bleed, worn metal type, superscript dagger *alef* (`ٰ`), Maghrebi pointing (`ڢ`, `ڧ`), dotless *rasm* (`ٮ`, `ٯ`), and marginal catchwords (`stream="marginalia"`). Guessing 5-way ambiguous `ٮ` (`ب/ت/ث/ن/ي`) fabricates text and is forbidden.
4. **Ottoman Turkish Printed (`ottoman_print`, `Arab`, RTL):** Ottoman *matbu* uses Arabic script for *elsine-i selâse* (Turkish, Arabic, Persian vocabulary) with Persian/Ottoman letters (`پ چ ژ گ ڭ ک ی`), *izâfet* *hemze* (`ۀ` / `هٔ`), and edition-dependent *kef* pointing. OCR must output logical Ottoman-script Unicode—never Latin *çevriyazı* or modernized Republican Turkish.
5. **Ottoman Turkish Handwritten HTR (`ottoman_handwritten`, `Arab`, RTL):** Handwriting exhibits writer-specific ligatures and *Rik'a* dot conventions (dashes/carets). Printed weights cannot be assumed to transfer to handwriting, and Ottoman *Rik'a* (`ottoman_rika`) is kept strictly separate from Arabic *Ruq'ah* (`ar_ruqah`).
6. **Historical Arabic Handwritten HTR (`ar_handwritten`, `Arab`, RTL):** Multi-tradition manuscripts (*Naskh*, *Ruq'ah*, *Maghrebi*, *Thuluth*, *Kufic*) require writer-disjoint evaluation, style/tradition metadata separation, and formal adjudication for disputed ground truth.

---

## 2. System Architecture (Phases P00–P13)

```text
[P01 Ingestion: PNG/JPG/TIFF/BMP/PDF, EXIF, native-text detection, SHA-256]
      │
      ▼
[P02 From-Scratch NumPy Preprocessing: luminance grayscale, median/Gaussian, Otsu/adaptive, deskew]
      │
      ▼
[P03 Layout & Segmentation: connected components, projection profiles, stream separation, reading order]
      │
      ▼
[P04 Governance & Annotation: SOURCE_REGISTRY gate, writer/doc-level splits, 2nd-reviewer audit trail]
      │
      ▼
[P05–P11 CRNN + BiLSTM + CTC: upright RTL image -> width-axis reversal -> logical Unicode output]
      │
      ▼
[P12 Search & Export: 4-tier text separation, SQLite FTS5 (trigram + unicode61), JSON/TXT/CSV/HTML]
      │
      ▼
[P13 Local Workstation: 127.0.0.1:8780 REST API (src/api/) + 4-tab Web UI (interface/)]
```

### Key Architectural Guarantees
- **Un-mirrored RTL Sequence Modeling:** Page and line images are never horizontally flipped (which would mirror Arabic glyphs). After CNN feature extraction, the width sequence is reversed inside the model (`src/model/sequence.py`) for `rtl` profiles so BiLSTM + CTC emits characters in logical reading order (`0..N-1`).
- **Four-Tier Diplomatic vs. Search Separation (`p12_multiscript_norm_v1`):**
  - `text_raw`: Verbatim diplomatic output (`initial_ocr_text_raw` preserved separately across human edits).
  - `text_normalized`: Canonical Unicode `NFC` + horizontal ASCII whitespace collapse.
  - `text_search_strict`: Turkish `I->ı`/`İ->i` folding; Arabic/Ottoman *harakat* & *tatweel* stripping (`ة != ه`, `ى != ي`).
  - `text_search_broad`: Opt-in folding (Turkish circumflexes; Arabic `أ/إ/آ -> ا`; historical `ڢ -> ف`, `ڧ/ٯ -> ق`; Ottoman `ک -> ك`, `ی -> ي`, `ۀ/ہ/ھ -> ه`) while preserving `پ چ ژ گ ڭ` and never guessing `ٮ`.
- **Hybrid SQLite FTS5 Indexing (`src/search/`):** Combines `lines_fts_trigram` (`tokenize='trigram case_sensitive 1'`, supporting Arabic clitics such as `"كتاب"` inside `"وَالْكِتَابُ"` and exact Turkish `I/ı`) with `lines_fts_tokens` (`unicode61 remove_diacritics 0`), exact short-query fallback (`INSTR`), and Python span verification.
- **HarfBuzz-Safe HTML Highlighting (`src/export/html_exporter.py`):** `<mark class="miras-hit">` uses only `background-color` (`padding: 0; margin: 0; border: 0;`) and extends spans over trailing `Mn` combining marks so contextual Arabic shaping is never broken.
- **Windows PyTorch CUDA Teardown Fix (`scripts/train_line_ocr.py`):** Reproduction during P14 confirmed that PyTorch `2.14.1+cu130` cuDNN `nn.LSTM` backward contexts trigger Windows exception `0xC0000409` (`3221226505`) during native `DLL_PROCESS_DETACH` *after* `main()` saves valid checkpoints and returns `0`. Flushing logs/stdio, synchronizing CUDA, and exiting cleanly via Win32 `TerminateProcess` inside `if __name__ == "__main__":` achieves deterministic exit code `0` without altering model math or in-process `pytest` behavior.

---

## 3. Experimental Results (Measured from Existing Reports)

> **Reminder:** All metrics below are measured on **held-out test splits** of synthetic or rendered open-corpus pipeline-validation datasets (`is_real_archival_evaluation = false`).

### 3.1 Baseline (P06–P11) and V2 Rendered Open-Corpus (P13) Evaluation

| Report | Profile | Split | Lines | micro CER | micro WER | Exact-Line Rate | Scope |
|---|---|---|---:|---:|---:|---:|---|
| `p06_tr_latin_experiment/reports/evaluation_report.json` | `tr_latin_print` | `test` | 32 | `0.3465` | `0.6302` | `0.0000` | Synthetic baseline (small 12-doc corpus) |
| `p07_ar_modern_experiment/reports/evaluation_report.json` | `ar_modern_print` | `test` | 81 | `0.1217` | `0.3203` | `0.0247` | Synthetic baseline (20-doc HarfBuzz) |
| `p08_ar_historical_experiment/reports/evaluation_report.json` | `ar_historical_print` | `test` | 81 | `0.1523` | `0.4560` | `0.0247` | Synthetic baseline (20-doc aged/archaic) |
| `p09_ottoman_print_experiment/reports/evaluation_report.json` | `ottoman_print` | `test` | 81 | `0.0802` | `0.3085` | `0.0370` | Synthetic baseline (20-doc *matbu*) |
| `p10_ottoman_htr_experiment/reports/evaluation_report.json` | `ottoman_handwritten` | `test` | 80 | `0.0233` | `0.1010` | `0.3250` | Synthetic pseudo-HTR (12-writer) |
| `p11_ar_handwritten_experiment/reports/evaluation_report.json` | `ar_handwritten` | `test` | 128 | `0.0863` | `0.2766` | `0.0000` | Synthetic pseudo-HTR (15-writer) |
| `p13_tr_latin_v2_corpus/reports/test_eval/evaluation_report.json` | `tr_latin_print` | `test` | 2,320 | `0.0461` | `0.1215` | `0.6716` | Rendered open corpus (`crnn_print_v2`) |
| `p13_tr_latin_v2_1_corpus/reports/test_eval/evaluation_report.json` | `tr_latin_print` | `test` | 3,305 | `0.0301` | `0.1044` | `0.7631` | Rendered open corpus (`v2.1`, expanded charset) |
| `p13_ottoman_v2_corpus/runs/ottoman_print_v2_large/eval_test/evaluation_report.json` | `ottoman_print` | `test` | 3,123 | `0.0134` | `0.0521` | `0.8345` | Rendered open corpus (`crnn_rtl_print_v2`) |

### 3.2 Descriptive Cross-Profile Non-Transfer Summary

*(Separate models trained on different synthetic splits; see controlled `compare_*.py` scripts for same-data non-transfer audits.)*

| Comparison | Profile A | Profile B | micro CER A | micro CER B | Delta (B − A) |
|---|---|---|---:|---:|---:|
| `P07_vs_P08` | `ar_modern_print` | `ar_historical_print` | `0.1217` | `0.1523` | `+0.0306` |
| `P07_vs_P09` | `ar_modern_print` | `ottoman_print` | `0.1217` | `0.0802` | `-0.0415` |
| `P08_vs_P09` | `ar_historical_print` | `ottoman_print` | `0.1523` | `0.0802` | `-0.0720` |
| `P07_vs_P11` | `ar_modern_print` | `ar_handwritten` | `0.1217` | `0.0863` | `-0.0354` |
| `P08_vs_P11` | `ar_historical_print` | `ar_handwritten` | `0.1523` | `0.0863` | `-0.0659` |

### 3.3 Selected Ablation Findings (Validation CER from `run_metadata.json`)

- **Augmentation vs. No Augmentation (Synthetic HTR):** In `ottoman_handwritten` (45 epochs), `ottoman_htr_noaug_v1` achieved `best_val_cer = 0.2932` vs. `0.1318` for `ottoman_htr_baseline_v1` (`rtl_arabic_script_handwritten_v1`), confirming conservative geometric/stroke augmentation substantially reduces validation overfitting on small synthetic writer sets. In `ar_handwritten` (40 epochs), `ar_htr_noaug_v1` (`0.2107`) vs. `ar_htr_baseline_v1` (`0.1555`) showed the same trend, while `ar_htr_small_v1` reached `0.1039` on that specific split.
- **Preprocessing Recipe Ablation (`ar_handwritten`):** `ar_htr_grayscale_contrast_v1` (`ar_htr_line_grayscale_contrast` recipe) recorded `best_val_cer = 0.2409` vs. `0.1555` for `ar_htr_baseline_v1` (`no_preprocessing`), demonstrating that aggressive contrast/preprocessing recipes must never be enabled by default without validation evidence.
- **Model Capacity & Corpus Scale (`tr_latin_print` & `ottoman_print`):** Scaling from tiny baseline corpora (`tr_latin_print_baseline_v1` val CER `0.3421`; `ottoman_print_baseline_v1` val CER `0.0563`) to multi-font rendered open corpora with Res-CRNN v2 (`tr_latin_print_v2_1_large` val CER `0.0136`, test CER `0.0301`; `ottoman_print_v2_large` val CER `0.0131`, test CER `0.0134`) yielded large gains on printed text, while remaining strictly rendered-corpus validation.

---

## 4. Runtime, Throughput & Peak VRAM Benchmarks

Measured via `scripts/run_p14_system_benchmark.py` (`outputs/p14_system_verification/p14_system_benchmark.json`) on trained P06–P11 baseline checkpoints (20 repeats for batch=1 line inference, 3 repeats after warm-up for full-page pipeline `P01 -> P02 -> P03 -> CRNN -> P12`):

### 4.1 Single-Line Inference (CPU vs. CUDA RTX 4060 Laptop GPU)

| Profile | CPU Median (ms) | CPU Lines/s (b=1 / b=16) | CUDA Median (ms) | CUDA Lines/s (b=1 / b=16) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| `tr_latin_print` | `33.789` | `29.60 / 47.77` | `18.106` | `55.23 / 299.93` | `303.80` |
| `ar_modern_print` | `35.503` | `28.17 / 42.88` | `17.228` | `58.05 / 348.95` | `302.54` |
| `ar_historical_print` | `47.746` | `20.94 / 38.68` | `18.173` | `55.03 / 310.84` | `302.57` |
| `ottoman_print` | `38.047` | `26.28 / 42.11` | `17.072` | `58.57 / 312.92` | `302.66` |
| `ottoman_handwritten` | `32.482` | `30.79 / 42.83` | `15.716` | `63.63 / 298.65` | `302.67` |
| `ar_handwritten` | `31.498` | `31.75 / 44.92` | `16.217` | `61.67 / 316.71` | `302.54` |

### 4.2 Full-Page End-to-End Pipeline (`P01 -> P02 -> P03 -> CRNN -> P12`, 2-line synthetic page)

| Profile | CPU Total (ms) | CPU Pages/s | CUDA Total (ms) | CUDA Pages/s | CUDA Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| `tr_latin_print` | `160.747` | `6.221` | `62.292` | `16.053` | `182.82` |
| `ar_modern_print` | `172.629` | `5.793` | `64.345` | `15.541` | `179.10` |
| `ar_historical_print` | `176.654` | `5.661` | `60.132` | `16.630` | `179.13` |
| `ottoman_print` | `150.605` | `6.640` | `62.906` | `15.897` | `179.22` |
| `ottoman_handwritten` | `142.456` | `7.020` | `62.422` | `16.020` | `179.23` |
| `ar_handwritten` | `149.517` | `6.688` | `57.482` | `17.397` | `179.10` |

Stage breakdown on CUDA shows `p01_ingestion` (~2.4–2.5 ms), `p02_preprocess_timing_only` (~2.3–2.9 ms), `p03_layout` (~18.1–25.8 ms), `crnn_recognition` (~27.0–29.0 ms), and `p12_index_export` (~4.1–4.5 ms). Batching (`b=16`) yields a `6.1x–8.1x` throughput gain over CPU (`298.65–348.95` lines/s vs. `38.68–47.77` lines/s).

---

## 5. System Verification, Governance & Real-Corpus Blockers

Automated audits recorded in `outputs/p14_system_verification/p14_system_benchmark.json`:
- **Dependency Lock Audit (`requirements.txt`):** `PASS` — `torch==2.14.1+cu130`, `numpy==2.5.5`, `pillow==13.0.0`, `PyMuPDF==1.28.2`, `pytest==9.2.0`; zero forbidden OCR packages (`pytesseract`, `easyocr`, `paddleocr`, `kraken`, `transformers`).
- **Source Governance Audit (`SOURCE_REGISTRY_TEMPLATE.csv`):** `PASS` — 20 registered sources (`8 approved`, `11 review_required`, `1 restricted`); non-approved sources blocked from training and default indexing; `quran_mushaf_future` confirmed locked.
- **Workspace Hygiene Audit:** `PASS` — `0` tracked `.pt/.sqlite/.db` files, `0` tracked files > 5 MiB, `data/raw/` absent/untouched.
- **CLI Self-Test Sweep:** `PASS` — All 27 phase CLI `--self-test` scripts (plus `run_p14_system_benchmark.py --self-test`) exited with code `0`.

### Explicit Real-Corpus Blockers & Roadmap for Archival Deployment
1. **Archival HTR & Historical Print Clearance:** External collections (`OpenITI MAKHZAN`, `AraMS-28k`, `KHATT`, `APTI`, Bulaq/Istanbul imprints) remain at `license_status = review_required` until license terms, per-document print/manuscript metadata, and paleographic style labels (`ottoman_rika` vs. `ar_ruqah`, etc.) are signed off by domain reviewers.
2. **Specialist Quran/Mushaf Profile (`quran_mushaf_future`):** Remains locked from general training and indexing until dedicated Uthmani orthography rules, diacritic-preservation policy, and specialist validation datasets exist.
3. **Deployment Roadmap:** (a) Clear archival source licenses in `SOURCE_REGISTRY_TEMPLATE.csv`; (b) double-annotate and reviewer-verify archival line crops using `scripts/run_annotation_tool.py` or the P13 workstation; (c) evaluate held-out writer/document-disjoint CER/WER per style; (d) keep confidence outputs labeled as uncalibrated assistive scores.
