# MIRAS OCR – Phase P09: Ottoman Turkish Printed OCR (`ottoman_print`)

This guide documents **Phase P09** (`ottoman_print`): a dedicated from-scratch OCR profile for **Ottoman Turkish printed (*matbu*)** books, official publications, legal compendia, and periodicals (`language_code="ota"`, `script_code="Arab"`, `reading_direction="rtl"`, `text_modality="printed"`).

> **Honest Scope, Real-Corpus Status & Blocker:** No license-approved real Ottoman *matbu* book/periodical scans or Ottomanist-reviewed ground truth exist in `c:\OCR\data\` yet. External candidate collections registered in [SOURCE_REGISTRY_TEMPLATE.csv](file:///c:/OCR/SOURCE_REGISTRY_TEMPLATE.csv) (`src_ext_makhzan_ottoman_candidate_001` for the OpenITI MAKHZAN Ottoman subset under `CC BY-NC-SA 4.0`, and `src_ext_istanbul_matbu_archive_candidate_002` for 19th–early-20th-century Istanbul *Matbaa-i Âmire* / periodical archival scans) remain strictly gated at `license_status=review_required` and were **neither downloaded nor used for training**. Therefore, the Phase P09 GPU baseline and cross-profile benchmark were executed on an **explicitly labeled synthetic multi-tradition Ottoman *matbu* corpus** (`20` documents, `60` pages, `540` approved primary lines rendered via PyMuPDF's HarfBuzz + UAX #9 engine with verified `100%`-coverage fonts and simulated paper aging, foxing, and verso bleed-through). Real archival Ottoman *matbu* OCR remains **blocked pending approved corpus acquisition and Ottoman specialist ground-truth sign-off**.

---

## 1. Beginner Guide: Why OCR, Transcription, Transliteration, and Modernization Are Different Tasks

Beginners working on Ottoman Turkish documents often confuse four completely distinct operations. Keeping them strictly separated is a core design invariant of MIRAS OCR:

1. **OCR (Optical Character Recognition — *What glyphs are printed on the page?*):**
   - Converts pixel patterns of a printed line image into **Ottoman Arabic-script Unicode** in logical reading order (`مَكْتَبِ سُلْطَانِى`).
   - An OCR model only observes visual ink shapes; it must **never** guess unseen vowels or convert the output into Latin letters.
2. **Transcription (Diplomatic vs. Normalized — *How is that same script recorded digitally?*):**
   - **Diplomatic transcription (`text_raw`, `ottoman_diplomatic_v1`):** Records the exact printed characters, spelling, diacritics, *tatweel*, numerals, and foundry variants of a specific edition (`ك` vs. `ک`, `ی` vs. `ي`, `ه` vs. `ة` vs. `ۀ` vs. `هٔ`, unpointed `ك` vs. explicitly pointed `گ`/`ڭ`).
   - **Normalized transcription (`text_normalized`, `ottoman_norm_v1`):** Applies deterministic Unicode `NFC` + horizontal ASCII whitespace collapsing while **preserving** every Ottoman letter, *haraka*, *tatweel*, and typographic distinction.
3. **Transliteration / Romanization (*Çevriyazı* — *How is Ottoman script mapped into Latin letters?*):**
   - Maps Ottoman Arabic-script text into Latin script (either scholarly transliteration such as *Mekteb-i Sulṭānī* or modern-alphabet Turkish reading *Mekteb-i Sultânî*).
   - **Why OCR must NOT output Latin directly:** Ottoman orthography writes many short Turkish vowels defectively and maps multiple phonemes onto single Arabic-script letters (`و` = *o, ö, u, ü, v, û*; `ی` = *ı, i, y, î*; unpointed `ك` = *k, g, ğ, ŋ, y*). The exact same printed glyphs `اولمق` can mean *olmak* ("to become") or *ölmek* ("to die"), and `كورمك` can mean *görmek* ("to see") or *kürek*/*gevrek* depending on sentence semantics. Forcing a line-level OCR model to emit Latin forces it to hallucinate unseen phonemes from context rather than faithfully read the page. Therefore, Latin transliteration must be a **separate downstream NLP/scholarly step**, never the raw OCR output.
4. **Modernization (*Sadeleştirme* / Intralingual Translation — *How would a modern Turkish speaker phrase this?*):**
   - Replaces historical Ottoman vocabulary and grammar (*Mekteb-i Sultânî'de tedrîsât icrâ olundu*) with contemporary Republican Turkish (*Galatasaray Lisesi'nde öğretim yapıldı*). Modernization alters meaning, style, and historical evidence and has no place inside OCR recognition.

---

## 2. Script & Orthography Audit (`ottoman_arabic_print_v1`, `v1.1.0`)

1. **Why `ottoman_print` Is Not `ar_modern_print` or `ar_historical_print`:**
   - **Vocabulary & Phonology (*Elsine-i Selâse*):** Ottoman *matbu* mixes native Turkish agglutinative morphology (front/back harmony reflected in `ط ص ق غ` vs. `ت س ك گ`), Persian *izâfet* and loanwords (`پ چ ژ گ`), and Arabic loanwords (`معارف`, `مثلاً`, `معنٰی`).
   - **Ottoman/Persian Letter Inventory (`110` chars + `<CTC_BLANK>` = `111` classes):** Preserves `پ` (`U+067E`), `چ` (`U+0686`), `ژ` (`U+0698`), `گ` (`U+06AF`), `ڭ` (`U+06AD`, *sağır kef*/*nef*), `ک` (`U+06A9`), `ی` (`U+06CC`), `ۀ` (`U+06C0`), `ہ` (`U+06C1`), `ھ` (`U+06BE`), and the five-pointed footnote/section rubric star `٭` (`U+066D`) added in `v1.1.0` ([ottoman_arabic_print_v1.json](file:///c:/OCR/configs/charsets/ottoman_arabic_print_v1.json)).
   - **Three Numeral Sets:** Supports Eastern Arabic-Indic (`٠-٩`), Extended Arabic-Indic (`۰-۹`, `U+06F0..U+06F9`), and Western (`0-9`) digits verbatim.
   - **Font Glyph Coverage Discovery:** Programmatic inspection of `C:\Windows\Fonts` via PyMuPDF HarfBuzz proved `times.ttf`, `timesbd.ttf`, `tahoma.ttf`, `calibri.ttf`, and `arial.ttf` have `100%` (`110/110`) coverage, whereas `DUBAI-REGULAR.TTF` is missing `ڭ` (`U+06AD`) and `ۀ` (`U+06C0`) and is strictly excluded from Ottoman rendering.
   - **Unicode `NFC` Izâfet Trap (`ہ + ٔ -> ۂ`):** Under Unicode `NFC`, `ۀ` (`U+06C0`) and `هٔ` (`U+0647 + U+0654`) both remain distinct and valid, whereas `ہ` (`U+06C1`) + combining hamza above (`U+0654`) canonicalizes to `ۂ` (`U+06C2`), which lies outside `ottoman_arabic_print_v1`. [ottoman_audit.py](file:///c:/OCR/src/datasets/ottoman_audit.py) explicitly flags this trap.

2. **Non-Destructive Derived Fields (`text_raw` vs. Search Helpers):**
   - `text_raw`: Verbatim diplomatic Ottoman-script output.
   - `text_normalized` (`ottoman_norm_v1`): Unicode `NFC` + collapsed ASCII horizontal whitespace only.
   - `text_search`: Strips *harakat*, combining hamza marks, and *tatweel* only.
   - `text_search_ottoman_canonical_folded` ([arabic_unicode.py](file:///c:/OCR/src/unicode_text/arabic_unicode.py)): Opt-in search helper folding cross-edition typographic code points (`ک->ك`, `ی->ي`, `ۀ/ہ/ھ->ه`, `أ/إ/آ->ا`) while **never** folding `پ چ ژ گ ڭ`, `ة/ه`, or `ى/ي`.

---

## 3. Phase P09 Architecture & Deliverables

- **Profile, Charset & Configs:** [configs/profiles/ottoman_print.json](file:///c:/OCR/configs/profiles/ottoman_print.json), [configs/charsets/ottoman_arabic_print_v1.json](file:///c:/OCR/configs/charsets/ottoman_arabic_print_v1.json) (`v1.1.0`), [configs/schemas/ottoman_print_document_metadata.schema.json](file:///c:/OCR/configs/schemas/ottoman_print_document_metadata.schema.json), [configs/training/ottoman_print_baseline_v1.json](file:///c:/OCR/configs/training/ottoman_print_baseline_v1.json), [configs/training/ottoman_print_smoke_v1.json](file:///c:/OCR/configs/training/ottoman_print_smoke_v1.json), [configs/preprocessing/lines/ottoman_print_line_grayscale_contrast.json](file:///c:/OCR/configs/preprocessing/lines/ottoman_print_line_grayscale_contrast.json), [configs/preprocessing/lines/ottoman_print_line_adaptive_binarize.json](file:///c:/OCR/configs/preprocessing/lines/ottoman_print_line_adaptive_binarize.json).
- **Transcription Guideline & Source Registry:** Section 6 of [docs/transcription_guidelines.md](file:///c:/OCR/docs/transcription_guidelines.md) (`ottoman_diplomatic_v1`) and [SOURCE_REGISTRY_TEMPLATE.csv](file:///c:/OCR/SOURCE_REGISTRY_TEMPLATE.csv).
- **Unicode, Provenance & Corpus Modules:** [src/unicode_text/arabic_unicode.py](file:///c:/OCR/src/unicode_text/arabic_unicode.py), [src/datasets/ottoman_audit.py](file:///c:/OCR/src/datasets/ottoman_audit.py), [src/datasets/ottoman_synthetic_corpus.py](file:///c:/OCR/src/datasets/ottoman_synthetic_corpus.py), [src/datasets/validation.py](file:///c:/OCR/src/datasets/validation.py), [scripts/prepare_ottoman_synthetic_experiment.py](file:///c:/OCR/scripts/prepare_ottoman_synthetic_experiment.py).
- **Specialist Evaluation & Cross-Profile Comparison:** [src/evaluation/metrics.py](file:///c:/OCR/src/evaluation/metrics.py), [src/evaluation/error_analysis.py](file:///c:/OCR/src/evaluation/error_analysis.py), [src/evaluation/ottoman_analysis.py](file:///c:/OCR/src/evaluation/ottoman_analysis.py), [scripts/evaluate_line_ocr.py](file:///c:/OCR/scripts/evaluate_line_ocr.py), [scripts/compare_ottoman_vs_arabic_profiles.py](file:///c:/OCR/scripts/compare_ottoman_vs_arabic_profiles.py).

---

## 4. Baseline Synthetic Ottoman *Matbu* GPU Experiment (`outputs/p09_ottoman_print_experiment/`)

- **Hardware / Software:** Windows 11, Python `3.13.16`, PyTorch `2.14.1+cu130`, `NVIDIA GeForce RTX 4060 Laptop GPU` (`8187.5 MiB` VRAM).
- **Dataset (`ottoman_print_synth_exp_v0.1.0`):** `20` synthetic Ottoman *matbu* documents (`60` pages, `540` approved main lines, `31,653` chars, `4,775` words) across `4` print periods/traditions (`tanzimat_matbu_1839_1876`, `hamidian_book_print_1876_1908`, `second_constitutional_press_1908_1922`, `late_ottoman_lexicon_litho_1895_1928`), `3` pointing regimes (`classical_unpointed_kef`, `mixed_transitional_matbu`, `late_ottoman_explicit_gef_nef`), and `3` damage levels (`low`, `moderate`, `severe`), partitioned at document level into `train=378` (`14` docs), `val=81` (`3` docs), `test=81` (`3` docs).
  - **Governance Controls Excluded (`7` records):** unreviewed `src_ext_makhzan_ottoman_candidate_001` (`review_required`), `ottoman_handwritten` Rik'a control, `ar_historical_print` Arabic control, `stream="marginalia"` line, `[[LACUNA]]`/`[[UNCERTAIN:مكتوب]]` damaged line, and `pending_review` unapproved line.
  - **Coverage & NFC Audit:** `110/110` `ottoman_arabic_print_v1.1.0` characters covered in `train`; `0` non-NFC lines; `0` diacritics metadata mismatches; minimum CTC headroom `2.095x`.
- **Training (`ottoman_print_baseline_v1`, `8,761,903` params, `pretrained_ocr_weights_used=False`, `init_seed=42`):**
  - Epoch `1`: `train_loss=5.0152`, `train_cer=0.9717`, `val_loss=4.8002`, `val_cer=0.9702`, `val_wer=1.0000`
  - Epoch `69` (**best `val_cer` checkpoint**): `train_loss=0.0302`, `train_cer=0.0026`, `val_loss=0.2329`, `val_cer=0.0563`, `val_wer=0.1881`
- **Validation-Only Preprocessing Tuning (`split="val"`, `81` lines):**
  - `no_preprocessing`: `raw_CER=0.0563 (5.63%)`, `raw_WER=0.1881` (**selected winner**)
  - `ottoman_print_line_adaptive_binarize`: `raw_CER=0.0645 (6.45%)`, `raw_WER=0.2006`
  - `ottoman_print_line_grayscale_contrast`: `raw_CER=0.8377 (83.77%)`, `raw_WER=1.0290`
- **Held-Out Test Set (`split="test"`, `81` lines, `4,400` chars, `726` words across `doc_ota_print_synth_008`, `doc_ota_print_synth_015`, `doc_ota_print_synth_018`):**
  - **Raw Diplomatic (`no_preprocessing`):** `micro_cer=0.0802 (8.02%)`, `macro_cer=0.0778`, `micro_wer=0.3085 (30.85%)`, `exact_line_match=3/81 (3.70%)`, `punctuation_detached_raw_wer=0.2084`
  - **Normalized (`ottoman_norm_v1`, NFC):** `micro_cer=0.0802 (8.02%)`, `micro_wer=0.3085`
  - **Search (`text_search`, diacritic/tatweel-insensitive):** `micro_cer=0.0473 (4.73%)`, `micro_wer=0.1501 (15.01%)`, `punctuation_detached_search_wer=0.1081`
  - **Search (`search_ottoman_canonical_folded`):** `micro_cer=0.0465 (4.65%)`, `micro_wer=0.1474 (14.74%)`
  - **Latin Transliteration Leakage:** `0/81` lines (`0.00%`).
  - **Stratified Breakdown (`test` raw micro CER):**
    - *By Book / Period / Typeface:* `doc_ota_print_synth_008` (`late_ottoman_lexicon_litho_1895_1928` / `matbu_pointed_reform_lithograph`, `27` lines): `0.0571`; `doc_ota_print_synth_018` (`hamidian_book_print_1876_1908` / `matbu_nesih_book_bold`, `27` lines): `0.0874`; `doc_ota_print_synth_015` (`second_constitutional_press_1908_1922` / `matbu_newspaper_compact`, `27` lines): `0.0929`.
    - *By Orthographic Pointing Regime:* `late_ottoman_explicit_gef_nef` (`54` lines): `0.0762`; `mixed_transitional_matbu` (`27` lines): `0.0874`.
    - *By Diacritic Density:* `unvocalized_0.00` (`27` lines): `0.0571`; `dense_gt_0.25` (`28` lines): `0.0733`; `sparse_0.01_to_0.25` (`26` lines): `0.1098`.
  - **Ottoman-Specific Character Error Rates (`test`):** `پ` `0.00%` (`14`), `چ` `0.00%` (`46`), `ژ` `3.03%` (`33`), `گ` `7.50%` (`40`), `ڭ` `0.00%` (`28`), `ک` `2.86%` (`35`), `ی` `2.60%` (`77`), `ۀ` `12.50%` (`8`), `ہ` `2.75%` (`109`), `ھ` `0.00%` (`1`), `٭` `8.82%` (`34`).
  - **Full-Page RTL Segmentation (`page_ota_print_synth_008_p01`):** `9/9` lines detected (`delta=0`, `arabic_ottoman_rtl_conservative`), `oracle_crop_cer=0.0671`, `end_to_end_page_cer=0.0828`.
  - **Policy-Consulted Error Gallery (`human_reviewed_ottoman_error_gallery.md`):** `exact_diplomatic_match=3`, `policy_compliant_nfc_or_spacing_equivalence=0`, `diacritic_or_tatweel_difference_only=9`, `ottoman_typographic_or_orthographic_encoding_variant=0`, `true_visual_recognition_error=69`.

---

## 5. Controlled Cross-Profile Comparison: `ottoman_print` (P09) vs. `ar_modern_print` (P07) & `ar_historical_print` (P08)

Evaluated independently on the identical `81` held-out Ottoman `test` lines (`no_preprocessing`):

| Model Profile | Vocab Size | Raw Micro CER | Raw Micro WER | Exact Match | Search Micro CER |
|---|---:|---:|---:|---:|---:|
| **`ottoman_print` (P09)** | **110** | **0.0802 (8.02%)** | **0.3085 (30.85%)** | **3/81** | **0.0473 (4.73%)** |
| `ar_modern_print` (P07) | 90 | 0.7634 (76.34%) | 0.9614 (96.14%) | 0/81 | 0.7490 (74.90%) |
| `ar_historical_print` (P08) | 95 | 0.7205 (72.05%) | 0.9463 (94.63%) | 0/81 | 0.7085 (70.85%) |

- **OOV vs. Linguistic/Visual Shift Breakdown:**
  - On the `76` lines containing Ottoman-only OOV characters (`٭ پ چ ژ ک ڭ گ ھ ۀ ہ ی ۰–۹`), `ottoman_print` achieved `0.0788` CER vs. `0.7636` (`ar_modern_print`) and `0.7212` (`ar_historical_print`).
  - Even on the `5` lines sharing only the common Arabic character inventory, `ottoman_print` achieved `0.0987` CER vs. `0.7611` (`ar_modern_print`) and `0.7102` (`ar_historical_print`), confirming that Arabic OCR models fail on Ottoman Turkish morphology, word patterns, and *matbu* typography even without OOV characters.

---

## 6. Reproducible Commands (Windows PowerShell in `c:\OCR`)

```powershell
# 1. Validate source registry
.\.venv\Scripts\python.exe scripts\validate_source_registry.py --registry SOURCE_REGISTRY_TEMPLATE.csv

# 2. Generate the labeled 20-doc (540-line + 7 governance controls) synthetic Ottoman matbu benchmark
.\.venv\Scripts\python.exe scripts\prepare_ottoman_synthetic_experiment.py --output-dir outputs\p09_ottoman_print_experiment --seed 42

# 3. Validate manifest, 110/110 charset coverage, NFC audit, and Ottoman document metadata
.\.venv\Scripts\python.exe scripts\validate_dataset_manifest.py --manifest outputs\p09_ottoman_print_experiment\manifests\ottoman_print_synth_v0.1.0.json --data-root outputs\p09_ottoman_print_experiment --document-metadata outputs\p09_ottoman_print_experiment\document_metadata.json --profile ottoman_print --output-dir outputs\p09_ottoman_print_experiment\reports

# 4. Train ottoman_print CRNN from random initialization on CUDA GPU (train + val only)
.\.venv\Scripts\python.exe scripts\train_line_ocr.py --config configs\training\ottoman_print_baseline_v1.json --manifest outputs\p09_ottoman_print_experiment\manifests\ottoman_print_synth_v0.1.0.json --data-root outputs\p09_ottoman_print_experiment --output-dir outputs\p09_ottoman_print_experiment\runs\ottoman_print_baseline_v1 --device cuda

# 5. Tune line preprocessing recipes strictly on val
.\.venv\Scripts\python.exe scripts\evaluate_line_ocr.py --checkpoint outputs\p09_ottoman_print_experiment\runs\ottoman_print_baseline_v1\best_checkpoint.pt --manifest outputs\p09_ottoman_print_experiment\manifests\ottoman_print_synth_v0.1.0.json --data-root outputs\p09_ottoman_print_experiment --document-metadata outputs\p09_ottoman_print_experiment\document_metadata.json --split val --compare-recipes no_preprocessing ottoman_print_line_grayscale_contrast ottoman_print_line_adaptive_binarize --device cuda --output-dir outputs\p09_ottoman_print_experiment\reports\val_tuning

# 6. Run held-out line and full RTL page inference
.\.venv\Scripts\python.exe scripts\predict_line_ocr.py --checkpoint outputs\p09_ottoman_print_experiment\runs\ottoman_print_baseline_v1\best_checkpoint.pt --profile ottoman_print --image outputs\p09_ottoman_print_experiment\crops\page_ota_print_synth_018_p01_line_0001.png --device cuda --output-json outputs\p09_ottoman_print_experiment\reports\sample_line_prediction.json
.\.venv\Scripts\python.exe scripts\predict_line_ocr.py --checkpoint outputs\p09_ottoman_print_experiment\runs\ottoman_print_baseline_v1\best_checkpoint.pt --profile ottoman_print --page-image outputs\p09_ottoman_print_experiment\pages\doc_ota_print_synth_018_p01.png --device cuda --output-json outputs\p09_ottoman_print_experiment\reports\sample_page_prediction.json

# 7. Evaluate held-out test split, export specialist error gallery, and run P09-vs-P07/P08 comparison
.\.venv\Scripts\python.exe scripts\evaluate_line_ocr.py --checkpoint outputs\p09_ottoman_print_experiment\runs\ottoman_print_baseline_v1\best_checkpoint.pt --manifest outputs\p09_ottoman_print_experiment\manifests\ottoman_print_synth_v0.1.0.json --data-root outputs\p09_ottoman_print_experiment --document-metadata outputs\p09_ottoman_print_experiment\document_metadata.json --split test --preprocessing-recipe no_preprocessing --compare-recipes no_preprocessing ottoman_print_line_grayscale_contrast ottoman_print_line_adaptive_binarize --device cuda --output-dir outputs\p09_ottoman_print_experiment\reports
.\.venv\Scripts\python.exe scripts\compare_ottoman_vs_arabic_profiles.py --ottoman-checkpoint outputs\p09_ottoman_print_experiment\runs\ottoman_print_baseline_v1\best_checkpoint.pt --modern-arabic-checkpoint outputs\p07_ar_modern_experiment\runs\ar_modern_baseline_v1\best_checkpoint.pt --historical-arabic-checkpoint outputs\p08_ar_historical_experiment\runs\ar_historical_baseline_v1\best_checkpoint.pt --ottoman-manifest outputs\p09_ottoman_print_experiment\manifests\ottoman_print_synth_v0.1.0.json --data-root outputs\p09_ottoman_print_experiment --document-metadata outputs\p09_ottoman_print_experiment\document_metadata.json --split test --device cuda --output-dir outputs\p09_ottoman_print_experiment\reports\controlled_comparison
```
