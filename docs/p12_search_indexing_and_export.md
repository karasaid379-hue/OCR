# Phase P12 – Search, Multi-Script Normalization, SQLite FTS5 Indexing, and Structured Export

This guide explains how MIRAS OCR turns raw line-level OCR/HTR outputs from all six active recognition profiles (`tr_latin_print`, `ar_modern_print`, `ar_historical_print`, `ottoman_print`, `ottoman_handwritten`, `ar_handwritten`) into a **traceable, queryable, exportable local corpus** without ever overwriting diplomatic `text_raw`.

---

## 1. Diplomatic Preservation vs. Search Normalization

In OCR/HTR research, **what was printed or written on the page** and **what a user types into a search box** are two different things:

- **Diplomatic text (`text_raw`)**: The exact UTF-8 transcription in **logical Unicode reading order** (`0..N-1`). It preserves Turkish dotted/dotless `İ/I`, circumflexes (`â/î/û`), Arabic *harakat* (`َ ُ ِ ّ ْ`), *tatweel* (`ـ`), Maghrebi letters (`ڢ`, `ڧ`), dotless historical *rasm* (`ٮ`, `ٯ`), and Ottoman *kef/ye/izâfet* (`ک/ی/ۀ/هٔ/ڭ`). **MIRAS OCR never mutates, modernizes, or discards `text_raw`.**
- **Canonical normalized text (`text_normalized`)**: Applies Unicode `NFC` (so combining marks are in canonical code-point order) and collapses repeated horizontal spaces/tabs. It still keeps case, *harakat*, *tatweel*, and all historical/Ottoman letterforms intact.
- **Strict search text (`text_search_strict`)**: Script-aware search form:
  - `tr_latin_print`: Uses Turkish locale-safe lowercasing (`I -> ı`, `İ -> i`), never standard ASCII `.lower()` which wrongly turns `I` into `i`.
  - Arabic & Ottoman profiles: Strips optional *harakat* and *tatweel* only. Keeps `ة != ه`, `ى != ي`, `أ != ا`, `ک != ك`, `ی != ي`, `ۀ != ه`, `ڢ != ف`, and `ڭ`.
- **Broad search text (`text_search_broad`)**: Opt-in cross-variant retrieval form:
  - `tr_latin_print`: Folds circumflexes (`â -> a`, `î -> i`, `û -> u`, `ê -> e`, `ô -> o`) while still keeping `ı != i` and `ç/ğ/ö/ş/ü`.
  - `ar_modern_print`: Folds Alef forms (`أ / إ / آ -> ا`) while keeping `ة != ه` and `ى != ي`.
  - `ar_historical_print` & `ar_handwritten`: Folds `أ/إ/آ -> ا`, `ڢ -> ف`, and `ڧ/ٯ -> ق`, while **never guessing** 5-way ambiguous dotless `ٮ` (`U+066E` could be `ب/ت/ث/ن/ي`) and keeping `ة != ه` and `ى != ي`.
  - `ottoman_print` & `ottoman_handwritten`: Folds typographic encoding variants (`ک -> ك`, `ی -> ي`, `ۀ/ہ/ھ -> ه`, `أ/إ/آ -> ا`) while preserving phonemic Ottoman letters (`پ چ ژ گ ڭ`), `ة != ه`, and `ى != ي`.
- **No automatic cross-script conflation**: Latin transliteration (*çevriyazı*) or Turkish translation is blocked from automatic OCR/HTR indexing unless explicitly flagged as an unverified experimental helper.

---

## 2. How the Local SQLite + FTS5 Index Works (`src/search/`)

Instead of running an external server (Elasticsearch/OpenSearch), Phase P12 uses Python's standard-library **SQLite** with **FTS5** (`sqlite3` 3.53.1 with `ENABLE_FTS5`).

### Why Hybrid FTS5 (`trigram` + `unicode61`) + Python Verification?
SQLite's default `unicode61` tokenizer has two limitations for MIRAS OCR:
1. It folds ASCII uppercase `I` to `i` (breaking Turkish `I/ı` vs. `İ/i` distinction).
2. It splits on whitespace, so searching `"كتاب"` misses cliticized Arabic words like `"وَالْكِتَابُ"` (`"والكتاب"`).

Our index (`src/search/index_db.py` & `src/search/engine.py`) solves both:
- Relational tables (`indexed_sources`, `indexed_documents`, `indexed_pages`, `indexed_lines`, `line_correction_history`) store full provenance, bibliographic fields (`title`, `author`, `date_or_period`, `archive_or_publisher`, `catalog_id`, `work_type`, `volume_or_issue`, `edition`), `region_class`, reading-order streams (`primary`, `footnote`, `marginalia`, `non_text`), `original_page` coordinates, and uncalibrated confidence scores.
- Two FTS5 virtual tables stay synced via SQLite `INSERT`/`UPDATE`/`DELETE` triggers:
  - `lines_fts_trigram` (`tokenize='trigram case_sensitive 1'`): Accelerates substring queries (`>= 3` code points) across all 4 text tiers while preserving exact case and Arabic clitics (`"كتاب"` finds `"وَالْكِتَابُ"`).
  - `lines_fts_tokens` (`tokenize='unicode61 remove_diacritics 0'`): Indexes pre-normalized `strict` and `broad` tokens.
- For 1–2 character queries (such as `"ڭ"`, `"ٮ"`, `"ڢ"`, or `"İ"`), the engine uses indexed metadata filters + exact UTF-8 `INSTR` scanning, and **every** candidate hit is verified in Python (`find_tier_matches_with_raw_spans`) to compute exact `[start, end)` spans in `text_raw`.

### Traceable Human Corrections (`initial_ocr_text_raw`)
When a reviewer edits a line via `SearchIndexDB.update_line_transcription(...)`:
1. `initial_ocr_text_raw` retains the **original machine OCR/HTR output** untouched.
2. `text_raw` and its derived search tiers (`text_normalized`, `text_search_strict`, `text_search_broad`) update atomically along with `review_status` (default `"corrected"`).
3. An immutable revision entry is appended to `line_correction_history`, while the original source image file is never modified.

---

## 3. Governance Gates & Privacy Redaction

- **Default Indexing Gate (`local_inspection_mode=False`)**: Only `approved` sources in `SOURCE_REGISTRY_TEMPLATE.csv` may enter the index. `review_required` and `restricted` sources are refused with `SearchGovernanceError`.
- **Local Inspection Mode (`local_inspection_mode=True`)**: Allows indexing `review_required` or `restricted` sources that grant `local_inspection` (never `permitted_uses=none`, and never the locked `quran_mushaf_future` profile).
- **Privacy Redaction (`redact_non_public=True`)**: Any record whose `access_control_policy != "public_open"` (e.g., `local_research_only` or `private_access_controlled`) has its text tiers and local file paths replaced with `[REDACTED_NON_PUBLIC_SOURCE]` in shared search results and exports.

---

## 4. Structured Export Formats (`src/export/`)

| Format | Schema / Function | Key Guarantees |
|---|---|---|
| **JSON** | `p12_document_ocr_bundle_v1`, `p12_search_results_v1` | Schema-validated (`configs/schemas/`), full provenance, bibliographic fields, `region_class`, `initial_ocr_text_raw`, and all 4 text tiers |
| **TXT** | `export_bundle_to_txt(..., text_tier="diplomatic" \| "normalized")` | Separates `[STREAM: primary]`, `[STREAM: footnote]`, `[STREAM: marginalia]`; preserves logical RTL/LTR Unicode order |
| **CSV / JSONL** | `export_bundle_to_csv`, `export_bundle_to_jsonl`, `export_search_results_*` | Line-level tabular rows with coordinates, confidence, review status, and separated text columns |
| **HTML** | `export_bundle_to_html`, `export_search_results_to_html` | Standalone offline reader with SVG bbox/polygon overlay, explicit `dir="rtl"`/`dir="ltr"` `<bdi>` containers, and HarfBuzz-safe `<mark class="miras-hit">` (`background-color` only, zero horizontal padding/border) |

---

## 5. Quick CLI Usage (Windows PowerShell in `c:\OCR`)

```powershell
# Run built-in CLI self-tests
.\.venv\Scripts\python.exe scripts\index_ocr_outputs.py --self-test
.\.venv\Scripts\python.exe scripts\search_ocr_index.py --self-test
.\.venv\Scripts\python.exe scripts\export_ocr_results.py --self-test

# Index an approved P06 page recognition output
.\.venv\Scripts\python.exe scripts\index_ocr_outputs.py --db data\indices\miras.sqlite --input outputs\p09_ottoman_print_experiment\reports\sample_page_prediction.json --source-id src_synth_ota_print_demo_001

# Search across indexed documents using broad Ottoman normalization
.\.venv\Scripts\python.exe scripts\search_ocr_index.py --db data\indices\miras.sqlite --query "مدرسه" --tier broad --output-html outputs\p12_search_hits.html

# Export an indexed document to JSON, diplomatic/normalized TXT, CSV, JSONL, and HTML
.\.venv\Scripts\python.exe scripts\export_ocr_results.py --db data\indices\miras.sqlite --document-id doc_ota_print_synth_018_p01 --output-dir outputs\p12_exports --formats all
```
