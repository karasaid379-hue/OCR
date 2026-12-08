# MIRAS OCR – Diplomatic Transcription Guidelines (Phase P04)

This document defines the ground-truth transcription conventions for **Phase P04**. Follow these rules **before** annotating a large corpus so every profile produces consistent, leakage-free, lossless Unicode labels.

---

## 1. Core Principles

1. **Preserve `text_raw` Verbatim (Diplomatic Transcription):**
   - Record exactly what appears in the line crop: original spelling, punctuation, historical letter forms, diacritics, and spacing.
   - **Never** silently modernize Ottoman spelling, replace Arabic *alif maksura* (`ى`) with *ya* (`ي`) or *ta marbuta* (`ة`) with *ha* (`ه`), or delete diacritics from `text_raw`.
2. **Separate `text_raw`, `text_normalized`, and `text_search`:**
   - `text_raw`: Exact human transcription saved in UTF-8 without modification.
   - `text_normalized`: Computed deterministically using Unicode `NFC` + collapsed ASCII spaces, while **keeping** Arabic diacritics, *tatweel*, Ottoman characters, and Turkish case distinctions intact.
   - `text_search`: Secondary search-only variant (applies Turkish-safe lowercase for `tr_latin_print`, or strips optional Arabic *harakat*/*tatweel* for general Arabic/Ottoman search—never used as raw training ground truth unless explicitly configured in a later experiment).
3. **Logical Reading Order for RTL Scripts:**
   - Always type Arabic and Ottoman text in **logical reading order** (start typing the first word on the right; Unicode stores characters `[0..N-1]` in reading order).
   - Never mirror the scan image or reverse character strings manually.
4. **Separate Recognition Profiles & Handwriting Styles:**
   - Keep `tr_latin_print`, `ottoman_print`, `ottoman_handwritten`, `ar_modern_print`, `ar_historical_print`, `ar_handwritten`, and `quran_mushaf_future` strictly separate.
   - **Ottoman *Rik'a* (`ottoman_rika`) and Arabic *Ruq'ah* (`ar_ruqah`) are NOT merged.** Verify the paleographic style label with a knowledgeable reviewer and record `style_verified=true/false` in `SOURCE_REGISTRY_TEMPLATE.csv`.
   - `quran_mushaf_future` is locked from general training until dedicated specialist Uthmani orthography rules and evaluation datasets exist.

---

## 2. Profile-Specific Rules

| Profile ID | Script / Dir | Key Preservation Rules |
|---|---|---|
| `tr_latin_print` | `Latn` / `ltr` | Distinguish `İ` (U+0130) vs `I` (U+0049) and `i` vs `ı` (U+0131). Preserve circumflexes (`â`, `î`, `û`), apostrophes, and hyphens exactly as printed. |
| `ottoman_print` | `Arab` / `rtl` | Preserve Ottoman/Persian letters (`پ چ ژ گ ڭ ک ی`), *hemze* variants, *tatweel* (`ـ`), and historical orthography. Do not convert to modern Turkish Latin in `text_raw`. |
| `ottoman_handwritten` | `Arab` / `rtl` | Require explicit `handwriting_style` (e.g., `ottoman_rika`, `ottoman_nesih`, `ottoman_talik`, `ottoman_divani`, `ottoman_siyakat`). Record `writer_id` where known and ethically appropriate. |
| `ar_modern_print` | `Arab` / `rtl` | Preserve *harakat* (`َ ُ ِ ً ٌ ٍ ّ ْ`), *hamza* forms (`أ إ آ ؤ ئ ء`), `ة`/`ه`, `ى`/`ي`, Arabic punctuation (`، ؛ ؟ « »`), and digits (`0-9` vs `٠-٩`) as printed. Set `diacritics_status` accurately (`present`, `partial`, `absent`). |
| `ar_historical_print` | `Arab` / `rtl` | Preserve classical orthography, marginal catchwords (tag `stream="marginalia"`), and editorial marks without modernizing. |
| `ar_handwritten` | `Arab` / `rtl` | Require explicit `handwriting_style` (`ar_naskh`, `ar_ruqah`, `ar_maghrebi`, `ar_thuluth`, `ar_kufic`). Separate writers across train/val/test splits. |
| `quran_mushaf_future` | `Arab` / `rtl` | Specialist future profile. Requires Uthmani *rasm*, small *alif* (`ٰ`), *waqf* stop signs, and verse markers policy before any training. |

---

## 3. Controlled Special Tokens (`SPECIAL_TOKENS_V1`)

Do **not** invent ad-hoc placeholders such as `???`, `[?]`, `<unk>`, or `[illegible]`. The validator rejects inconsistent placeholders. Use only the documented tags below:

| Token | Meaning | Example |
|---|---|---|
| `[[ILLEGIBLE]]` | Unreadable word/glyph where no safe reading is possible | `في يوم [[ILLEGIBLE]] سنة` |
| `[[UNCERTAIN:<candidate>]]` | Partially legible span with best candidate reading inside tag | `[[UNCERTAIN:مكتوب]]` |
| `[[LACUNA]]` | Physical tear, hole, or ink loss where text is missing | `باب [[LACUNA]] الأول` |
| `[[STRIKE:<text>]]` | Crossed-out/struck-through text still legible | `[[STRIKE:القديم]] الجديد` |
| `[[SYMBOL]]` | Non-linguistic ornament, seal, or star inside a line | `الفصل [[SYMBOL]] الأول` |

- **Empty `text_raw` Rule:** Normal `text_line` annotations **cannot** have empty `text_raw`. Only lines marked `annotation_type="illegible_line"` or `annotation_type="non_text"` may leave `text_raw` empty.

---

## 4. Second-Reviewer Protocol & Audit Trail

1. An annotator creates/edits a line (`review_status = "pending_review"`).
2. A **different person** (`reviewer_id != annotator_id`) inspects the line crop and `text_raw` in Reviewer mode and chooses:
   - **Accept** (`review_status = "accepted"`),
   - **Save Correction** (`review_status = "corrected"`, recording both previous and corrected text/box), or
   - **Reject** (`review_status = "rejected"`, excluded from all training splits).
3. Every action appends an immutable `AuditEvent` to `audit_trail` inside the `p04_page_annotations_v1` JSON file.

---

## 5. Phase P08 Addendum — Historical Arabic Printed OCR (`ar_historical_diplomatic_v1`)

Historical printed Arabic books (19th- and early-20th-century Bulaq/Beirut movable type, stone lithographs, and Maghrebi early prints) follow **diplomatic transcription** rather than modern editorial standardization. A domain-knowledgeable philological reviewer must sign off on any real archival edition before training.

### 5.1. Diplomatic Preservation Rules (`text_raw`)

1. **Archaic & Regional Print Letters (`ar_historical_print_v1`):**
   - Preserve Maghrebi *feh* (`ڢ` `U+06A2`) and Maghrebi *qaf* (`ڧ` `U+06A7`) verbatim; never rewrite them to Mashriqi `ف` / `ق` in `text_raw` or `text_normalized`.
   - Preserve genuinely dotless letterforms printed by worn/archaic type (`ٮ` `U+066E` dotless *beh* tooth, `ٯ` `U+066F` dotless *qaf*) verbatim; **never** guess a dotted consonant (`ب ت ث ن ي`) for `ٮ`.
2. **Classical Orthography, Defective Alef, Tatweel & Abbreviations:**
   - Preserve superscript dagger *alef* (`ٰ` `U+0670`, e.g., `هٰذَا`, `ذٰلِكَ`, `رَحْمٰنُ`, `إِبْرٰهِيمُ`), historical *hamza* spellings (`مسئلة`, `مائة`), letterpress *tatweel* justification (`ـ` `U+0640`), and five-pointed rubric stars (`٭` `U+066D`) verbatim.
   - Keep unexpanded classical abbreviations (`اهـ` for *intaha*, `الخ`, `ص`) exactly as printed.
   - Record every visible *haraka* verbatim in canonical Unicode `NFC` order and set `diacritics_status` accurately (`present`, `partial`, `absent`).
3. **Damaged Impressions, Ink Bleed & Physical Gaps:**
   - When broken metal type, ink starvation, paper tears, or verso bleed-through obscure text, **never** silently reconstruct missing letters from memory.
   - Record uncertainty explicitly in `text_raw` using `SPECIAL_TOKENS_V1` (`[[ILLEGIBLE]]`, `[[UNCERTAIN:<candidate>]]`, `[[LACUNA]]`, `[[STRIKE:<text>]]`, `[[SYMBOL]]`).
   - Unresolved `[[...]]` lines remain in `p04_page_annotations_v1` ground truth for scholarly traceability, while `SplitConfig(exclude_special_token_lines=True)` deterministically excludes them from CTC training targets.
4. **Language vs. Script & Main Text vs. Marginalia Separation:**
   - **Never infer `language_code="ar"` solely from Arabic script.** Verify per document against catalog/edition metadata so Ottoman Turkish (`ota`), Persian (`fa`), or Urdu (`ur`) imprints in composite volumes (*majmu'a*) are never mixed into `ar_historical_print`.
   - Separate printed main text (`stream="primary"` / `"footnote"`) from marginal catchwords/commentaries (`stream="marginalia"`) and separate **handwritten** reader notes into `ar_handwritten` / `ottoman_handwritten` HTR profiles rather than `ar_historical_print`.
5. **Non-Destructive Derived Fields (`ar_historical_norm_v1` vs. Search Variants):**
   - `text_raw`: Verbatim diplomatic UTF-8 transcription.
   - `text_normalized` (`ar_historical_norm_v1`): Unicode `NFC` + collapsed horizontal ASCII whitespace **only**; preserves `ٮ ٯ ڢ ڧ ٭ ٰ`, *tatweel*, *harakat*, *hamza* variants, `ة/ه`, `ى/ي`, and abbreviations.
   - `text_search`: Strips *harakat* and *tatweel* only.
   - `text_search_historical_folded` (opt-in historical search helper): Folds unambiguous `ڢ -> ف`, `ڧ/ٯ -> ق`, and `أ/إ/آ -> ا` for modern keyword retrieval while **never** guessing 5-way-ambiguous `ٮ` (`U+066E`) and **never** collapsing `ة/ه` or `ى/ي`.
