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

---

## 6. Phase P09 Addendum — Ottoman Turkish Printed OCR (`ottoman_diplomatic_v1`)

Ottoman Turkish printed (*matbu*) books, official gazettes, legal compendia, and periodicals (18th–early 20th century movable-type *hurûfât* and stone *taş baskı* lithographs) follow **diplomatic Ottoman-script transcription** (`ottoman_diplomatic_v1`). A domain-knowledgeable Ottoman Turkish reviewer must sign off on any real archival corpus before training.

### 6.1. Fundamental Task Boundaries (`OCR` $\neq$ `Transliteration` $\neq$ `Modernization`)

1. **Logical Ottoman-Script Unicode Output Only:**
   - `text_raw` **must** contain Ottoman Arabic-derived script (`script_code="Arab"`, logical RTL reading order).
   - **Never** output modern Turkish Latin transliteration/romanization (e.g., *Mekteb-i Sultânî*) in `text_raw`, `text_normalized`, or `text_search`. Latin transliteration belongs strictly to an optional downstream NLP/scholarly layer.
   - **Never** modernize historical Ottoman vocabulary, morphology, or orthography, and **never** ask the OCR model or post-processor to hallucinate unseen letters from modern Turkish context.

### 6.2. Diplomatic Preservation Rules (`text_raw`)

1. **Ottoman & Persian Letter Inventory (`ottoman_arabic_print_v1`, v1.1.0):**
   - Preserve `پ` (`U+067E`), `چ` (`U+0686`), `ژ` (`U+0698`), `گ` (`U+06AF`), `ڭ` (`U+06AD`), `ک` (`U+06A9`), `ی` (`U+06CC`), `ۀ` (`U+06C0`), `ہ` (`U+06C1`), and `ھ` (`U+06BE`) verbatim when printed.
   - **Pointed vs. Unpointed *Kef* (`ك`/`ک` vs. `گ`/`ڭ`):** Classical Ottoman *matbu* often prints unpointed `ك`/`ک` for `/k/`, `/g/`, `/ŋ/` (*sağır kef*), and `/j/`, whereas late-Ottoman reform/lexicographic editions explicitly cast `گ` and `ڭ`. Transcribe **only what is visibly printed** (`orthographic_pointing_regime` recorded per document); never retroactively insert or delete `گ`/`ڭ`.
2. **Typographic Variants & Unicode `NFC` Traps:**
   - Preserve edition-specific `ك` (`U+0643`) vs. `ک` (`U+06A9`), dotless `ی` (`U+06CC`) vs. dotted `ي` (`U+064A`) vs. *elif-i maksûre* `ى` (`U+0649`), and *güzel he* `ه` (`U+0647`) vs. *ta marbûta* `ة` (`U+0629`) verbatim in `text_raw` and `text_normalized`.
   - **Izâfet *Hemze* (`ۀ` vs. `هٔ`) and `ہ + ٔ` Warning:** Precomposed `ۀ` (`U+06C0`) and `هٔ` (`U+0647 + U+0654`) both remain distinct under Unicode `NFC` and are both valid in `ottoman_arabic_print_v1`. **Do not** combine `ہ` (`U+06C1`) with combining hamza above (`U+0654`), because Unicode `NFC` merges `\u06c1\u0654` into `ۂ` (`U+06C2`), which is outside the Ottoman *matbu* vocabulary.
3. **Diacritics, Marks, Abbreviations & Numerals:**
   - Preserve visible adverbial *tenvin* (`مثلاً`, `خصوصاً`, `تماماً`), *izâfet kesresi* (`دولتِ علیه`), *şedde*, superscript *alef* (`ٰ` `U+0670`, e.g., `معنٰی`, `دعوٰی`), *tatweel* (`ـ` `U+0640`), five-pointed footnote/section rubric stars (`٭` `U+066D`), and classical abbreviations (`الخ`, `اهـ`, `ج`, `ص`, `نومرو`) verbatim.
   - Preserve numeral script verbatim as printed (`٠-٩` Eastern Arabic-Indic, `۰-۹` Extended Arabic-Indic, or `0-9` Western digits).
4. **Language Mixtures (*Elsine-i Selâse*), Marginalia & Damage:**
   - Record document-level language mixtures (Turkish–Arabic–Persian vocabulary, inline Arabic quotations, or French/Latin loan terms) in `language_mixture_note` inside `p09_ottoman_print_document_metadata_v1`.
   - **Never** merge Ottoman *matbu* lines into `ar_modern_print` or `ar_historical_print`, and **never** merge handwritten reader marginalia (`ottoman_handwritten` / `stream="marginalia"`) into `ottoman_print` primary/footnote training lines.
   - Mark damaged/obscured spans strictly with `SPECIAL_TOKENS_V1` (`[[ILLEGIBLE]]`, `[[UNCERTAIN:<candidate>]]`, `[[LACUNA]]`, `[[STRIKE:<text>]]`, `[[SYMBOL]]`); `SplitConfig(exclude_special_token_lines=True)` keeps them in archival ground truth while excluding them from CTC targets.
5. **Non-Destructive Derived Fields (`ottoman_norm_v1` vs. Search Variants):**
   - `text_raw`: Verbatim diplomatic UTF-8 Ottoman-script transcription.
   - `text_normalized` (`ottoman_norm_v1`): Unicode `NFC` + collapsed horizontal ASCII whitespace **only**; preserves `پ چ ژ گ ڭ`, `ك/ک`, `ی/ي/ى`, `ه/ة/ۀ/هٔ`, *harakat*, *tatweel*, `٭`, and numerals.
   - `text_search`: Strips *harakat*, combining hamza marks, and *tatweel* only.
   - `text_search_ottoman_canonical_folded` (opt-in Ottoman search helper): Folds cross-edition typographic code points (`ک->ك`, `ی->ي`, `ۀ/ہ/ھ->ه`, `أ/إ/آ->ا`) for retrieval while **never** folding `پ چ ژ گ ڭ`, `ة/ه`, or `ى/ي`.

---

## 7. Phase P10 Addendum — Ottoman Turkish Handwritten Text Recognition (`ottoman_htr_diplomatic_v1`)

Ottoman Turkish handwritten manuscripts, correspondence (*mektup*), petitions (*arzuhal*), registers (*defter*), and official memoranda (*tezkire*) follow **diplomatic Ottoman-script HTR transcription** (`ottoman_htr_diplomatic_v1`) under a **single reviewer-verified style scope** (see [docs/p10_ottoman_htr_style_scope.md](p10_ottoman_htr_style_scope.md)).

### 7.1. Style Scope & Paleographic Separation

1. **Single Target Style Only:** Real HTR annotation and training proceed only after a paleographic reviewer records a `style_scope_decision` (`approved_by_paleographic_reviewer`) selecting one sufficiently represented style (e.g., `ottoman_rika`).
2. **Ottoman *Rik'a* $\neq$ Arabic *Ruq'ah*:** Do not merge `ottoman_rika` with `ar_ruqah` (`ar_handwritten`) or guess unverified styles. Unknown style stays `"unverified_ottoman_style"` / `"unknown"` with `style_verified=false`.
3. **Never Assume Printed Weights Solve Handwriting:** `ottoman_print` (*matbu*) and `ottoman_handwritten` remain strictly separated in datasets, charsets (`ottoman_arabic_htr_v1`), checkpoints, and evaluation reports.

### 7.2. Line Bounding-Box & Polygon Rules

- Draw exact `original_page` line bounding boxes (and optional polygons when lines slant or curve) that enclose **all ascenders, descenders, dots (*nuqta*), *harakat*, and *keşîde* strokes** belonging to that line without clipping dots above/below the baseline.
- Keep adjacent line ascenders/descenders separated cleanly; do not mirror or flip the page or line crop.

### 7.3. Diplomatic HTR Transcription Rules (`text_raw`)

1. **Logical RTL Unicode Order & Task Boundary:** Record Ottoman Arabic-script Unicode (`script_code="Arab"`) in logical reading order verbatim in `text_raw`. Never expand abbreviations silently, never modernize Ottoman vocabulary/orthography to Republican Turkish, and never output Latin transliteration (`çevriyazı`).
2. **Abbreviations (`contains_abbreviation=true`):** Preserve scribal abbreviations and shorthand formulas verbatim as written (e.g., `اهـ`, `الخ`, `ج`, `ص`, `في`, abbreviated date/honorific strokes) and set `contains_abbreviation=true` in `p10_ottoman_htr_line_metadata_v1`.
3. **Rik'a Dot Conventions (Dashes/Carets) & Ligatures:**
   - In Ottoman *Rik'a*, double dots are frequently joined as a short dash and triple dots as a caret (`ـٛ`), while letters like `س/ش` may flatten and `د/ر/و/ز` or dense ligatures (`لا`, `الله`, `في`) may compress.
   - Transcribe the intended standard Ottoman letter **only** when the reading is paleographically unambiguous in the manuscript's ductus.
   - Whenever dot count, tooth identity, or ligature reading is genuinely ambiguous, do **not** invent a guess: record `[[UNCERTAIN:<candidate>]]` (or `[[ILLEGIBLE]]` if unreadable) and explain the ambiguity in `ambiguity_notes` + `reviewer_ambiguity_flag=true`.
4. **Scribal Insertions, Deletions, Damage & Uncertainty (`SPECIAL_TOKENS_V1`):**
   - `[[INSERTION:<text>]]`: Interlinear or marginal addition written by the scribe/author anchored into the line (`contains_insertion=true` in line metadata).
   - `[[STRIKE:<text>]]`: Legible struck-through or crossed-out handwritten text (`contains_deletion=true` in line metadata).
   - `[[ILLEGIBLE]]` / `[[UNCERTAIN:<candidate>]]` / `[[LACUNA]]` / `[[SYMBOL]]`: Unreadable ink, uncertain reading, paper tear/stain, or seal/ornament.
   - `SplitConfig(exclude_special_token_lines=True)` keeps these lines in archival ground truth while deterministically excluding unresolved `[[...]]` lines from CTC training targets.
5. **Diacritics & Punctuation:** Preserve visible *harakat*, *tenvin*, *hamza* forms, and punctuation verbatim (`diacritics_status` recorded per line).

### 7.4. Line Legibility, Transcription Confidence & Second-Reviewer Audit

Every line in `p10_ottoman_htr_line_metadata_v1` records:
- **`legibility`:** `clear` (crisp ductus and unambiguous letterforms), `partly_legible` (hurried/faded/cramped strokes or merged dots requiring careful reading), or `difficult` (severe ink spread, overlaps, damage, or highly ambiguous script).
- **`transcription_confidence`:** `high`, `medium`, or `low` (annotator/reviewer certainty in the diplomatic reading).
- **Audit History:** All reviewer corrections (`review_status="corrected"`) preserve `previous_text_raw`, `new_text_raw`, `previous_bbox`, `new_bbox`, `actor_id != annotator_id`, and UTC timestamp in the immutable `audit_trail` inside `p04_page_annotations_v1`.

### 7.5. Privacy, Ethics & Restricted Manuscripts

- Store only pseudonymous `writer_id` identifiers (`^writer_[a-z0-9_]+$` or `"unknown"`); keep any real-person mapping outside the repository.
- Mark modern or private manuscripts containing personal data with `contains_personal_data=true` and `access_control_policy="private_access_controlled"`. Restricted sources (`license_status="restricted"`) are excluded from annotation and training, and non-`public_open` line texts/crop paths are automatically redacted from generated evaluation reports and logs.

---

## 8. Phase P11 Addendum — Arabic Handwritten Text Recognition (`ar_htr_diplomatic_v1`)

Arabic handwritten manuscripts (*makhtutat*), letters, scholarly commentaries, and modern/historical handwritten collections follow **diplomatic Arabic-script HTR transcription** (`ar_htr_diplomatic_v1`) with strict **style and source-tradition separation** (see [docs/p11_ar_handwritten_style_scope.md](p11_ar_handwritten_style_scope.md)).

### 8.1. Style, Source-Tradition & Non-Transfer Boundaries

1. **Distinguish Handwriting Styles & Traditions:** Record `handwriting_style` (`ar_naskh`, `ar_ruqah`, `ar_maghrebi`, `ar_thuluth`, `ar_kufic`, or `unverified_arabic_style`) and `source_tradition` separately per document. Never merge historical manuscripts (e.g., `AraMS-28k`, `OpenITI MAKHZAN`) with modern handwriting forms (`KHATT`) or printed OCR (`ar_modern_print`, `ar_historical_print`) into one undifferentiated corpus.
2. **Do Not Infer Style from One Ambiguous Sample:** Never set `style_verified=true` from a single ambiguous line or isolated image. Style verification requires either an attested catalog/colophon record (`colophon_or_catalog`) or multi-folio paleographic inspection (`multi_folio_paleographic_review` with `style_sample_count_inspected >= 2`). Otherwise keep `unverified_arabic_style` with `style_verified=false`.
3. **Arabic *Ruq'ah* $\neq$ Ottoman *Rik'a*:** Keep `ar_ruqah` (`language_code="ar"`) strictly separate from `ottoman_rika` (`language_code="ota"`, `ottoman_handwritten`).
4. **Deferred Specialist Scopes:** Complex marginalia, interlinear gloss reading-order graphs, and specialist Uthmani Quranic manuscripts (`quran_mushaf_future`) remain outside `ar_handwritten` primary line training (`allowed_training_streams=["primary"]`, marginalia deferred to future work).

### 8.2. Line-Level Crop & Margin Preservation Rules

- Annotate **line-level crops** (`original_page` bounding boxes or polygons); character-by-character segmentation is **not** required.
- Every line crop must include generous vertical and horizontal margin around ascenders, descenders, consonant dots (*i'jam*), and *harakat* above and below the baseline. Do **not** mirror or horizontally flip the page or line crop; RTL sequence ordering is handled inside the CRNN width-axis reversal.

### 8.3. Diplomatic Unicode Transcription Policy (`text_raw`)

1. **Exact Logical Unicode Order (`NFC`):** Type Arabic characters in logical reading order (right-to-left words stored in Unicode index order `0..N-1`). Never store presentation forms (`U+FB50..U+FEFF`) or manually reversed strings.
2. **Explicit Diacritic (*Harakat*) Preservation:** When *harakat* (`ً ٌ ٍ َ ُ ِ ّ ْ ٓ ٔ ٕ ٰ`) are visibly written and in scope, preserve every visible mark verbatim in `text_raw` in canonical Unicode `NFC` order (`vowel` before `shadda` when combined), and record `diacritics_status` (`present`, `partial`, `absent`). Never silently strip or insert *harakat*.
3. **Hamza, Letter Variants & Regional/Unpointed Forms (`ar_handwritten_v1`):**
   - Preserve exact *hamza* carriers (`ء آ أ ؤ إ ئ ا`), `ة` vs. `ه` vs. `ھ`, and `ى` vs. `ي` verbatim.
   - Preserve Maghrebi *feh* (`ڢ` `U+06A2`) and Maghrebi *qaf* (`ڧ` `U+06A7`) verbatim; never rewrite them to Mashriqi `ف`/`ق` in `text_raw` or `text_normalized`.
   - Preserve genuinely dotless/unpointed manuscript letterforms (`ٮ` `U+066E`, `ٯ` `U+066F`, `ں` `U+06BA`) verbatim when dots are physically absent in the ink.
4. **No Linguistic Restoration:** **Never** restore omitted consonant dots, unwritten *harakat*, or missing/damaged words from linguistic or theological context. If ink is ambiguous or absent, record `ٮ`/`ٯ`/`ں` (when genuinely unpointed) or `SPECIAL_TOKENS_V1` (`[[ILLEGIBLE]]`, `[[UNCERTAIN:<candidate>]]`, `[[LACUNA]]`, `[[STRIKE:<text>]]`, `[[INSERTION:<text>]]`, `[[SYMBOL]]`).
5. **Abbreviations, Numerals & Mixed Punctuation:** Preserve classical scribal abbreviations (`اهـ`, `الخ`, `ص`), rubric stars (`٭`), *tatweel* (`ـ`), Eastern (`٠–٩`) vs. Western (`0–9`) numerals, and Arabic/Latin punctuation (`، ؛ ؟ ٭ « » . : - ( ) [ ] /`) verbatim. Set `contains_abbreviation=true` in `p11_ar_htr_line_metadata_v1`.
6. **Non-Destructive Derived Fields (`ar_historical_norm_v1` vs. Search Variants):**
   - `text_raw`: Verbatim diplomatic UTF-8 transcription.
   - `text_normalized` (`ar_historical_norm_v1`): Unicode `NFC` + collapsed horizontal ASCII whitespace only; preserves *harakat*, *tatweel*, *hamza* forms, `ڢ ڧ ٮ ٯ ں`, `ة/ه`, `ى/ي`, and abbreviations.
   - `text_search`: Strips *harakat* and *tatweel* only (for diacritic-insensitive retrieval/evaluation).
   - `text_search_historical_folded`: Opt-in search helper folding `ڢ->ف`, `ڧ/ٯ->ق`, and `أ/إ/آ->ا` without ever guessing 5-way ambiguous `ٮ` or collapsing `ة/ه` and `ى/ي`.

### 8.4. Human-Review Adjudication Procedure for Disputed Ground Truth

When an annotator and a second reviewer disagree on a manuscript reading (e.g., faded dot placement, ambiguous *hamza* carrier, or partial *haraka*), follow this mandatory 5-step procedure recorded in `p11_ar_htr_line_metadata_v1` and `audit_trail`:
1. **Flag Dispute:** Set `dispute_status = "disputed_pending_adjudication"`, record competing transcriptions in `disputed_candidate_readings` (preserving diplomatic Unicode in each candidate), and set `reviewer_ambiguity_flag = true`.
2. **Isolate from Clean Recognition Counts:** Evaluation reports separate `disputed_ground_truth` lines from `recognition_error` lines so ground-truth disagreement is never misrepresented as pure neural-network failure.
3. **Senior Paleographic Adjudication:** A senior paleographer (`adjudicator_id != annotator_id`) inspects the full uncropped folio context alongside the line crop (without guessing uninked letters).
4. **Resolve or Retain Uncertainty:** Either select the paleographically attested reading (`dispute_status = "adjudicated"`, documenting rationale in `adjudication_notes` and logging a `CORRECTED` / `ACCEPTED` `AuditEvent`) OR mark the span explicitly with `[[UNCERTAIN:<candidate>]]` / `[[ILLEGIBLE]]` so `ExcludeSpecialTokenLines` removes it from CTC targets while retaining it in archival ground truth.
5. **Privacy Redaction:** For `local_research_only` or `private_access_controlled` manuscripts, disputed texts and crop paths remain redacted (`[REDACTED_NON_PUBLIC_SOURCE]`) in all shared logs and evaluation galleries.
