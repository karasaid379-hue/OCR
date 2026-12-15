# Phase P11 – Arabic Handwritten Text Recognition (HTR) Style Scope & Tradition Register

**Profile ID:** `ar_handwritten` (legacy alias: `ar_historical_handwritten`)  
**Language / Script / Direction / Task:** `ar` / `Arab` / `rtl` / `HTR` (`handwritten`)  
**Current Real-Corpus Style Scope Status:** `pending_reviewer` (real archival acceptance **BLOCKED** / `data-limited` pending licensed manuscript acquisition and paleographic reviewer sign-off)

---

## 1. Purpose: Keeping Styles and Source Traditions Distinguishable

Arabic handwriting spans centuries and regions with substantially different glyph geometry, ligatures, dot placement, and orthographic habits. Phase P11 strictly forbids collapsing all Arabic handwriting into one undifferentiated dataset:

| Style ID | Tradition / Visual Characteristics | P11 Support Policy |
|---|---|---|
| `ar_naskh` | Balanced classical book hand (*makhtutat*); primary target style for initial Arabic HTR evaluation | **Primary target style** (`experimental_synthetic_pipeline_only` in local validation; requires real licensed manuscripts for `supported_evaluated`) |
| `ar_ruqah` | Cursive archival/epistolary Arabic hand (flattened teeth, filled loops, merged dot dashes/carets) | Kept distinct in metadata & evaluated separately; marked **`experimental`** when sample/writer count is below threshold |
| `ar_maghrebi` | North/West African & Andalusi hand with sweeping bowls and Maghrebi pointing (`ڢ` *feh*, `ڧ` *qaf*) | Kept distinct in metadata & evaluated separately; marked **`experimental`** when sample/writer count is below threshold |
| `ar_thuluth` | Monumental display/heading script with deep vertical stacking and complex interlocking ligatures | **`unsupported`** (0 training/eval samples; deferred until dedicated corpus exists) |
| `ar_kufic` | Early angular/archival script with distinct letter proportions and non-standard pointing | **`unsupported`** (0 training/eval samples; deferred until dedicated corpus exists) |
| `unverified_arabic_style` | Handwriting whose style has not yet been confirmed by colophon/catalog or multi-folio paleographic review | Kept explicit (`style_verified=false`); never silently promoted |

---

## 2. Non-Conflation & Anti-Inference Rules

1. **Arabic *Ruq'ah* (`ar_ruqah`) $\neq$ Ottoman *Rik'a* (`ottoman_rika`):**
   - `ar_handwritten` accepts ONLY Arabic styles (`ar_naskh`, `ar_ruqah`, `ar_maghrebi`, `ar_thuluth`, `ar_kufic`, `unverified_arabic_style`) and `language_code="ar"`.
   - `src/datasets/arabic_htr_audit.py` explicitly rejects Ottoman style labels (`ottoman_rika`, `ottoman_nesih`, etc.) and Ottoman/Persian-specific letters (`پ چ ژ گ ڭ ک ی ہ`).
2. **Never Infer a Style from One Ambiguous Sample:**
   - Setting `style_verified=true` is rejected by `arabic_htr_audit.py` if `style_evidence_source == "single_sample_ambiguous"`, if `known_style in ("unknown", "unverified_arabic_style")`, or if `style_evidence_source == "multi_folio_paleographic_review"` with `style_sample_count_inspected < 2`.
   - Synthetic pipeline-validation documents must always keep `style_verified=false` and `experiment_kind` starting with `"synthetic_"`.
3. **Separate Source Traditions (`AraMS-28k` vs. `OpenITI MAKHZAN` vs. `KHATT`):**
   - Historical manuscript collections (`AraMS-28k`, `OpenITI MAKHZAN` Arabic manuscripts) and modern offline handwriting benchmarks (`KHATT`) are registered separately in [SOURCE_REGISTRY_TEMPLATE.csv](file:///c:/OCR/SOURCE_REGISTRY_TEMPLATE.csv) at `license_status="review_required"` and separated via `source_tradition` in document metadata.
4. **Printed Arabic OCR $\neq$ Arabic HTR:**
   - `ar_modern_print` (P07) and `ar_historical_print` (P08) checkpoints are evaluated only as **non-transfer reference baselines** against `ar_handwritten`—printed OCR weights are never used to initialize HTR models or assumed to solve handwritten Arabic.
5. **Marginalia & Specialist Quranic Deferral:**
   - Complex marginalia/interlinear gloss reading-order graphs and `quran_mushaf_future` remain deferred to dedicated future workstreams (`allowed_training_streams=["primary"]`).

---

## 3. Per-Style Support Classification Thresholds

A style is marked `supported_evaluated` **only** when ALL of the following hold on real licensed manuscripts:
- `decision_status == "approved_by_paleographic_reviewer"` and all included documents in that style have `style_verified == true`,
- `distinct_writers >= 3` (supporting writer-disjoint `train` / `val` / `test` evaluation),
- `train_lines >= 300`, and
- `heldout_eval_lines (val + test) >= 50`.

Otherwise, `classify_arabic_htr_style_support` assigns:
- `unsupported` when `0` lines exist (e.g., `ar_thuluth`, `ar_kufic`),
- `experimental_synthetic_pipeline_only` (overall label: `experimental`) for synthetic pipeline-validation cohorts, or
- `experimental_insufficient_data` (overall label: `experimental`) for real cohorts below threshold.

---

## 4. Template for Real-Corpus Paleographic Sign-Off (`style_scope_decision`)

```json
"style_scope_decision": {
  "style_policy": "single_verified_style",
  "primary_target_style": "ar_naskh",
  "included_styles": ["ar_naskh"],
  "terminology_note": "Classical Mashriqi Naskh manuscript hand; Arabic Ruq'ah (ar_ruqah) and Ottoman Rik'a (ottoman_rika) remain strictly separated.",
  "decision_status": "approved_by_paleographic_reviewer",
  "reviewer_id": "paleographer_ar_01",
  "decision_date": "YYYY-MM-DD",
  "evidence_notes": "Confirmed consistent Naskh ductus across multi-folio inspection (style_sample_count_inspected >= 2 per document)."
}
```
