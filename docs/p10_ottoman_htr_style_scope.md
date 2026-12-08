# Phase P10 – Ottoman Turkish HTR Style Scope & Paleographic Decision Register

**Profile ID:** `ottoman_handwritten`  
**Language / Script / Direction / Task:** `ota` / `Arab` / `rtl` / `HTR` (`handwritten`)  
**Current Style Scope Status:** `pending_paleographic_reviewer_decision` (real-data acceptance **BLOCKED** pending licensed manuscript acquisition and domain-reviewer sign-off)

---

## 1. Purpose and Non-Generalization Boundary

Handwritten Ottoman Turkish spans markedly distinct paleographic traditions—most notably **Rik'a**, **Nesih**, **Ta'lik (Nesta'lik)**, **Divani**, and **Siyakat**—whose letterforms, ligatures, dot conventions, and line geometry differ substantially.

Phase P10 enforces a strict **single-style scope**:
1. Training and evaluation for real Ottoman HTR must target **one clearly identified and sufficiently represented handwriting style** confirmed by a paleographic reviewer.
2. **Candidate target style:** `ottoman_rika` (late-19th to early-20th-century everyday administrative, epistolary, and archival correspondence hand), chosen because it is the most common cursive style in late Ottoman archival documents. This selection remains **provisional (`pending_reviewer`)** until an actual licensed corpus is inspected and signed off by a qualified Ottoman paleographer.
3. **Explicit non-generalization rule:** A model trained on one style (e.g., `ottoman_rika`) must **never** be represented as universal Ottoman HTR, nor assumed to generalize to `ottoman_nesih`, `ottoman_talik`, `ottoman_divani`, or `ottoman_siyakat`.

---

## 2. Ottoman *Rik'a* vs. Arabic *Ruq'ah* Terminology Policy

- **Do NOT equate `ottoman_rika` with `ar_ruqah`.** Although Ottoman *Rik'a* and modern Arabic *Ruq'ah* share historical calligraphic lineage and similar names, Ottoman *Rik'a* has distinct Turkish orthographic habits, Persian/Ottoman letters (`پ چ ژ گ ڭ`), Ottoman chancery ligatures/abbreviations, and late-Ottoman ductus conventions.
- In MIRAS OCR:
  - `ottoman_handwritten` accepts ONLY Ottoman styles (`ottoman_rika`, `ottoman_nesih`, `ottoman_talik`, `ottoman_divani`, `ottoman_siyakat`, `unverified_ottoman_style`).
  - `ar_handwritten` accepts Arabic styles (`ar_ruqah`, `ar_naskh`, `ar_maghrebi`, `ar_thuluth`, `ar_kufic`, `unverified_arabic_style`).
  - `src/datasets/ottoman_htr_audit.py` explicitly rejects `ar_ruqah` or other Arabic style labels in Ottoman HTR metadata.

---

## 3. Reliable Metadata & "Unknown Stays Unknown" Rule

For every document in `p10_ottoman_htr_document_metadata_v1`, record the following fields **only when reliably supported by catalog records, colophons, archival inventories, or paleographic review**:
- `writer_id`: Pseudonymous identifier matching `^writer_[a-z0-9_]+$` (real names mapped securely outside the repository) or literal `"unknown"`.
- `writer_identity_confidence`: `verified_by_source`, `reviewer_attributed`, or `unknown`.
- `period`, `region`, `document_type`, `pen_ink`, `writing_quality`: Verified descriptive value or literal `"unknown"`.
- `known_style` and `style_verified`: If the handwriting style is uncertain or unreviewed, keep `known_style = "unverified_ottoman_style"` (or `"unknown"` in document metadata) and `style_verified = false`. **Never guess.**

---

## 4. Paleographic Reviewer Decision Register

### 4.1. Current Decision State (2026-12-08)

| Decision Field | Value | Notes |
|---|---|---|
| `target_style` | `ottoman_rika` (candidate) | Provisional target pending real archival scan acquisition |
| `decision_status` | `pending_reviewer` | Real-data training is blocked until set to `approved_by_paleographic_reviewer` |
| `terminology_note` | Ottoman Rik'a kept strictly separate from Arabic Ruq'ah (`ar_ruqah`) | Enforced by `ProfileRegistry` and `ottoman_htr_audit.py` |
| `reviewer_id` | `null` | No paleographic reviewer sign-off on real Ottoman manuscripts yet |
| `decision_date` | `null` | Pending real corpus |

### 4.2. Template for Real-Corpus Sign-Off (`style_scope_decision` in `document_metadata.json`)

```json
"style_scope_decision": {
  "target_style": "ottoman_rika",
  "terminology_note": "Ottoman Rik'a (late 19th-early 20th c. archival/epistolary hand); explicitly separated from Arabic Ruq'ah (ar_ruqah).",
  "decision_status": "approved_by_paleographic_reviewer",
  "reviewer_id": "paleographer_01",
  "decision_date": "YYYY-MM-DD",
  "evidence_notes": "Confirmed consistent Ottoman Rik'a across all N documents in collection X; excluded mixed Ta'lik/Nesih folios."
}
```

---

## 5. Documented Pre-Existing Discrepancies & Open Reviewer Questions

1. **Pre-existing synthetic fixture in `SOURCE_REGISTRY_TEMPLATE.csv` (`src_synth_ota_htr_demo_001`):**
   - Row 4 of [SOURCE_REGISTRY_TEMPLATE.csv](file:///c:/OCR/SOURCE_REGISTRY_TEMPLATE.csv) (`src_synth_ota_htr_demo_001`, created in Phase P04) carries `handwriting_or_print_style=ottoman_rika` and `style_verified=true` on a synthetic fixture.
   - **P10 Decision (Q5):** This row is intentionally left untouched so existing Phase P04 governance unit tests remain unchanged. However, a synthetic fixture is **not** genuine paleographically verified Rik'a; all P10 synthetic pipeline-validation fixtures created in Phase P10 use `known_style="unverified_ottoman_style"`, `style_verified=false`, and `decision_status="not_applicable_synthetic_pipeline_validation"`.
2. **Urdu *Noon Ghunna* (`ں`, `U+06BA`) in `ottoman_arabic_htr_v1.json`:**
   - [ottoman_arabic_htr_v1.json](file:///c:/OCR/configs/charsets/ottoman_arabic_htr_v1.json) (`v1.0.0`, `112` characters) includes dotless `ٮ` (`U+066E`), `ٯ` (`U+066F`), and `ں` (`U+06BA`). While `ٮ` and `ٯ` can represent genuinely unpointed/dotless *rasm* in manuscripts, `ں` (*noon ghunna*) is primarily Urdu/Punjabi rather than Ottoman Turkish, and the five-pointed star `٭` (`U+066D`) is absent from `v1.0.0`.
   - **P10 Decision:** `ottoman_arabic_htr_v1.json` is kept untouched to preserve P05 charset version stability; a paleographic reviewer should confirm whether `ں` should be retained for dotless final *nun* or retired in a future `v1.1.0` charset update once real Ottoman manuscripts are inspected.
