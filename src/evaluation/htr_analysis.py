"""Ottoman Turkish HTR stratified evaluation, error typing, ambiguity gallery, and privacy redaction (P10)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from src.evaluation.metrics import (
    EditOperationKind,
    EvaluatedLineSample,
    aggregate_line_metrics,
)

REDACTED_PLACEHOLDER = "[REDACTED_NON_PUBLIC_SOURCE]"

_HTR_AMBIGUITY_GROUPS: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset("بپتثنيٮ"), "rika_dot_dash_or_caret_tooth_group"),
    (frozenset("جچحخ"), "rika_hah_group_dots"),
    (frozenset("سش"), "rika_seen_sheen_flattened_teeth"),
    (frozenset("رزژو"), "rika_ra_zay_waw_stroke_group"),
    (frozenset("دذر"), "rika_dal_thal_ra_curve_group"),
    (frozenset("كکگڭل"), "rika_kef_family_and_lam_stroke"),
    (frozenset("هةۀہھ"), "rika_he_ta_marbuta_izafet_loop"),
    (frozenset("فقٯ"), "rika_fa_qaf_dotless_loop"),
)

_HTR_TRACKED_CHARS: tuple[str, ...] = tuple("پچژگڭکیۀہھٮٯں")


def is_non_public_sample(sample: EvaluatedLineSample) -> bool:
    """Return True when a sample belongs to a restricted or local-only non-public source."""
    return sample.access_control_policy != "public_open"


def redact_non_public_line_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Redact line text and asset paths when ``access_control_policy != 'public_open'``."""
    if payload.get("access_control_policy", "public_open") == "public_open":
        return payload
    redacted = dict(payload)
    for key in (
        "ref_text_raw",
        "pred_text_raw",
        "ref_text_normalized",
        "pred_text_normalized",
        "ref_text_search",
        "pred_text_search",
        "crop_rel_path",
        "ref_codepoints_hex",
        "pred_codepoints_hex",
    ):
        if key in redacted and redacted[key] is not None:
            redacted[key] = REDACTED_PLACEHOLDER
    redacted["redacted_for_privacy"] = True
    return redacted


def classify_htr_line_error_type(sample: EvaluatedLineSample) -> tuple[str, str]:
    """Distinguish clear model recognition errors from ambiguous handwriting and uncertain ground truth."""
    if sample.pred_text_raw == sample.ref_text_raw:
        return (
            "exact_match",
            "Model prediction matches diplomatic ground truth verbatim.",
        )

    if sample.transcription_confidence == "low" or "[[" in sample.ref_text_raw:
        return (
            "uncertain_ground_truth",
            "Reference line has low transcription confidence or unresolved [[...]] uncertainty marker; "
            "do not attribute mismatch solely to the HTR model.",
        )

    if sample.legibility in ("partly_legible", "difficult") or sample.reviewer_ambiguity_flag:
        return (
            "ambiguous_handwriting",
            f"Handwriting legibility is '{sample.legibility}' (reviewer_ambiguity_flag={sample.reviewer_ambiguity_flag}); "
            "inspect crop to separate scribal ambiguity from model misreading.",
        )

    return (
        "recognition_error",
        "Clear handwriting with high/medium transcription confidence; mismatch is a model recognition error.",
    )


def collect_htr_ambiguity_confusions(samples: Sequence[EvaluatedLineSample]) -> dict[str, Any]:
    """Quantify Rik'a-typical dot/ligature/stroke confusions, abbreviations, and rare HTR glyphs."""
    group_counts: Counter[tuple[str, str, str]] = Counter()
    tracked_ref: Counter[str] = Counter()
    tracked_err: Counter[str] = Counter()

    lam_alif_ref = 0
    lam_alif_exact = 0

    for sample in samples:
        for word_ref, word_pred in zip(sample.ref_text_raw.split(), sample.pred_text_raw.split()):
            if "لا" in word_ref:
                lam_alif_ref += 1
                if word_ref == word_pred:
                    lam_alif_exact += 1

        for op in sample.raw_metrics.char_alignment.ops:
            if op.op == EditOperationKind.MATCH:
                assert op.ref_token is not None
                if op.ref_token in _HTR_TRACKED_CHARS:
                    tracked_ref[op.ref_token] += 1
            elif op.op == EditOperationKind.DELETION:
                assert op.ref_token is not None
                if op.ref_token in _HTR_TRACKED_CHARS:
                    tracked_ref[op.ref_token] += 1
                    tracked_err[op.ref_token] += 1
            elif op.op == EditOperationKind.SUBSTITUTION:
                assert op.ref_token is not None and op.hyp_token is not None
                r_ch, h_ch = op.ref_token, op.hyp_token
                if r_ch in _HTR_TRACKED_CHARS:
                    tracked_ref[r_ch] += 1
                    tracked_err[r_ch] += 1
                for grp, cat in _HTR_AMBIGUITY_GROUPS:
                    if r_ch in grp and h_ch in grp:
                        group_counts[(r_ch, h_ch, cat)] += 1

    tracked_rows: list[dict[str, Any]] = []
    for ch in _HTR_TRACKED_CHARS:
        tot = tracked_ref.get(ch, 0)
        err = tracked_err.get(ch, 0)
        if tot > 0:
            tracked_rows.append(
                {
                    "char": ch,
                    "codepoint": f"U+{ord(ch):04X}",
                    "ref_count": tot,
                    "errors": err,
                    "error_rate": round(err / tot, 6),
                }
            )

    abbrev_samples = [s for s in samples if s.contains_abbreviation]
    non_abbrev_samples = [s for s in samples if not s.contains_abbreviation]

    return {
        "htr_tracked_char_stats": tracked_rows,
        "rika_ambiguity_confusions": [
            {"ref": r, "pred": h, "count": cnt, "category": cat}
            for (r, h, cat), cnt in group_counts.most_common(25)
        ],
        "lam_alif_ligature_stats": {
            "ref_words_with_lam_alif": lam_alif_ref,
            "exact_matched_lam_alif_words": lam_alif_exact,
        },
        "abbreviation_line_breakdown": {
            "with_abbreviation": aggregate_line_metrics(s.raw_metrics for s in abbrev_samples).to_dict(),
            "without_abbreviation": aggregate_line_metrics(
                s.raw_metrics for s in non_abbrev_samples
            ).to_dict(),
        },
    }


def _group_htr_raw_and_search(
    samples: Sequence[EvaluatedLineSample],
    key_fn: Any,
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[EvaluatedLineSample]] = defaultdict(list)
    for s in samples:
        buckets[str(key_fn(s))].append(s)
    out: dict[str, dict[str, Any]] = {}
    for k in sorted(buckets):
        items = buckets[k]
        raw_d = aggregate_line_metrics(s.raw_metrics for s in items).to_dict()
        search_d = aggregate_line_metrics(
            (s.search_metrics or s.normalized_metrics) for s in items
        ).to_dict()
        raw_d["search_micro_cer"] = search_d["micro_cer"]
        raw_d["search_micro_wer"] = search_d["micro_wer"]
        out[k] = raw_d
    return out


def _compose_banners(
    *,
    writer_split_audit: dict[str, Any] | None,
    experiment_kind: str | None,
    has_non_public: bool,
) -> list[str]:
    banners: list[str] = []
    if writer_split_audit:
        regime = str(writer_split_audit.get("writer_regime", "unspecified"))
        banner = str(writer_split_audit.get("banner_text", ""))
        if regime == "writer_disjoint":
            banners.append(f"WRITER REGIME [WRITER-DISJOINT]: {banner}")
        elif regime == "writer_seen_document_disjoint":
            banners.append(f"WRITER REGIME [WRITER-SEEN]: {banner}")
        else:
            banners.append(f"WRITER REGIME [WRITER-UNVERIFIED]: {banner}")
    else:
        banners.append(
            "WRITER REGIME [UNVERIFIED]: No writer_split_audit.json supplied; verify writer overlap before interpreting CER/WER."
        )

    eff_exp = experiment_kind or (
        str(writer_split_audit.get("experiment_kind")) if writer_split_audit else ""
    )
    if eff_exp.startswith("synthetic_"):
        banners.append(
            "SYNTHETIC PSEUDO-HANDWRITING — PIPELINE VALIDATION ONLY — NOT REAL OTTOMAN RIK'A HTR ACCURACY."
        )
    if has_non_public:
        banners.append(
            "PRIVACY REDACTION ACTIVE: Non-public_open manuscript lines and crop paths are redacted from report outputs."
        )
    return banners


def build_htr_ambiguity_gallery(
    samples: Sequence[EvaluatedLineSample],
    *,
    crop_paths_by_line: dict[tuple[str, str, str], str] | None = None,
    max_per_category: int = 5,
    writer_split_audit: dict[str, Any] | None = None,
    experiment_kind: str | None = None,
) -> dict[str, Any]:
    """Build a candidate ambiguity/ligature/error gallery marked ``awaiting_human_review``."""
    counts: Counter[str] = Counter()
    buckets: dict[str, list[tuple[EvaluatedLineSample, str]]] = defaultdict(list)

    for sample in samples:
        err_type, rationale = classify_htr_line_error_type(sample)
        counts[err_type] += 1
        buckets[err_type].append((sample, rationale))

    ordered_cats = (
        "recognition_error",
        "ambiguous_handwriting",
        "uncertain_ground_truth",
        "exact_match",
    )
    has_non_public = any(is_non_public_sample(s) for s in samples)
    banners = _compose_banners(
        writer_split_audit=writer_split_audit,
        experiment_kind=experiment_kind,
        has_non_public=has_non_public,
    )

    entries_by_category: dict[str, list[dict[str, Any]]] = {}
    for cat in ordered_cats:
        items = buckets.get(cat, [])
        if cat == "exact_match":
            sorted_items = sorted(
                items,
                key=lambda pair: (-len(pair[0].ref_text_raw), pair[0].writer_id, pair[0].line_id),
            )
        else:
            sorted_items = sorted(
                items,
                key=lambda pair: (-pair[0].raw_metrics.cer, pair[0].writer_id, pair[0].line_id),
            )

        formatted: list[dict[str, Any]] = []
        for sample, rationale in sorted_items[:max_per_category]:
            crop_rel = (
                crop_paths_by_line.get((sample.document_id, sample.page_id, sample.line_id))
                if crop_paths_by_line
                else None
            )
            entry: dict[str, Any] = {
                "document_id": sample.document_id,
                "source_id": sample.source_id,
                "page_id": sample.page_id,
                "line_id": sample.line_id,
                "writer_id": sample.writer_id,
                "handwriting_style": sample.handwriting_style,
                "document_type": sample.document_type,
                "legibility": sample.legibility,
                "transcription_confidence": sample.transcription_confidence,
                "contains_abbreviation": sample.contains_abbreviation,
                "reviewer_ambiguity_flag": sample.reviewer_ambiguity_flag,
                "access_control_policy": sample.access_control_policy,
                "error_type": cat,
                "error_rationale": rationale,
                "ref_text_raw": sample.ref_text_raw,
                "pred_text_raw": sample.pred_text_raw,
                "raw_cer": round(sample.raw_metrics.cer, 6),
                "raw_wer": round(sample.raw_metrics.wer, 6),
                "search_cer": round((sample.search_metrics or sample.normalized_metrics).cer, 6),
                "crop_rel_path": crop_rel,
                "review_state": "awaiting_human_review",
                "reviewer_verdict": None,
            }
            formatted.append(redact_non_public_line_dict(entry))
        entries_by_category[cat] = formatted

    return {
        "schema_version": "p10_htr_ambiguity_gallery_v1",
        "policy_id": "ottoman_htr_diplomatic_v1",
        "review_state": "awaiting_human_review",
        "banners": banners,
        "has_non_public_redactions": has_non_public,
        "total_lines": len(samples),
        "error_type_counts": {cat: counts.get(cat, 0) for cat in ordered_cats},
        "entries_by_category": entries_by_category,
    }


def build_htr_stratified_report(
    samples: Sequence[EvaluatedLineSample],
    *,
    writer_split_audit: dict[str, Any] | None = None,
    experiment_kind: str | None = None,
) -> dict[str, Any]:
    """Build P10 HTR stratified evaluation report separating error sources and writer regimes."""
    has_non_public = any(is_non_public_sample(s) for s in samples)
    banners = _compose_banners(
        writer_split_audit=writer_split_audit,
        experiment_kind=experiment_kind,
        has_non_public=has_non_public,
    )

    error_buckets: dict[str, list[EvaluatedLineSample]] = defaultdict(list)
    for s in samples:
        err_t, _ = classify_htr_line_error_type(s)
        error_buckets[err_t].append(s)

    error_type_summary = {
        cat: aggregate_line_metrics(error_buckets.get(cat, []) and [x.raw_metrics for x in error_buckets[cat]] or []).to_dict()
        for cat in ("exact_match", "recognition_error", "ambiguous_handwriting", "uncertain_ground_truth")
    }

    stratified = {
        "by_writer": _group_htr_raw_and_search(samples, lambda s: s.writer_id),
        "by_source": _group_htr_raw_and_search(samples, lambda s: s.source_id),
        "by_handwriting_style": _group_htr_raw_and_search(samples, lambda s: s.handwriting_style),
        "by_legibility": _group_htr_raw_and_search(samples, lambda s: s.legibility),
        "by_document_type": _group_htr_raw_and_search(samples, lambda s: s.document_type),
        "by_transcription_confidence": _group_htr_raw_and_search(
            samples, lambda s: s.transcription_confidence
        ),
        "by_diacritic_density": _group_htr_raw_and_search(
            samples, lambda s: s.diacritic_density_bucket
        ),
    }

    return {
        "schema_version": "p10_htr_stratified_analysis_v1",
        "profile_id": "ottoman_handwritten",
        "banners": banners,
        "has_non_public_redactions": has_non_public,
        "writer_split_audit": writer_split_audit,
        "total_lines": len(samples),
        "error_type_breakdown": error_type_summary,
        "stratified_metrics": stratified,
        "ambiguity_confusions": collect_htr_ambiguity_confusions(samples),
    }


def _md_htr_table(rows: list[tuple[str, dict[str, Any]]]) -> list[str]:
    out = [
        "| Group | Lines | Exact Match | Raw Micro CER | Raw Micro WER | Search Micro CER |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, m in rows:
        out.append(
            f"| `{label}` | {m['line_count']} | {m['exact_line_matches']}/{m['line_count']} ({m['exact_line_match_rate']:.2%}) | "
            f"{m['micro_cer']:.4f} ({m['micro_cer']:.2%}) | {m['micro_wer']:.4f} ({m['micro_wer']:.2%}) | "
            f"{m.get('search_micro_cer', 0.0):.4f} |"
        )
    return out


def render_htr_stratified_markdown(
    htr_report: dict[str, Any],
    *,
    split_name: str = "test",
) -> str:
    """Render stratified writer/source/style/legibility/document_type HTR Markdown report."""
    lines: list[str] = [
        f"# MIRAS OCR Phase P10 Ottoman HTR Stratified Report (`{split_name}` split)",
        "",
    ]
    for b in htr_report.get("banners", []):
        lines.append(f"> **NOTICE:** {b}")
    if htr_report.get("banners"):
        lines.append("")

    lines.extend(["## 1. Error-Type Separation (Model Error vs. Ambiguity vs. Ground-Truth Uncertainty)", ""])
    err_rows = [
        (k, v)
        for k, v in htr_report.get("error_type_breakdown", {}).items()
    ]
    lines.extend(
        [
            "| Error Category | Lines | Share | Raw Micro CER |",
            "|---|---:|---:|---:|",
        ]
    )
    tot = max(1, int(htr_report.get("total_lines", 0)))
    for k, m in err_rows:
        lines.append(f"| `{k}` | {m['line_count']} | {m['line_count'] / tot:.2%} | {m['micro_cer']:.4f} |")

    strat = htr_report.get("stratified_metrics", {})
    for heading, key in (
        ("2. Breakdown by Writer (Pseudonymous)", "by_writer"),
        ("3. Breakdown by Source", "by_source"),
        ("4. Breakdown by Handwriting Style", "by_handwriting_style"),
        ("5. Breakdown by Line Legibility", "by_legibility"),
        ("6. Breakdown by Document Type", "by_document_type"),
        ("7. Breakdown by Transcription Confidence", "by_transcription_confidence"),
    ):
        lines.extend(["", f"## {heading}", ""])
        rows = list(strat.get(key, {}).items())
        if rows:
            lines.extend(_md_htr_table(rows))
        else:
            lines.append("_No lines in this grouping._")

    amb = htr_report.get("ambiguity_confusions", {})
    abb = amb.get("abbreviation_line_breakdown", {})
    lam = amb.get("lam_alif_ligature_stats", {})
    lines.extend(
        [
            "",
            "## 8. Ligature, Abbreviation & Rik'a-Ambiguity Diagnostics",
            f"- **Lam-Alif (`لا`) Words Matched:** {lam.get('exact_matched_lam_alif_words', 0)}/{lam.get('ref_words_with_lam_alif', 0)}",
            f"- **Lines WITH Abbreviation:** count={abb.get('with_abbreviation', {}).get('line_count', 0)}, raw_micro_cer={abb.get('with_abbreviation', {}).get('micro_cer', 0.0):.4f}",
            f"- **Lines WITHOUT Abbreviation:** count={abb.get('without_abbreviation', {}).get('line_count', 0)}, raw_micro_cer={abb.get('without_abbreviation', {}).get('micro_cer', 0.0):.4f}",
        ]
    )
    if amb.get("rika_ambiguity_confusions"):
        lines.extend(["", "| Ref | Pred | Count | Ambiguity Group |", "|---|---|---:|---|"])
        for item in amb["rika_ambiguity_confusions"][:15]:
            lines.append(
                f"| `{item['ref']}` | `{item['pred']}` | {item['count']} | `{item['category']}` |"
            )

    return "\n".join(lines).rstrip() + "\n"


def render_htr_ambiguity_gallery_markdown(
    gallery: dict[str, Any],
    *,
    split_name: str = "test",
) -> str:
    """Render candidate HTR ambiguity/ligature/error gallery explicitly marked ``awaiting_human_review``."""
    lines: list[str] = [
        f"# MIRAS OCR Phase P10 Ottoman HTR Candidate Ambiguity & Error Gallery (`{split_name}` split)",
        "",
        f"- **Review State:** `{gallery['review_state']}` (candidate machine-selected examples; NOT yet adjudicated by human paleographer)",
        f"- **Editorial Policy:** `{gallery['policy_id']}`",
        f"- **Total Evaluated Lines:** {gallery['total_lines']}",
        "",
    ]
    for b in gallery.get("banners", []):
        lines.append(f"> **NOTICE:** {b}")
    if gallery.get("banners"):
        lines.append("")

    lines.extend(["## 1. Error-Type Counts", "", "| Error Type | Count | Share |", "|---|---:|---:|"])
    tot = max(1, int(gallery["total_lines"]))
    for cat, cnt in gallery["error_type_counts"].items():
        lines.append(f"| `{cat}` | {cnt} | {cnt / tot:.2%} |")

    titles = {
        "recognition_error": "2. Candidate Model Recognition Errors (Clear Writing)",
        "ambiguous_handwriting": "3. Candidate Ambiguous Handwriting Lines",
        "uncertain_ground_truth": "4. Candidate Uncertain Ground-Truth Lines",
        "exact_match": "5. Exact Diplomatic Matches",
    }
    for cat, heading in titles.items():
        lines.extend(["", f"## {heading}", ""])
        items = gallery["entries_by_category"].get(cat, [])
        if not items:
            lines.append("_No lines in this category._")
            continue
        for item in items:
            lines.extend(
                [
                    f"### `{item['document_id']}/{item['page_id']}/{item['line_id']}`",
                    f"- **Writer / Style / Type / Legibility / Confidence:** `{item['writer_id']}` | `{item['handwriting_style']}` | `{item['document_type']}` | `legibility={item['legibility']}` | `confidence={item['transcription_confidence']}`",
                    f"- **Metrics:** `raw_CER={item['raw_cer']:.4f}`, `raw_WER={item['raw_wer']:.4f}`, `search_CER={item['search_cer']:.4f}`",
                    f"- **REF raw :** `{item['ref_text_raw']}`",
                    f"- **PRED raw:** `{item['pred_text_raw']}`",
                    f"- **Rationale:** {item['error_rationale']}",
                    f"- **Review State / Verdict:** `{item['review_state']}` / `reviewer_verdict={item['reviewer_verdict']}`",
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"
