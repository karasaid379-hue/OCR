"""Arabic HTR (P11) stratified evaluation, disputed-GT adjudication gallery, and printed-vs-HTR benchmark."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import html
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from src.datasets.arabic_htr_audit import ALLOWED_ARABIC_HTR_STYLES
from src.evaluation.htr_analysis import (
    REDACTED_PLACEHOLDER,
    is_non_public_sample,
    redact_non_public_line_dict,
)
from src.evaluation.metrics import (
    EditOperationKind,
    EvaluatedLineSample,
    aggregate_line_metrics,
    build_evaluated_line_sample,
    compute_line_metrics,
    evaluate_line_predictions,
)
from src.unicode_text.arabic_unicode import (
    fold_historical_arabic_archaic_letters_for_search,
    normalize_arabic_alef_variants_for_search,
)

if TYPE_CHECKING:
    from src.datasets.validation import ResolvedLineRecord

_AR_HTR_AMBIGUITY_GROUPS: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset("بتثنيٮ"), "ar_htr_tooth_dot_or_unpointed_rasm"),
    (frozenset("جحخ"), "ar_htr_hah_group_dots"),
    (frozenset("سش"), "ar_htr_seen_sheen_flattened_teeth"),
    (frozenset("دذر"), "ar_htr_dal_thal_ra_curve"),
    (frozenset("فقڢڧٯ"), "ar_htr_maghrebi_vs_mashriqi_feh_qaf"),
    (frozenset("هةھ"), "ar_htr_ha_ta_marbuta_heh_loop"),
    (frozenset("ىي"), "ar_htr_alif_maqsura_vs_ya"),
    (frozenset("نں"), "ar_htr_nun_vs_dotless_nun"),
)

_AR_HTR_TRACKED_CHARS: tuple[str, ...] = tuple("ٮٯڢڧںھ٭ٰةىء")

HUMAN_DISPUTE_REVIEW_PROCEDURE: tuple[str, ...] = (
    "1. Flag disputed lines with dispute_status='disputed_pending_adjudication' and >= 2 candidate readings.",
    "2. Keep disputed_ground_truth separate from clean recognition_error metrics so GT disagreement is never misattributed to the CRNN.",
    "3. Senior paleographer (adjudicator_id != annotator_id) inspects the full uncropped folio image alongside the line crop without guessing uninked dots.",
    "4. Either commit the paleographically attested reading (dispute_status='adjudicated' + AuditEvent) or mark [[UNCERTAIN:<cand>]] / [[ILLEGIBLE]] (excluded from CTC targets).",
    "5. Keep non-public_open manuscript lines and crop paths redacted ([REDACTED_NON_PUBLIC_SOURCE]) in exported galleries and logs.",
)


def _line_len_bucket(ref_chars: int) -> str:
    if ref_chars <= 20:
        return "short_1_20"
    if ref_chars <= 45:
        return "medium_21_45"
    return "long_46_plus"


def classify_ar_htr_line_error_type(sample: EvaluatedLineSample) -> tuple[str, str]:
    """Separate clean recognition errors from disputed GT, uncertain GT, and ambiguous handwriting."""
    if sample.dispute_status == "disputed_pending_adjudication":
        return (
            "disputed_ground_truth",
            "Ground truth has competing candidate readings awaiting senior paleographic adjudication; "
            "do not count discrepancy solely against model recognition.",
        )

    if sample.pred_text_raw == sample.ref_text_raw:
        return (
            "exact_match",
            "Model prediction matches diplomatic Arabic HTR ground truth verbatim.",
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


def collect_ar_htr_confusions(samples: Sequence[EvaluatedLineSample]) -> dict[str, Any]:
    """Quantify Arabic manuscript confusions (Maghrebi pointing, dotless rasm, ligatures, abbreviations)."""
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
                if op.ref_token in _AR_HTR_TRACKED_CHARS:
                    tracked_ref[op.ref_token] += 1
            elif op.op == EditOperationKind.DELETION:
                assert op.ref_token is not None
                if op.ref_token in _AR_HTR_TRACKED_CHARS:
                    tracked_ref[op.ref_token] += 1
                    tracked_err[op.ref_token] += 1
            elif op.op == EditOperationKind.SUBSTITUTION:
                assert op.ref_token is not None and op.hyp_token is not None
                r_ch, h_ch = op.ref_token, op.hyp_token
                if r_ch in _AR_HTR_TRACKED_CHARS:
                    tracked_ref[r_ch] += 1
                    tracked_err[r_ch] += 1
                for grp, cat in _AR_HTR_AMBIGUITY_GROUPS:
                    if r_ch in grp and h_ch in grp:
                        group_counts[(r_ch, h_ch, cat)] += 1

    tracked_rows: list[dict[str, Any]] = []
    for ch in _AR_HTR_TRACKED_CHARS:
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
        "ar_htr_tracked_char_stats": tracked_rows,
        "ar_htr_ambiguity_confusions": [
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


def _group_ar_htr_metrics(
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
        norm_d = aggregate_line_metrics(s.normalized_metrics for s in items).to_dict()
        search_d = aggregate_line_metrics(
            (s.search_metrics or s.normalized_metrics) for s in items
        ).to_dict()
        hist_folded_d = aggregate_line_metrics(
            [
                compute_line_metrics(
                    normalize_arabic_alef_variants_for_search(
                        fold_historical_arabic_archaic_letters_for_search(s.ref_text_search)
                    ),
                    normalize_arabic_alef_variants_for_search(
                        fold_historical_arabic_archaic_letters_for_search(s.pred_text_search)
                    ),
                )
                for s in items
            ]
        ).to_dict()
        raw_d["normalized_micro_cer"] = norm_d["micro_cer"]
        raw_d["search_micro_cer"] = search_d["micro_cer"]
        raw_d["search_micro_wer"] = search_d["micro_wer"]
        raw_d["historical_folded_search_micro_cer"] = hist_folded_d["micro_cer"]
        out[k] = raw_d
    return out


def _compose_ar_htr_banners(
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
            "SYNTHETIC ARABIC PSEUDO-HANDWRITING — PIPELINE VALIDATION ONLY — NOT REAL ARCHIVAL ARABIC HTR ACCURACY."
        )
    if has_non_public:
        banners.append(
            "PRIVACY REDACTION ACTIVE: Non-public_open manuscript lines and crop paths are redacted from report outputs."
        )
    return banners


def _derive_default_style_support(
    samples: Sequence[EvaluatedLineSample],
    *,
    writer_split_audit: dict[str, Any] | None,
    experiment_kind: str | None,
) -> dict[str, dict[str, Any]]:
    if writer_split_audit and isinstance(writer_split_audit.get("style_support_matrix"), dict):
        return dict(writer_split_audit["style_support_matrix"])

    is_synth = (experiment_kind or "").startswith("synthetic_") or (
        writer_split_audit is not None
        and str(writer_split_audit.get("experiment_kind", "")).startswith("synthetic_")
    )
    by_style: dict[str, list[EvaluatedLineSample]] = defaultdict(list)
    for s in samples:
        by_style[s.handwriting_style].append(s)

    out: dict[str, dict[str, Any]] = {}
    for st in ALLOWED_ARABIC_HTR_STYLES:
        items = by_style.get(st, [])
        writers = sorted({s.writer_id for s in items if s.writer_id not in ("unspecified", "unknown")})
        if not items:
            out[st] = {
                "status": "unsupported",
                "support_label": "unsupported",
                "distinct_writers": 0,
                "eval_lines": 0,
                "reason": f"0 lines evaluated for style '{st}'.",
            }
        elif is_synth:
            out[st] = {
                "status": "experimental_synthetic_pipeline_only",
                "support_label": "experimental",
                "distinct_writers": len(writers),
                "eval_lines": len(items),
                "reason": "Synthetic pipeline-validation cohort only; explicitly experimental.",
            }
        elif len(writers) >= 3 and len(items) >= 50:
            out[st] = {
                "status": "supported_evaluated",
                "support_label": "supported",
                "distinct_writers": len(writers),
                "eval_lines": len(items),
                "reason": "Evaluated with >=3 writers and >=50 held-out lines.",
            }
        else:
            out[st] = {
                "status": "experimental_insufficient_data",
                "support_label": "experimental",
                "distinct_writers": len(writers),
                "eval_lines": len(items),
                "reason": f"Insufficient held-out writers/lines ({len(writers)} writers, {len(items)} lines); marked experimental.",
            }
    return out


def build_ar_htr_stratified_report(
    samples: Sequence[EvaluatedLineSample],
    *,
    writer_split_audit: dict[str, Any] | None = None,
    experiment_kind: str | None = None,
    style_support_matrix: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build P11 Arabic HTR stratified evaluation report across writer, style, source, quality, and length."""
    has_non_public = any(is_non_public_sample(s) for s in samples)
    banners = _compose_ar_htr_banners(
        writer_split_audit=writer_split_audit,
        experiment_kind=experiment_kind,
        has_non_public=has_non_public,
    )
    support_mat = style_support_matrix or _derive_default_style_support(
        samples,
        writer_split_audit=writer_split_audit,
        experiment_kind=experiment_kind,
    )

    error_buckets: dict[str, list[EvaluatedLineSample]] = defaultdict(list)
    for s in samples:
        err_t, _ = classify_ar_htr_line_error_type(s)
        error_buckets[err_t].append(s)

    error_cats = (
        "exact_match",
        "recognition_error",
        "ambiguous_handwriting",
        "uncertain_ground_truth",
        "disputed_ground_truth",
    )
    error_type_summary = {
        cat: aggregate_line_metrics(
            [x.raw_metrics for x in error_buckets.get(cat, [])]
        ).to_dict()
        for cat in error_cats
    }

    by_style_raw = _group_ar_htr_metrics(samples, lambda s: s.handwriting_style)
    for st_name, st_metrics in by_style_raw.items():
        sup = support_mat.get(st_name, {})
        st_metrics["support_label"] = sup.get("support_label", "experimental")
        st_metrics["support_status"] = sup.get("status", "experimental_insufficient_data")

    stratified = {
        "by_writer": _group_ar_htr_metrics(samples, lambda s: s.writer_id),
        "by_handwriting_style": by_style_raw,
        "by_source": _group_ar_htr_metrics(samples, lambda s: s.source_id),
        "by_source_tradition": _group_ar_htr_metrics(samples, lambda s: s.source_tradition),
        "by_scan_quality": _group_ar_htr_metrics(samples, lambda s: s.scan_quality),
        "by_line_length": _group_ar_htr_metrics(
            samples, lambda s: _line_len_bucket(len(s.ref_text_raw))
        ),
        "by_legibility": _group_ar_htr_metrics(samples, lambda s: s.legibility),
        "by_manuscript_type": _group_ar_htr_metrics(samples, lambda s: s.manuscript_type),
        "by_diacritic_density": _group_ar_htr_metrics(samples, lambda s: s.diacritic_density_bucket),
        "by_dispute_status": _group_ar_htr_metrics(samples, lambda s: s.dispute_status),
    }

    return {
        "schema_version": "p11_ar_htr_stratified_analysis_v1",
        "profile_id": "ar_handwritten",
        "banners": banners,
        "has_non_public_redactions": has_non_public,
        "writer_split_audit": writer_split_audit,
        "style_support_matrix": support_mat,
        "total_lines": len(samples),
        "error_type_breakdown": error_type_summary,
        "stratified_metrics": stratified,
        "ar_htr_confusions": collect_ar_htr_confusions(samples),
    }


def build_ar_htr_dispute_and_failure_gallery(
    samples: Sequence[EvaluatedLineSample],
    *,
    crop_paths_by_line: dict[tuple[str, str, str], str] | None = None,
    max_per_category: int = 5,
    writer_split_audit: dict[str, Any] | None = None,
    experiment_kind: str | None = None,
) -> dict[str, Any]:
    """Build representative failure gallery and disputed ground-truth adjudication queue."""
    counts: Counter[str] = Counter()
    buckets: dict[str, list[tuple[EvaluatedLineSample, str]]] = defaultdict(list)

    for sample in samples:
        err_type, rationale = classify_ar_htr_line_error_type(sample)
        counts[err_type] += 1
        buckets[err_type].append((sample, rationale))

    ordered_cats = (
        "disputed_ground_truth",
        "recognition_error",
        "ambiguous_handwriting",
        "uncertain_ground_truth",
        "exact_match",
    )
    has_non_public = any(is_non_public_sample(s) for s in samples)
    banners = _compose_ar_htr_banners(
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
            is_priv = is_non_public_sample(sample)
            cands = (
                [REDACTED_PLACEHOLDER]
                if (is_priv and sample.disputed_candidate_readings)
                else list(sample.disputed_candidate_readings)
            )
            entry: dict[str, Any] = {
                "document_id": sample.document_id,
                "source_id": sample.source_id,
                "page_id": sample.page_id,
                "line_id": sample.line_id,
                "writer_id": sample.writer_id,
                "handwriting_style": sample.handwriting_style,
                "source_tradition": sample.source_tradition,
                "manuscript_type": sample.manuscript_type,
                "scan_quality": sample.scan_quality,
                "legibility": sample.legibility,
                "transcription_confidence": sample.transcription_confidence,
                "dispute_status": sample.dispute_status,
                "disputed_candidate_readings": cands,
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
        "schema_version": "p11_ar_htr_dispute_gallery_v1",
        "policy_id": "ar_htr_diplomatic_v1",
        "review_state": "awaiting_human_review",
        "human_review_procedure": list(HUMAN_DISPUTE_REVIEW_PROCEDURE),
        "banners": banners,
        "has_non_public_redactions": has_non_public,
        "total_lines": len(samples),
        "error_type_counts": {cat: counts.get(cat, 0) for cat in ordered_cats},
        "entries_by_category": entries_by_category,
    }


def _md_ar_htr_table(rows: list[tuple[str, dict[str, Any]]], *, include_support: bool = False) -> list[str]:
    if include_support:
        out = [
            "| Group | Support | Lines | Exact Match | Raw Micro CER | Raw Micro WER | Search Micro CER | Hist-Folded CER |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for label, m in rows:
            out.append(
                f"| `{label}` | `{m.get('support_label', 'experimental')}` (`{m.get('support_status', '')}`) | "
                f"{m['line_count']} | {m['exact_line_matches']}/{m['line_count']} ({m['exact_line_match_rate']:.2%}) | "
                f"{m['micro_cer']:.4f} ({m['micro_cer']:.2%}) | {m['micro_wer']:.4f} ({m['micro_wer']:.2%}) | "
                f"{m.get('search_micro_cer', 0.0):.4f} | {m.get('historical_folded_search_micro_cer', 0.0):.4f} |"
            )
        return out

    out = [
        "| Group | Lines | Exact Match | Raw Micro CER | Raw Micro WER | Search Micro CER | Hist-Folded CER |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in rows:
        out.append(
            f"| `{label}` | {m['line_count']} | {m['exact_line_matches']}/{m['line_count']} ({m['exact_line_match_rate']:.2%}) | "
            f"{m['micro_cer']:.4f} ({m['micro_cer']:.2%}) | {m['micro_wer']:.4f} ({m['micro_wer']:.2%}) | "
            f"{m.get('search_micro_cer', 0.0):.4f} | {m.get('historical_folded_search_micro_cer', 0.0):.4f} |"
        )
    return out


def render_ar_htr_stratified_markdown(
    htr_report: dict[str, Any],
    *,
    split_name: str = "test",
) -> str:
    """Render stratified writer/style/source/scan-quality/line-length Arabic HTR Markdown report."""
    lines: list[str] = [
        f"# MIRAS OCR Phase P11 Arabic Handwritten (HTR) Stratified Report (`{split_name}` split)",
        "",
    ]
    for b in htr_report.get("banners", []):
        lines.append(f"> **NOTICE:** {b}")
    if htr_report.get("banners"):
        lines.append("")

    lines.extend(["## 1. Style Support Status Matrix (`supported` vs. `experimental` vs. `unsupported`)", ""])
    lines.extend(
        [
            "| Style | Support Label | Status | Writers | Eval / Split Lines | Rationale |",
            "|---|---|---|---:|---|---|",
        ]
    )
    for st_name, st_info in htr_report.get("style_support_matrix", {}).items():
        if "split_line_counts" in st_info:
            lc = st_info["split_line_counts"]
            l_desc = f"train={lc.get('train', 0)}, val={lc.get('val', 0)}, test={lc.get('test', 0)}"
        else:
            l_desc = f"eval={st_info.get('eval_lines', 0)}"
        lines.append(
            f"| `{st_name}` | `{st_info.get('support_label')}` | `{st_info.get('status')}` | "
            f"{st_info.get('distinct_writers', 0)} | {l_desc} | {st_info.get('reason', '')} |"
        )

    lines.extend(["", "## 2. Error-Type Separation (Model Error vs. Ambiguity vs. Disputed GT)", ""])
    lines.extend(["| Error Category | Lines | Share | Raw Micro CER |", "|---|---:|---:|---:|"])
    tot = max(1, int(htr_report.get("total_lines", 0)))
    for k, m in htr_report.get("error_type_breakdown", {}).items():
        lines.append(f"| `{k}` | {m['line_count']} | {m['line_count'] / tot:.2%} | {m['micro_cer']:.4f} |")

    strat = htr_report.get("stratified_metrics", {})
    for heading, key, inc_sup in (
        ("3. Breakdown by Handwriting Style", "by_handwriting_style", True),
        ("4. Breakdown by Writer (Pseudonymous)", "by_writer", False),
        ("5. Breakdown by Source", "by_source", False),
        ("6. Breakdown by Source Tradition", "by_source_tradition", False),
        ("7. Breakdown by Scan Quality", "by_scan_quality", False),
        ("8. Breakdown by Line Length", "by_line_length", False),
        ("9. Breakdown by Line Legibility", "by_legibility", False),
        ("10. Breakdown by Manuscript Type", "by_manuscript_type", False),
        ("11. Breakdown by Dispute Status", "by_dispute_status", False),
    ):
        lines.extend(["", f"## {heading}", ""])
        rows = list(strat.get(key, {}).items())
        if rows:
            lines.extend(_md_ar_htr_table(rows, include_support=inc_sup))
        else:
            lines.append("_No lines in this grouping._")

    amb = htr_report.get("ar_htr_confusions", {})
    abb = amb.get("abbreviation_line_breakdown", {})
    lam = amb.get("lam_alif_ligature_stats", {})
    lines.extend(
        [
            "",
            "## 12. Arabic HTR Ligature, Abbreviation & Manuscript Confusion Diagnostics",
            f"- **Lam-Alif (`لا`) Words Matched:** {lam.get('exact_matched_lam_alif_words', 0)}/{lam.get('ref_words_with_lam_alif', 0)}",
            f"- **Lines WITH Abbreviation:** count={abb.get('with_abbreviation', {}).get('line_count', 0)}, raw_micro_cer={abb.get('with_abbreviation', {}).get('micro_cer', 0.0):.4f}",
            f"- **Lines WITHOUT Abbreviation:** count={abb.get('without_abbreviation', {}).get('line_count', 0)}, raw_micro_cer={abb.get('without_abbreviation', {}).get('micro_cer', 0.0):.4f}",
        ]
    )
    if amb.get("ar_htr_ambiguity_confusions"):
        lines.extend(["", "| Ref | Pred | Count | Confusion Category |", "|---|---|---:|---|"])
        for item in amb["ar_htr_ambiguity_confusions"][:15]:
            lines.append(
                f"| `{item['ref']}` | `{item['pred']}` | {item['count']} | `{item['category']}` |"
            )

    return "\n".join(lines).rstrip() + "\n"


def render_ar_htr_dispute_gallery_markdown(
    gallery: dict[str, Any],
    *,
    split_name: str = "test",
) -> str:
    """Render Arabic HTR disputed ground-truth adjudication & representative failure gallery."""
    lines: list[str] = [
        f"# MIRAS OCR Phase P11 Arabic HTR Disputed Ground-Truth & Failure Gallery (`{split_name}` split)",
        "",
        f"- **Review State:** `{gallery['review_state']}`",
        f"- **Editorial Policy:** `{gallery['policy_id']}`",
        f"- **Total Evaluated Lines:** {gallery['total_lines']}",
        "",
    ]
    for b in gallery.get("banners", []):
        lines.append(f"> **NOTICE:** {b}")
    if gallery.get("banners"):
        lines.append("")

    lines.extend(["## 1. Human-Review Procedure for Disputed Ground Truth", ""])
    for step in gallery.get("human_review_procedure", []):
        lines.append(f"- {step}")

    lines.extend(["", "## 2. Error & Dispute Category Counts", "", "| Category | Count | Share |", "|---|---:|---:|"])
    tot = max(1, int(gallery["total_lines"]))
    for cat, cnt in gallery["error_type_counts"].items():
        lines.append(f"| `{cat}` | {cnt} | {cnt / tot:.2%} |")

    titles = {
        "disputed_ground_truth": "3. Disputed Ground-Truth Lines (Awaiting Paleographic Adjudication)",
        "recognition_error": "4. Representative Model Recognition Failures (Clear Writing)",
        "ambiguous_handwriting": "5. Ambiguous Handwriting Lines",
        "uncertain_ground_truth": "6. Uncertain Ground-Truth Lines",
        "exact_match": "7. Exact Diplomatic Matches",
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
                    f"- **Writer / Style / Tradition / Quality:** `{item['writer_id']}` | `{item['handwriting_style']}` | `{item['source_tradition']}` | `{item['scan_quality']}` | `legibility={item['legibility']}`",
                    f"- **Metrics:** `raw_CER={item['raw_cer']:.4f}`, `raw_WER={item['raw_wer']:.4f}`, `search_CER={item['search_cer']:.4f}`",
                    f"- **REF raw :** `{item['ref_text_raw']}`",
                    f"- **PRED raw:** `{item['pred_text_raw']}`",
                ]
            )
            if item.get("disputed_candidate_readings"):
                lines.append(
                    "- **Competing Candidate Readings:** "
                    + " | ".join(f"`{c}`" for c in item["disputed_candidate_readings"])
                )
            lines.extend(
                [
                    f"- **Rationale:** {item['error_rationale']}",
                    f"- **Review State / Verdict:** `{item['review_state']}` / `reviewer_verdict={item['reviewer_verdict']}`",
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"


def _evaluate_recognizer_on_ar_htr_records(
    *,
    recognizer: Any,
    records: tuple[ResolvedLineRecord, ...],
    recipe_name: str,
    doc_metadata: dict[str, dict[str, Any]],
    line_metadata: dict[str, dict[str, Any]],
    batch_size: int = 16,
) -> list[EvaluatedLineSample]:
    from src.datasets.line_dataset import _load_crop_uint8_array, load_preprocessing_recipe

    prep = load_preprocessing_recipe(recipe_name)
    raw_arrays: list[Any] = []
    for rec in records:
        arr = _load_crop_uint8_array(rec)
        if prep is not None:
            arr = prep.run(arr).output_image.data
        raw_arrays.append(arr)

    samples: list[EvaluatedLineSample] = []
    for start in range(0, len(records), batch_size):
        chunk_recs = records[start : start + batch_size]
        chunk_imgs = raw_arrays[start : start + batch_size]
        preds = recognizer.predict_batch(
            chunk_imgs,
            document_ids=[r.entry["document_id"] for r in chunk_recs],
            page_ids=[r.entry["page_id"] for r in chunk_recs],
            line_ids=[r.entry["line_id"] for r in chunk_recs],
            reading_orders=[r.entry["order_index"] for r in chunk_recs],
        )
        for rec, pred in zip(chunk_recs, preds):
            entry = rec.entry
            dmeta = doc_metadata.get(entry["document_id"], {})
            lmeta = line_metadata.get(f"{entry['page_id']}::{entry['line_id']}", {})
            samples.append(
                build_evaluated_line_sample(
                    line_id=entry["line_id"],
                    document_id=entry["document_id"],
                    source_id=entry["source_id"],
                    page_id=entry["page_id"],
                    profile_id="ar_handwritten",
                    ref_text_raw=entry["text_raw"],
                    pred_text_raw=pred.text_raw,
                    normalization_policy_id="ar_historical_norm_v1",
                    confidence=pred.confidence,
                    font_style=str(entry.get("handwriting_style") or dmeta.get("known_style") or "unspecified"),
                    scan_quality=str(dmeta.get("scan_quality", "unspecified")),
                    preprocessing_recipe=recipe_name,
                    diacritics_status=str(entry.get("diacritics_status", "not_applicable")),
                    writer_id=str(entry.get("writer_id") or dmeta.get("writer_id") or "unspecified"),
                    handwriting_style=str(entry.get("handwriting_style") or dmeta.get("known_style") or "unspecified"),
                    source_tradition=str(dmeta.get("source_tradition", "unspecified")),
                    manuscript_type=str(dmeta.get("manuscript_type", "unspecified")),
                    document_type=str(dmeta.get("manuscript_type", "unspecified")),
                    legibility=str(lmeta.get("legibility", "unspecified")),
                    transcription_confidence=str(lmeta.get("transcription_confidence", "unspecified")),
                    reviewer_ambiguity_flag=bool(lmeta.get("reviewer_ambiguity_flag", False)),
                    contains_abbreviation=bool(lmeta.get("contains_abbreviation", False)),
                    contains_insertion=bool(lmeta.get("contains_insertion", False)),
                    contains_deletion=bool(lmeta.get("contains_deletion", False)),
                    dispute_status=str(lmeta.get("dispute_status", "none")),
                    disputed_candidate_readings=tuple(
                        str(c) for c in lmeta.get("disputed_candidate_readings", [])
                    ),
                    access_control_policy=str(dmeta.get("access_control_policy", "public_open")),
                )
            )
    return samples


def run_controlled_arabic_htr_vs_printed_comparison(
    *,
    htr_checkpoint: str | Path,
    modern_print_checkpoint: str | Path,
    historical_print_checkpoint: str | Path,
    htr_manifest: str | Path,
    data_root: str | Path | None = None,
    document_metadata_path: str | Path | None = None,
    htr_line_metadata_path: str | Path | None = None,
    split_name: str = "test",
    htr_recipe: str = "no_preprocessing",
    printed_recipe: str = "no_preprocessing",
    device: str | torch.device = "cpu",
    output_dir: str | Path | None = None,
    allow_page_split: bool = False,
) -> dict[str, Any]:
    """Benchmark ``ar_handwritten`` vs. ``ar_modern_print`` and ``ar_historical_print`` on held-out HTR lines."""
    from src.datasets.validation import validate_split_manifest_for_training
    from src.recognition import LineRecognizer

    torch_dev = torch.device(device) if not isinstance(device, torch.device) else device
    htr_rec = LineRecognizer.from_checkpoint(
        htr_checkpoint,
        device=torch_dev,
        expected_profile_id="ar_handwritten",
        preprocessing_recipe=htr_recipe,
    )
    mod_rec = LineRecognizer.from_checkpoint(
        modern_print_checkpoint,
        device=torch_dev,
        expected_profile_id="ar_modern_print",
        preprocessing_recipe=printed_recipe,
    )
    hist_rec = LineRecognizer.from_checkpoint(
        historical_print_checkpoint,
        device=torch_dev,
        expected_profile_id="ar_historical_print",
        preprocessing_recipe=printed_recipe,
    )

    val_report, splits = validate_split_manifest_for_training(
        htr_manifest,
        data_root=data_root,
        expected_profile_id="ar_handwritten",
        charset=htr_rec.charset,
        model_config=htr_rec.config,
        require_document_split=not allow_page_split,
        document_metadata_path=document_metadata_path,
    )

    doc_metadata: dict[str, dict[str, Any]] = {}
    experiment_kind = ""
    if document_metadata_path is not None and Path(document_metadata_path).exists():
        raw_meta = json.loads(Path(document_metadata_path).read_text(encoding="utf-8"))
        doc_metadata = dict(raw_meta.get("documents", raw_meta))
        experiment_kind = str(raw_meta.get("experiment_kind", ""))

    line_metadata: dict[str, dict[str, Any]] = {}
    if htr_line_metadata_path is not None and Path(htr_line_metadata_path).exists():
        raw_lm = json.loads(Path(htr_line_metadata_path).read_text(encoding="utf-8"))
        line_metadata = dict(raw_lm.get("lines", raw_lm))

    target_records = splits[split_name]
    htr_samples = _evaluate_recognizer_on_ar_htr_records(
        recognizer=htr_rec,
        records=target_records,
        recipe_name=htr_recipe,
        doc_metadata=doc_metadata,
        line_metadata=line_metadata,
    )
    mod_samples = _evaluate_recognizer_on_ar_htr_records(
        recognizer=mod_rec,
        records=target_records,
        recipe_name=printed_recipe,
        doc_metadata=doc_metadata,
        line_metadata=line_metadata,
    )
    hist_samples = _evaluate_recognizer_on_ar_htr_records(
        recognizer=hist_rec,
        records=target_records,
        recipe_name=printed_recipe,
        doc_metadata=doc_metadata,
        line_metadata=line_metadata,
    )

    htr_eval = evaluate_line_predictions(htr_samples, normalization_policy_id="ar_historical_norm_v1")
    mod_eval = evaluate_line_predictions(mod_samples, normalization_policy_id="ar_historical_norm_v1")
    hist_eval = evaluate_line_predictions(hist_samples, normalization_policy_id="ar_historical_norm_v1")

    htr_vocab = set(htr_rec.charset.characters)
    mod_oov = sorted(htr_vocab - set(mod_rec.charset.characters))
    hist_oov = sorted(htr_vocab - set(hist_rec.charset.characters))

    strat_axes = {
        "by_handwriting_style": lambda s: s.handwriting_style,
        "by_writer": lambda s: s.writer_id,
        "by_scan_quality": lambda s: s.scan_quality,
        "by_line_length": lambda s: _line_len_bucket(len(s.ref_text_raw)),
    }
    strat_comp: dict[str, dict[str, Any]] = {}
    for axis, fn in strat_axes.items():
        g_htr = _group_ar_htr_metrics(htr_samples, fn)
        g_mod = _group_ar_htr_metrics(mod_samples, fn)
        g_hist = _group_ar_htr_metrics(hist_samples, fn)
        strat_comp[axis] = {
            k: {
                "ar_handwritten": g_htr[k],
                "ar_modern_print": g_mod[k],
                "ar_historical_print": g_hist[k],
            }
            for k in sorted(g_htr)
        }

    examples: list[dict[str, Any]] = []
    for h_s, m_s, p_s in sorted(
        zip(htr_samples, mod_samples, hist_samples),
        key=lambda tup: (-(tup[2].raw_metrics.cer - tup[0].raw_metrics.cer), tup[0].line_id),
    )[:8]:
        is_priv = is_non_public_sample(h_s)
        examples.append(
            {
                "document_id": h_s.document_id,
                "page_id": h_s.page_id,
                "line_id": h_s.line_id,
                "handwriting_style": h_s.handwriting_style,
                "writer_id": h_s.writer_id,
                "ref_text_raw": REDACTED_PLACEHOLDER if is_priv else h_s.ref_text_raw,
                "ar_handwritten_pred_raw": REDACTED_PLACEHOLDER if is_priv else h_s.pred_text_raw,
                "ar_handwritten_raw_cer": round(h_s.raw_metrics.cer, 6),
                "ar_modern_print_pred_raw": REDACTED_PLACEHOLDER if is_priv else m_s.pred_text_raw,
                "ar_modern_print_raw_cer": round(m_s.raw_metrics.cer, 6),
                "ar_historical_print_pred_raw": REDACTED_PLACEHOLDER if is_priv else p_s.pred_text_raw,
                "ar_historical_print_raw_cer": round(p_s.raw_metrics.cer, 6),
            }
        )

    htr_cer = float(htr_eval["overall"]["raw"]["micro_cer"])
    mod_cer = float(mod_eval["overall"]["raw"]["micro_cer"])
    hist_cer = float(hist_eval["overall"]["raw"]["micro_cer"])
    report: dict[str, Any] = {
        "schema_version": "p11_controlled_ar_htr_vs_printed_comparison_v1",
        "split_name": split_name,
        "dataset_version": val_report.dataset_version,
        "experiment_kind": experiment_kind,
        "manifest_content_sha256": val_report.manifest_content_sha256,
        "evaluated_line_count": len(target_records),
        "htr_chars_absent_from_modern_print_vocab": mod_oov,
        "htr_chars_absent_from_historical_print_vocab": hist_oov,
        "models": {
            "ar_handwritten": {
                "checkpoint_path": str(Path(htr_checkpoint).resolve()),
                "charset_policy_id": htr_rec.charset.charset_policy_id,
                "charset_vocab_size": htr_rec.charset.vocab_size,
                "evaluation": htr_eval,
            },
            "ar_modern_print": {
                "checkpoint_path": str(Path(modern_print_checkpoint).resolve()),
                "charset_policy_id": mod_rec.charset.charset_policy_id,
                "charset_vocab_size": mod_rec.charset.vocab_size,
                "evaluation": mod_eval,
            },
            "ar_historical_print": {
                "checkpoint_path": str(Path(historical_print_checkpoint).resolve()),
                "charset_policy_id": hist_rec.charset.charset_policy_id,
                "charset_vocab_size": hist_rec.charset.vocab_size,
                "evaluation": hist_eval,
            },
        },
        "delta": {
            "raw_micro_cer_modern_print_minus_htr": round(mod_cer - htr_cer, 6),
            "raw_micro_cer_historical_print_minus_htr": round(hist_cer - htr_cer, 6),
        },
        "stratified_comparison": strat_comp,
        "comparison_examples": examples,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "ar_htr_vs_printed_comparison.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out / "ar_htr_vs_printed_comparison.md").write_text(
            render_ar_htr_vs_printed_markdown(report), encoding="utf-8"
        )
        (out / "ar_htr_vs_printed_rtl_preview.html").write_text(
            render_ar_htr_vs_printed_html_preview(report), encoding="utf-8"
        )

    return report


def render_ar_htr_vs_printed_markdown(report: dict[str, Any]) -> str:
    """Render side-by-side Markdown comparison demonstrating printed OCR non-transfer to Arabic HTR."""
    lines: list[str] = [
        f"# MIRAS OCR Controlled Reference Comparison: `ar_handwritten` vs. Printed Arabic OCR (`{report['split_name']}` split)",
        "",
        f"- **Dataset Version:** `{report['dataset_version']}` (`{report['evaluated_line_count']}` held-out lines)",
        f"- **HTR Chars Absent from `ar_modern_print_v1`:** `{' '.join(report['htr_chars_absent_from_modern_print_vocab'])}`",
        f"- **HTR Chars Absent from `ar_historical_print_v1`:** `{' '.join(report['htr_chars_absent_from_historical_print_vocab'])}`",
        f"- **CER Non-Transfer Gap (`ar_modern_print` minus `ar_handwritten`):** `{report['delta']['raw_micro_cer_modern_print_minus_htr']:+.4f}`",
        f"- **CER Non-Transfer Gap (`ar_historical_print` minus `ar_handwritten`):** `{report['delta']['raw_micro_cer_historical_print_minus_htr']:+.4f}`",
        "",
        "## 1. Overall Metrics (Same Held-Out Arabic HTR Lines)",
        "",
        "| Model Profile | Vocab Size | Raw Micro CER | Raw Micro WER | Exact Match | Search Micro CER |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in ("ar_handwritten", "ar_historical_print", "ar_modern_print"):
        mod = report["models"][label]
        ov = mod["evaluation"]["overall"]
        lines.append(
            f"| `{label}` | {mod['charset_vocab_size']} | "
            f"{ov['raw']['micro_cer']:.4f} ({ov['raw']['micro_cer']:.2%}) | "
            f"{ov['raw']['micro_wer']:.4f} ({ov['raw']['micro_wer']:.2%}) | "
            f"{ov['raw']['exact_line_matches']}/{ov['raw']['line_count']} | "
            f"{ov['search_diacritic_insensitive']['micro_cer']:.4f} |"
        )

    for axis, heading in (
        ("by_handwriting_style", "2. Comparison by Handwriting Style"),
        ("by_scan_quality", "3. Comparison by Scan Quality"),
        ("by_line_length", "4. Comparison by Line Length"),
    ):
        lines.extend(
            [
                "",
                f"## {heading}",
                "",
                "| Group | Lines | `ar_handwritten` CER | `ar_historical_print` CER | `ar_modern_print` CER |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for grp, vals in report["stratified_comparison"][axis].items():
            h_v = vals["ar_handwritten"]
            p_v = vals["ar_historical_print"]
            m_v = vals["ar_modern_print"]
            lines.append(
                f"| `{grp}` | {h_v['line_count']} | {h_v['micro_cer']:.4f} | {p_v['micro_cer']:.4f} | {m_v['micro_cer']:.4f} |"
            )

    lines.extend(["", "## 5. Representative Side-by-Side Predictions", ""])
    for ex in report.get("comparison_examples", [])[:6]:
        lines.extend(
            [
                f"- `{ex['document_id']}/{ex['line_id']}` (`{ex['handwriting_style']}`, `{ex['writer_id']}`):",
                f"  - REF (`text_raw`)         : `{ex['ref_text_raw']}`",
                f"  - `ar_handwritten`       : `{ex['ar_handwritten_pred_raw']}` (CER={ex['ar_handwritten_raw_cer']:.4f})",
                f"  - `ar_historical_print`  : `{ex['ar_historical_print_pred_raw']}` (CER={ex['ar_historical_print_raw_cer']:.4f})",
                f"  - `ar_modern_print`      : `{ex['ar_modern_print_pred_raw']}` (CER={ex['ar_modern_print_raw_cer']:.4f})",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def render_ar_htr_vs_printed_html_preview(report: dict[str, Any]) -> str:
    """Render an RTL HTML preview comparing Arabic HTR vs. printed Arabic OCR predictions."""
    cards: list[str] = []
    for ex in report.get("comparison_examples", []):
        cards.append(
            "<article class=\"card\">"
            f"<header><strong>{html.escape(str(ex['document_id']))} / {html.escape(str(ex['line_id']))}</strong> "
            f"({html.escape(str(ex['handwriting_style']))}, {html.escape(str(ex['writer_id']))})</header>"
            f'<div class="row"><span class="lbl">REF raw:</span> <bdi dir="rtl" class="ar">{html.escape(str(ex["ref_text_raw"]))}</bdi></div>'
            f'<div class="row"><span class="lbl">AR-HTR ({ex["ar_handwritten_raw_cer"]:.3f}):</span> <bdi dir="rtl" class="ar">{html.escape(str(ex["ar_handwritten_pred_raw"]))}</bdi></div>'
            f'<div class="row"><span class="lbl">HIST-PRINT ({ex["ar_historical_print_raw_cer"]:.3f}):</span> <bdi dir="rtl" class="ar">{html.escape(str(ex["ar_historical_print_pred_raw"]))}</bdi></div>'
            f'<div class="row"><span class="lbl">MOD-PRINT ({ex["ar_modern_print_raw_cer"]:.3f}):</span> <bdi dir="rtl" class="ar">{html.escape(str(ex["ar_modern_print_pred_raw"]))}</bdi></div>'
            "</article>"
        )
    body = "\n".join(cards) if cards else "<p>No examples available.</p>"
    return (
        "<!DOCTYPE html>\n"
        '<html lang="ar" dir="rtl">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        "  <title>MIRAS OCR Phase P11 Comparison: ar_handwritten vs Printed OCR</title>\n"
        "  <style>\n"
        "    body { font-family: 'Segoe UI', Tahoma, Arial, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }\n"
        "    .card { background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 16px; margin-bottom: 12px; }\n"
        "    .card header { font-size: 0.85rem; color: #475569; margin-bottom: 8px; direction: ltr; text-align: left; }\n"
        "    .row { margin: 4px 0; font-size: 1.05rem; }\n"
        "    .lbl { display: inline-block; min-width: 160px; font-size: 0.85rem; color: #64748b; direction: ltr; }\n"
        "    .ar { font-family: 'Times New Roman', Tahoma, Arial, sans-serif; font-size: 1.25rem; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        f"  <h1>MIRAS OCR Phase P11: ar_handwritten vs Printed OCR ({html.escape(str(report['split_name']))})</h1>\n"
        f"  {body}\n"
        "</body>\n"
        "</html>\n"
    )
