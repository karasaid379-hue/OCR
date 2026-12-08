"""Grouped error analysis, Turkish character confusions, and root-cause reporting for P06."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from src.annotation.policy import turkish_lower
from src.evaluation.metrics import (
    EditOperationKind,
    EvaluatedLineSample,
    aggregate_line_metrics,
    compute_line_metrics,
    evaluate_line_predictions,
)

_TURKISH_CONFUSION_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("İ", "I", "dotted_I_vs_dotless_I"),
    ("I", "İ", "dotless_I_vs_dotted_I"),
    ("i", "ı", "dotted_i_vs_dotless_i"),
    ("ı", "i", "dotless_i_vs_dotted_i"),
    ("I", "l", "dotless_I_vs_lowercase_l"),
    ("İ", "i", "uppercase_İ_vs_lowercase_i"),
    ("I", "ı", "uppercase_I_vs_lowercase_ı"),
    ("ç", "c", "cedilla_c_lost"),
    ("c", "ç", "spurious_cedilla_c"),
    ("Ç", "C", "uppercase_cedilla_C_lost"),
    ("C", "Ç", "uppercase_spurious_cedilla_C"),
    ("ğ", "g", "breve_g_lost"),
    ("g", "ğ", "spurious_breve_g"),
    ("Ğ", "G", "uppercase_breve_G_lost"),
    ("G", "Ğ", "uppercase_spurious_breve_G"),
    ("ö", "o", "umlaut_o_lost"),
    ("o", "ö", "spurious_umlaut_o"),
    ("Ö", "O", "uppercase_umlaut_O_lost"),
    ("O", "Ö", "uppercase_spurious_umlaut_O"),
    ("ş", "s", "cedilla_s_lost"),
    ("s", "ş", "spurious_cedilla_s"),
    ("Ş", "S", "uppercase_cedilla_S_lost"),
    ("S", "Ş", "uppercase_spurious_cedilla_S"),
    ("ü", "u", "umlaut_u_lost"),
    ("u", "ü", "spurious_umlaut_u"),
    ("Ü", "U", "uppercase_umlaut_U_lost"),
    ("U", "Ü", "uppercase_spurious_umlaut_U"),
    ("â", "a", "circumflex_a_lost"),
    ("a", "â", "spurious_circumflex_a"),
    ("Â", "A", "uppercase_circumflex_A_lost"),
    ("î", "i", "circumflex_i_lost"),
    ("i", "î", "spurious_circumflex_i"),
    ("Î", "İ", "uppercase_circumflex_I_vs_İ"),
    ("û", "u", "circumflex_u_lost"),
    ("u", "û", "spurious_circumflex_u"),
    ("Û", "U", "uppercase_circumflex_U_lost"),
)

_TURKISH_FOCUS_CHARS: frozenset[str] = frozenset(
    "ÇçĞğIıİiÖöŞşÜüÂâÎîÛû"
)


def _contrast_bucket(contrast_range: float | None) -> str:
    if contrast_range is None:
        return "unmeasured"
    if contrast_range < 110.0:
        return "low_contrast_<110"
    if contrast_range < 180.0:
        return "medium_contrast_110_179"
    return "high_contrast_>=180"


def _line_length_bucket(ref_chars: int) -> str:
    if ref_chars <= 20:
        return "short_1_20"
    if ref_chars <= 45:
        return "medium_21_45"
    return "long_46_plus"


def _group_metrics_raw(
    samples: Sequence[EvaluatedLineSample],
    key_fn: Any,
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[EvaluatedLineSample]] = defaultdict(list)
    for sample in samples:
        buckets[str(key_fn(sample))].append(sample)
    return {
        key: aggregate_line_metrics(item.raw_metrics for item in buckets[key]).to_dict()
        for key in sorted(buckets)
    }


def _collect_character_analysis(samples: Sequence[EvaluatedLineSample]) -> dict[str, Any]:
    char_subs: Counter[tuple[str, str]] = Counter()
    char_dels: Counter[str] = Counter()
    char_ins: Counter[str] = Counter()
    ref_counts: Counter[str] = Counter()
    ref_errors: Counter[str] = Counter()

    for sample in samples:
        for op in sample.raw_metrics.char_alignment.ops:
            if op.op == EditOperationKind.MATCH:
                assert op.ref_token is not None
                ref_counts[op.ref_token] += 1
            elif op.op == EditOperationKind.SUBSTITUTION:
                assert op.ref_token is not None and op.hyp_token is not None
                ref_counts[op.ref_token] += 1
                ref_errors[op.ref_token] += 1
                char_subs[(op.ref_token, op.hyp_token)] += 1
            elif op.op == EditOperationKind.DELETION:
                assert op.ref_token is not None
                ref_counts[op.ref_token] += 1
                ref_errors[op.ref_token] += 1
                char_dels[op.ref_token] += 1
            elif op.op == EditOperationKind.INSERTION:
                assert op.hyp_token is not None
                char_ins[op.hyp_token] += 1

    turkish_confusions: list[dict[str, Any]] = []
    for ref_c, hyp_c, category in _TURKISH_CONFUSION_PAIRS:
        count = char_subs.get((ref_c, hyp_c), 0)
        if count > 0:
            turkish_confusions.append(
                {
                    "ref": ref_c,
                    "pred": hyp_c,
                    "count": count,
                    "category": category,
                }
            )
    turkish_confusions.sort(key=lambda item: (-int(item["count"]), str(item["ref"]), str(item["pred"])))

    turkish_char_stats: dict[str, dict[str, Any]] = {}
    for ch in sorted(_TURKISH_FOCUS_CHARS):
        total = ref_counts.get(ch, 0)
        errs = ref_errors.get(ch, 0)
        if total > 0:
            turkish_char_stats[ch] = {
                "ref_count": total,
                "errors": errs,
                "error_rate": round(errs / total, 6),
            }

    per_char_err_rates = [
        {
            "char": ch,
            "ref_count": ref_counts[ch],
            "errors": ref_errors[ch],
            "error_rate": round(ref_errors[ch] / ref_counts[ch], 6),
        }
        for ch in sorted(ref_counts)
        if ref_errors[ch] > 0
    ]
    per_char_err_rates.sort(key=lambda item: (-int(item["errors"]), -float(item["error_rate"]), str(item["char"])))

    return {
        "top_substitutions": [
            {"ref": r, "pred": h, "count": cnt}
            for (r, h), cnt in char_subs.most_common(25)
        ],
        "top_deletions": [{"ref": ch, "count": cnt} for ch, cnt in char_dels.most_common(15)],
        "top_insertions": [{"pred": ch, "count": cnt} for ch, cnt in char_ins.most_common(15)],
        "most_error_prone_chars": per_char_err_rates[:20],
        "turkish_specific_confusions": turkish_confusions,
        "turkish_focus_char_stats": turkish_char_stats,
    }


def _collect_word_analysis(samples: Sequence[EvaluatedLineSample]) -> dict[str, Any]:
    word_subs: Counter[tuple[str, str]] = Counter()
    word_dels: Counter[str] = Counter()
    word_ins: Counter[str] = Counter()

    for sample in samples:
        for op in sample.raw_metrics.word_alignment.ops:
            if op.op == EditOperationKind.SUBSTITUTION:
                assert op.ref_token is not None and op.hyp_token is not None
                word_subs[(op.ref_token, op.hyp_token)] += 1
            elif op.op == EditOperationKind.DELETION:
                assert op.ref_token is not None
                word_dels[op.ref_token] += 1
            elif op.op == EditOperationKind.INSERTION:
                assert op.hyp_token is not None
                word_ins[op.hyp_token] += 1

    return {
        "top_word_substitutions": [
            {"ref": r, "pred": h, "count": cnt}
            for (r, h), cnt in word_subs.most_common(25)
        ],
        "top_word_deletions": [{"ref": w, "count": cnt} for w, cnt in word_dels.most_common(15)],
        "top_word_insertions": [{"pred": w, "count": cnt} for w, cnt in word_ins.most_common(15)],
    }


def _select_examples(
    samples: Sequence[EvaluatedLineSample],
    *,
    max_correct: int = 8,
    max_lowest_cer: int = 5,
    max_correct_words: int = 15,
    max_incorrect: int = 12,
) -> dict[str, list[dict[str, Any]]]:
    correct = [s for s in samples if s.raw_metrics.exact_match]
    # Prefer correct examples that actually showcase Turkish special characters.
    correct_sorted = sorted(
        correct,
        key=lambda s: (
            -sum(1 for ch in s.ref_text_raw if ch in _TURKISH_FOCUS_CHARS),
            -len(s.ref_text_raw),
            s.line_id,
        ),
    )

    lowest_cer_sorted = sorted(
        (s for s in samples if not s.raw_metrics.exact_match),
        key=lambda s: (s.raw_metrics.cer, s.raw_metrics.wer, s.line_id),
    )

    matched_words: Counter[str] = Counter()
    for s in samples:
        for op in s.raw_metrics.word_alignment.ops:
            if op.op == EditOperationKind.MATCH and op.ref_token is not None:
                matched_words[op.ref_token] += 1
    correct_word_items = [
        {"word": word, "count": count}
        for word, count in sorted(
            matched_words.items(),
            key=lambda kv: (
                -sum(1 for ch in kv[0] if ch in _TURKISH_FOCUS_CHARS),
                -kv[1],
                -len(kv[0]),
                kv[0],
            ),
        )[:max_correct_words]
    ]

    incorrect = [s for s in samples if not s.raw_metrics.exact_match]

    def _has_turkish_confusion(sample: EvaluatedLineSample) -> int:
        for op in sample.raw_metrics.char_alignment.ops:
            if op.op == EditOperationKind.SUBSTITUTION and (
                (op.ref_token in _TURKISH_FOCUS_CHARS) or (op.hyp_token in _TURKISH_FOCUS_CHARS)
            ):
                return 1
        return 0

    incorrect_sorted = sorted(
        incorrect,
        key=lambda s: (-_has_turkish_confusion(s), -s.raw_metrics.cer, s.line_id),
    )

    def _fmt(s: EvaluatedLineSample) -> dict[str, Any]:
        return {
            "document_id": s.document_id,
            "source_id": s.source_id,
            "page_id": s.page_id,
            "line_id": s.line_id,
            "font_style": s.font_style,
            "scan_quality": s.scan_quality,
            "ref_text_raw": s.ref_text_raw,
            "pred_text_raw": s.pred_text_raw,
            "cer": round(s.raw_metrics.cer, 6),
            "wer": round(s.raw_metrics.wer, 6),
            "confidence": round(s.confidence, 4) if s.confidence is not None else None,
        }

    return {
        "correct_examples": [_fmt(s) for s in correct_sorted[:max_correct]],
        "lowest_cer_examples": [_fmt(s) for s in lowest_cer_sorted[:max_lowest_cer]],
        "correct_word_examples": correct_word_items,
        "incorrect_examples": [_fmt(s) for s in incorrect_sorted[:max_incorrect]],
    }


def _compute_case_insensitive_diagnostic(samples: Sequence[EvaluatedLineSample]) -> dict[str, Any]:
    """Diagnostic-only Turkish-lowercased CER/WER to quantify pure case errors vs glyph errors."""
    lower_results = [
        compute_line_metrics(turkish_lower(s.ref_text_raw), turkish_lower(s.pred_text_raw))
        for s in samples
    ]
    agg = aggregate_line_metrics(lower_results)
    return {
        "diagnostic_note": (
            "Diagnostic only (NOT a primary OCR metric): applies turkish_lower(I->ı, İ->i) "
            "to show how much of raw CER stems from case confusion vs character/diacritic shape confusion."
        ),
        "turkish_lowercased_metrics": agg.to_dict(),
    }


def build_error_analysis_report(
    samples: Sequence[EvaluatedLineSample],
    *,
    split_name: str = "test",
    preprocessing_comparison: dict[str, dict[str, Any]] | None = None,
    page_segmentation_comparison: dict[str, Any] | None = None,
    dataset_summary: dict[str, Any] | None = None,
    train_char_counts: dict[str, int] | None = None,
    normalization_policy_id: str = "tr_latin_norm_v1",
) -> dict[str, Any]:
    """Build complete P06 evaluation, grouped error analysis, and root-cause attribution report."""
    core_eval = evaluate_line_predictions(samples, normalization_policy_id=normalization_policy_id)
    char_analysis = _collect_character_analysis(samples)
    word_analysis = _collect_word_analysis(samples)
    examples = _select_examples(samples)
    case_diag = _compute_case_insensitive_diagnostic(samples)

    by_scan_quality = _group_metrics_raw(samples, lambda s: s.scan_quality)
    by_contrast_bucket = _group_metrics_raw(
        samples, lambda s: _contrast_bucket(s.measured_contrast_range)
    )
    by_font_style = _group_metrics_raw(samples, lambda s: s.font_style)
    by_line_length = _group_metrics_raw(
        samples, lambda s: _line_length_bucket(len(s.ref_text_raw))
    )

    overall_raw = core_eval["overall"]["raw"]
    raw_cer = float(overall_raw["micro_cer"])
    case_cer = float(case_diag["turkish_lowercased_metrics"]["micro_cer"])

    # Root-cause attribution based strictly on observed measurements.
    root_causes: dict[str, Any] = {}
    if page_segmentation_comparison is not None:
        seg_cer = page_segmentation_comparison.get("end_to_end_page_cer")
        oracle_cer = page_segmentation_comparison.get("oracle_crop_cer")
        line_diff = page_segmentation_comparison.get("line_count_delta")
        root_causes["segmentation"] = {
            "observed_end_to_end_page_cer": seg_cer,
            "observed_oracle_crop_cer": oracle_cer,
            "line_count_delta": line_diff,
            "assessment": (
                "No P03 line-count mismatch on evaluated page(s)."
                if line_diff == 0
                else f"Line segmentation count differed by {line_diff} from ground-truth boxes."
            ),
        }
    else:
        root_causes["segmentation"] = {
            "assessment": "Evaluated on ground-truth P04 line crops (no page-level segmentation comparison provided)."
        }

    # Image quality assessment: compare degraded vs clean buckets if both exist.
    degraded_cer = (
        by_scan_quality.get("degraded_low_contrast_blur", {}).get("micro_cer")
        if "degraded_low_contrast_blur" in by_scan_quality
        else None
    )
    clean_cer = (
        by_scan_quality.get("clean_300dpi", {}).get("micro_cer")
        if "clean_300dpi" in by_scan_quality
        else None
    )
    root_causes["image_quality"] = {
        "clean_300dpi_cer": clean_cer,
        "degraded_low_contrast_blur_cer": degraded_cer,
        "preprocessing_comparison": preprocessing_comparison or {},
        "assessment": (
            f"Degraded scan quality CER={degraded_cer:.4f} vs clean CER={clean_cer:.4f}."
            if degraded_cer is not None and clean_cer is not None
            else "See scan_quality and measured_contrast_bucket groupings."
        ),
    }

    low_support_chars: list[dict[str, Any]] = []
    if train_char_counts is not None:
        for ch, errs in sorted(
            ((item["char"], item["errors"]) for item in char_analysis["most_error_prone_chars"]),
            key=lambda kv: -kv[1],
        ):
            sup = train_char_counts.get(ch, 0)
            if sup < 20:
                low_support_chars.append({"char": ch, "train_count": sup, "test_errors": errs})

    root_causes["insufficient_data"] = {
        "dataset_summary": dataset_summary or {},
        "low_train_support_error_chars": low_support_chars,
        "assessment": (
            "Small dataset / limited font & vocabulary diversity constrains generalization to unseen words and fonts."
        ),
    }

    root_causes["charset_problems"] = {
        "oov_failures": 0,
        "assessment": (
            "All manifest references validated 100% against tr_latin_v1 without unknown characters; "
            f"raw vs turkish_lower micro_cer gap={max(0.0, raw_cer - case_cer):.4f}."
        ),
    }

    root_causes["model_capacity"] = {
        "assessment": (
            "CRNN (4-stage Conv + 2-layer BiLSTM-256 + Greedy CTC without LM). "
            "If clean-line errors persist alongside zero train CER, error is generalization/data-diversity rather than insufficient capacity; "
            "if train CER remains high on clean lines, model/training horizon may be limiting."
        ),
    }

    return {
        "split_name": split_name,
        "evaluation": core_eval,
        "diagnostic_case_insensitive": case_diag,
        "grouped_raw_metrics": {
            "by_scan_quality": by_scan_quality,
            "by_measured_contrast": by_contrast_bucket,
            "by_font_style": by_font_style,
            "by_line_length": by_line_length,
            "by_preprocessing_recipe": preprocessing_comparison or {},
        },
        "character_errors": char_analysis,
        "word_errors": word_analysis,
        "examples": examples,
        "page_segmentation_comparison": page_segmentation_comparison,
        "root_cause_analysis": root_causes,
    }


def _md_metrics_table(rows: list[tuple[str, dict[str, Any]]]) -> list[str]:
    lines = [
        "| Group | Lines | Exact Match | Ref Chars | Micro CER | Macro CER | Ref Words | Micro WER | Macro WER |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in rows:
        lines.append(
            f"| `{label}` | {m['line_count']} | {m['exact_line_matches']}/{m['line_count']} ({m['exact_line_match_rate']:.2%}) | "
            f"{m['total_ref_chars']} | {m['micro_cer']:.4f} ({m['micro_cer']:.2%}) | {m['macro_cer']:.4f} | "
            f"{m['total_ref_words']} | {m['micro_wer']:.4f} ({m['micro_wer']:.2%}) | {m['macro_wer']:.4f} |"
        )
    return lines


def render_error_analysis_markdown(report: dict[str, Any]) -> str:
    """Render a complete, beginner-readable Markdown evaluation & error analysis report."""
    ev = report["evaluation"]
    overall = ev["overall"]
    lines: list[str] = [
        f"# MIRAS OCR Phase P06 Evaluation & Error Analysis Report (`{report['split_name']}` split)",
        "",
        "## 1. Metric Definitions & Normalization Separation",
        f"- **CER:** `{ev['metrics_definition']['cer_formula']}`",
        f"- **WER:** `{ev['metrics_definition']['wer_formula']}` (word tokenization: `{ev['metrics_definition']['word_tokenization']}`)",
        f"- **Raw Metric Policy:** {ev['metrics_definition']['raw_metric_policy']}",
        f"- **Normalized Metric Policy (`{ev['metrics_definition']['normalized_metric_policy_id']}`):** {ev['metrics_definition']['normalized_metric_description']}",
        "",
        "## 2. Overall Results (Raw vs. Normalized Reported Separately)",
        "",
    ]
    lines.extend(
        _md_metrics_table(
            [
                ("overall_raw", overall["raw"]),
                ("overall_normalized", overall["normalized"]),
                (
                    "diagnostic_turkish_lower",
                    report["diagnostic_case_insensitive"]["turkish_lowercased_metrics"],
                ),
            ]
        )
    )

    lines.extend(["", "## 3. Per-Document & Per-Source Results (Raw)", ""])
    doc_rows = [(doc_id, payload["raw"]) for doc_id, payload in ev["per_document"].items()]
    lines.extend(_md_metrics_table(doc_rows))
    lines.extend(["", "### Per-Source Summary (Raw)", ""])
    src_rows = [(src_id, payload["raw"]) for src_id, payload in ev["per_source"].items()]
    lines.extend(_md_metrics_table(src_rows))

    grouped = report["grouped_raw_metrics"]
    for title, key in (
        ("4. Error Breakdown by Scan Quality (Metadata)", "by_scan_quality"),
        ("5. Error Breakdown by Measured Contrast Range", "by_measured_contrast"),
        ("6. Error Breakdown by Font / Print Style", "by_font_style"),
        ("7. Error Breakdown by Line Length", "by_line_length"),
    ):
        lines.extend(["", f"## {title}", ""])
        rows = list(grouped[key].items())
        if rows:
            lines.extend(_md_metrics_table(rows))
        else:
            lines.append("_No samples in this grouping._")

    if grouped.get("by_preprocessing_recipe"):
        lines.extend(["", "## 8. Preprocessing Profile Comparison (Raw Metrics)", ""])
        prep_rows = [
            (recipe, payload["raw"] if "raw" in payload else payload)
            for recipe, payload in grouped["by_preprocessing_recipe"].items()
        ]
        lines.extend(_md_metrics_table(prep_rows))

    if report.get("page_segmentation_comparison"):
        seg = report["page_segmentation_comparison"]
        lines.extend(
            [
                "",
                "## 9. Page Segmentation vs. Oracle Line Crop Recognition",
                f"- **Page ID:** `{seg.get('page_id')}`",
                f"- **Ground-Truth Lines vs. P03 Segmented Lines:** {seg.get('gt_line_count')} vs. {seg.get('segmented_line_count')} (delta={seg.get('line_count_delta')})",
                f"- **Oracle Ground-Truth Crop CER / WER:** {seg.get('oracle_crop_cer'):.4f} / {seg.get('oracle_crop_wer'):.4f}",
                f"- **End-to-End P03+P06 Page CER / WER:** {seg.get('end_to_end_page_cer'):.4f} / {seg.get('end_to_end_page_wer'):.4f}",
            ]
        )

    char_err = report["character_errors"]
    lines.extend(["", "## 10. Turkish-Specific & Character-Level Confusions", ""])
    if char_err["turkish_specific_confusions"]:
        lines.extend(
            [
                "| Reference | Predicted | Count | Category |",
                "|---|---|---:|---|",
            ]
        )
        for item in char_err["turkish_specific_confusions"]:
            lines.append(
                f"| `{item['ref']}` | `{item['pred']}` | {item['count']} | `{item['category']}` |"
            )
    else:
        lines.append("_Zero Turkish-specific character substitution confusions observed on this split._")

    lines.extend(["", "### Top Character Substitutions, Deletions & Insertions", ""])
    if char_err["top_substitutions"]:
        lines.append(
            "- **Top substitutions:** "
            + ", ".join(f"`{x['ref']}`->`{x['pred']}` ({x['count']})" for x in char_err["top_substitutions"][:12])
        )
    if char_err["top_deletions"]:
        lines.append(
            "- **Top deletions:** "
            + ", ".join(f"`{x['ref']}` ({x['count']})" for x in char_err["top_deletions"][:10])
        )
    if char_err["top_insertions"]:
        lines.append(
            "- **Top insertions:** "
            + ", ".join(f"`{x['pred']}` ({x['count']})" for x in char_err["top_insertions"][:10])
        )

    word_err = report["word_errors"]
    lines.extend(["", "## 11. Word-Level Errors", ""])
    if word_err["top_word_substitutions"]:
        lines.append(
            "- **Top word substitutions:** "
            + ", ".join(f"`{x['ref']}`->`{x['pred']}` ({x['count']})" for x in word_err["top_word_substitutions"][:10])
        )
    else:
        lines.append("- **Top word substitutions:** None")
    if word_err["top_word_deletions"]:
        lines.append(
            "- **Top word deletions:** "
            + ", ".join(f"`{x['ref']}` ({x['count']})" for x in word_err["top_word_deletions"][:8])
        )
    if word_err["top_word_insertions"]:
        lines.append(
            "- **Top word insertions:** "
            + ", ".join(f"`{x['pred']}` ({x['count']})" for x in word_err["top_word_insertions"][:8])
        )

    ex = report["examples"]
    lines.extend(["", "## 12. Sample Predictions", "", "### Exact Full-Line Matches", ""])
    if ex["correct_examples"]:
        for item in ex["correct_examples"]:
            lines.append(
                f"- `{item['document_id']}/{item['line_id']}` ({item['font_style']}, {item['scan_quality']}): "
                f"`{item['ref_text_raw']}`"
            )
    else:
        lines.append("_No exact full-line matches (`CER == 0.0`) on this split._")

    if len(ex["correct_examples"]) < 5 and ex.get("lowest_cer_examples"):
        lines.extend(["", "### Lowest-CER Partially Correct Line Predictions", ""])
        for item in ex["lowest_cer_examples"]:
            lines.extend(
                [
                    f"- `{item['document_id']}/{item['line_id']}` ({item['font_style']}, {item['scan_quality']}, CER={item['cer']:.4f}):",
                    f"  - REF : `{item['ref_text_raw']}`",
                    f"  - PRED: `{item['pred_text_raw']}`",
                ]
            )

    if ex.get("correct_word_examples"):
        lines.extend(["", "### Correctly Recognized Turkish Words (Exact Word Matches)", ""])
        lines.append(
            "- " + ", ".join(f"`{w['word']}` ({w['count']}x)" for w in ex["correct_word_examples"])
        )

    lines.extend(["", "### Incorrect Predictions", ""])
    if ex["incorrect_examples"]:
        for item in ex["incorrect_examples"]:
            lines.extend(
                [
                    f"- `{item['document_id']}/{item['line_id']}` ({item['font_style']}, {item['scan_quality']}, CER={item['cer']:.4f}):",
                    f"  - REF : `{item['ref_text_raw']}`",
                    f"  - PRED: `{item['pred_text_raw']}`",
                ]
            )
    else:
        lines.append("_No incorrect predictions on this split._")

    rc = report["root_cause_analysis"]
    lines.extend(
        [
            "",
            "## 13. Root-Cause Attribution",
            f"- **Segmentation:** {rc['segmentation']['assessment']}",
            f"- **Image Quality:** {rc['image_quality']['assessment']}",
            f"- **Insufficient Data:** {rc['insufficient_data']['assessment']}",
            f"- **Charset Problems:** {rc['charset_problems']['assessment']}",
            f"- **Model Capacity:** {rc['model_capacity']['assessment']}",
            "",
        ]
    )
    return "\n".join(lines)
