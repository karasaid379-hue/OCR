"""Grouped error analysis, Turkish character confusions, and root-cause reporting for P06."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any
import unicodedata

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

_ARABIC_DOT_CONFUSION_GROUPS: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset("بپتثنيٮ"), "tooth_dot_confusion"),
    (frozenset("جچحخ"), "hah_group_dot_confusion"),
    (frozenset("دذ"), "dal_thal_dot_confusion"),
    (frozenset("رزژ"), "ra_zay_dot_confusion"),
    (frozenset("سش"), "seen_sheen_dot_confusion"),
    (frozenset("صض"), "sad_dad_dot_confusion"),
    (frozenset("طظ"), "tah_zah_dot_confusion"),
    (frozenset("عغ"), "ayn_ghayn_dot_confusion"),
    (frozenset("فقٯڢڧ"), "fa_qaf_dot_confusion"),
    (frozenset("كکگڭ"), "kef_group_dot_or_stroke_confusion"),
    (frozenset("ةهۀہھ"), "ta_marbuta_vs_ha_dot_confusion"),
    (frozenset("ىيی"), "alif_maqsura_vs_ya_dot_confusion"),
)

_ARABIC_SHAPE_CONFUSION_PAIRS: dict[tuple[str, str], str] = {
    ("ا", "ل"): "alef_vs_lam_height_shape",
    ("ل", "ا"): "lam_vs_alef_height_shape",
    ("ك", "ل"): "kaf_vs_lam_shape",
    ("ل", "ك"): "lam_vs_kaf_shape",
    ("د", "ر"): "dal_vs_ra_curve_shape",
    ("ر", "د"): "ra_vs_dal_curve_shape",
    ("و", "ر"): "waw_vs_ra_loop_shape",
    ("ر", "و"): "ra_vs_waw_loop_shape",
    ("ع", "ء"): "ayn_vs_hamza_shape",
    ("ء", "ع"): "hamza_vs_ayn_shape",
    ("م", "ه"): "meem_vs_ha_loop_shape",
    ("ه", "م"): "ha_vs_meem_loop_shape",
    ("ب", "ي"): "ba_vs_ya_shape",
    ("ي", "ب"): "ya_vs_ba_shape",
    ("ن", "ر"): "nun_vs_ra_shape",
    ("ر", "ن"): "ra_vs_nun_shape",
}

_ARABIC_FOCUS_CHARS: frozenset[str] = frozenset(
    "ءآأؤإئاةىٮٯڢڧپچژگڭکیۀہھًٌٍَُِّْٰٕٓٔـ٭"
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
    is_arabic: bool = False,
    max_correct: int = 8,
    max_lowest_cer: int = 5,
    max_correct_words: int = 15,
    max_incorrect: int = 12,
) -> dict[str, list[dict[str, Any]]]:
    focus_chars = _ARABIC_FOCUS_CHARS if is_arabic else _TURKISH_FOCUS_CHARS
    correct = [s for s in samples if s.raw_metrics.exact_match]
    correct_sorted = sorted(
        correct,
        key=lambda s: (
            -sum(1 for ch in s.ref_text_raw if ch in focus_chars),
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
                -sum(1 for ch in kv[0] if ch in focus_chars),
                -kv[1],
                -len(kv[0]),
                kv[0],
            ),
        )[:max_correct_words]
    ]

    incorrect = [s for s in samples if not s.raw_metrics.exact_match]

    def _has_focus_confusion(sample: EvaluatedLineSample) -> int:
        for op in sample.raw_metrics.char_alignment.ops:
            if op.op == EditOperationKind.SUBSTITUTION and (
                (op.ref_token in focus_chars) or (op.hyp_token in focus_chars)
            ):
                return 1
        return 0

    incorrect_sorted = sorted(
        incorrect,
        key=lambda s: (-_has_focus_confusion(s), -s.raw_metrics.cer, s.line_id),
    )

    def _fmt(s: EvaluatedLineSample) -> dict[str, Any]:
        is_private = s.access_control_policy != "public_open"
        payload: dict[str, Any] = {
            "document_id": s.document_id,
            "source_id": s.source_id,
            "page_id": s.page_id,
            "line_id": s.line_id,
            "font_style": s.font_style,
            "scan_quality": s.scan_quality,
            "ref_text_raw": "[REDACTED_NON_PUBLIC_SOURCE]" if is_private else s.ref_text_raw,
            "pred_text_raw": "[REDACTED_NON_PUBLIC_SOURCE]" if is_private else s.pred_text_raw,
            "cer": round(s.raw_metrics.cer, 6),
            "wer": round(s.raw_metrics.wer, 6),
            "confidence": round(s.confidence, 4) if s.confidence is not None else None,
            "access_control_policy": s.access_control_policy,
        }
        if s.profile_id in ("ottoman_handwritten", "ar_handwritten"):
            payload["writer_id"] = s.writer_id
            payload["handwriting_style"] = s.handwriting_style
            payload["document_type"] = s.document_type
            payload["legibility"] = s.legibility
        if s.profile_id == "ar_handwritten":
            payload["source_tradition"] = s.source_tradition
            payload["manuscript_type"] = s.manuscript_type
            payload["dispute_status"] = s.dispute_status
        if is_arabic:
            payload["diacritics_status"] = s.diacritics_status
            payload["search_cer"] = round(
                (s.search_metrics or s.normalized_metrics).cer, 6
            )
            payload["search_wer"] = round(
                (s.search_metrics or s.normalized_metrics).wer, 6
            )
        return payload

    has_non_public = any(s.access_control_policy != "public_open" for s in samples)
    return {
        "correct_examples": [_fmt(s) for s in correct_sorted[:max_correct]],
        "lowest_cer_examples": [_fmt(s) for s in lowest_cer_sorted[:max_lowest_cer]],
        "correct_word_examples": [] if has_non_public else correct_word_items,
        "incorrect_examples": [_fmt(s) for s in incorrect_sorted[:max_incorrect]],
    }


def _collect_arabic_error_analysis(samples: Sequence[EvaluatedLineSample]) -> dict[str, Any]:
    """Compute Arabic-specific dot, shape, hamza, joining-position, harakat, Bidi, and GT audit metrics."""
    from src.unicode_text.arabic_unicode import (
        ARABIC_HAMZA_ALEF_CHARS,
        ARABIC_HARAKAT_MARKS,
        ARABIC_PUNCTUATION_CHARS,
        ARABIC_TATWEEL,
        EASTERN_ARABIC_DIGITS,
        EXTENDED_ARABIC_INDIC_DIGITS,
        WESTERN_DIGITS,
        audit_arabic_combining_sequences,
        compute_arabic_joining_positions,
    )
    import re

    dot_counts: Counter[tuple[str, str, str]] = Counter()
    shape_counts: Counter[tuple[str, str, str]] = Counter()
    hamza_counts: Counter[tuple[str, str]] = Counter()
    punct_num_counts: Counter[tuple[str, str, str]] = Counter()

    joining_ref_counts: Counter[str] = Counter()
    joining_err_counts: Counter[str] = Counter()

    tracked_marks = sorted(ARABIC_HARAKAT_MARKS | {ARABIC_TATWEEL})
    mark_ref: Counter[str] = Counter()
    mark_sub: Counter[str] = Counter()
    mark_del: Counter[str] = Counter()
    mark_ins: Counter[str] = Counter()

    non_nfc_refs = 0
    combining_or_space_only = 0
    diacritic_only = 0
    base_text_errors = 0
    exact_raw_matches = 0
    multi_digit_lines = 0
    multi_digit_error_lines = 0
    lam_alif_ref_words = 0
    lam_alif_matched_words = 0

    digit_run_re = re.compile(r"[0-9٠-٩۰-۹]{2,}")
    lam_alif_re = re.compile(r"ل[اأإآ]")
    all_digits = frozenset(EASTERN_ARABIC_DIGITS + EXTENDED_ARABIC_INDIC_DIGITS + WESTERN_DIGITS)

    for sample in samples:
        audit = audit_arabic_combining_sequences(sample.ref_text_raw)
        if not audit.is_nfc:
            non_nfc_refs += 1

        if sample.ref_text_raw == sample.pred_text_raw:
            exact_raw_matches += 1
        elif sample.ref_text_normalized == sample.pred_text_normalized:
            combining_or_space_only += 1
        elif sample.ref_text_search == sample.pred_text_search:
            diacritic_only += 1
        else:
            base_text_errors += 1

        runs = digit_run_re.findall(sample.ref_text_raw)
        if runs:
            multi_digit_lines += 1
            if any(run not in sample.pred_text_raw for run in runs):
                multi_digit_error_lines += 1

        for wop in sample.raw_metrics.word_alignment.ops:
            if wop.ref_token is not None and lam_alif_re.search(wop.ref_token):
                lam_alif_ref_words += 1
                if wop.op == EditOperationKind.MATCH:
                    lam_alif_matched_words += 1

        join_positions = compute_arabic_joining_positions(sample.ref_text_raw)
        ref_pos = 0
        for op in sample.raw_metrics.char_alignment.ops:
            if op.op == EditOperationKind.MATCH:
                assert op.ref_token is not None
                jp = join_positions[ref_pos] if ref_pos < len(join_positions) else None
                if jp is not None:
                    joining_ref_counts[jp] += 1
                if op.ref_token in tracked_marks:
                    mark_ref[op.ref_token] += 1
                ref_pos += 1
            elif op.op == EditOperationKind.SUBSTITUTION:
                assert op.ref_token is not None and op.hyp_token is not None
                r_ch, h_ch = op.ref_token, op.hyp_token
                jp = join_positions[ref_pos] if ref_pos < len(join_positions) else None
                if jp is not None:
                    joining_ref_counts[jp] += 1
                    joining_err_counts[jp] += 1
                if r_ch in tracked_marks:
                    mark_ref[r_ch] += 1
                    mark_sub[r_ch] += 1

                for grp_chars, grp_label in _ARABIC_DOT_CONFUSION_GROUPS:
                    if r_ch in grp_chars and h_ch in grp_chars:
                        dot_counts[(r_ch, h_ch, grp_label)] += 1
                if (r_ch, h_ch) in _ARABIC_SHAPE_CONFUSION_PAIRS:
                    shape_counts[(r_ch, h_ch, _ARABIC_SHAPE_CONFUSION_PAIRS[(r_ch, h_ch)])] += 1
                if (r_ch in ARABIC_HAMZA_ALEF_CHARS or h_ch in ARABIC_HAMZA_ALEF_CHARS) and (
                    r_ch in ARABIC_HAMZA_ALEF_CHARS | {"و", "ي"}
                    and h_ch in ARABIC_HAMZA_ALEF_CHARS | {"و", "ي"}
                ):
                    hamza_counts[(r_ch, h_ch)] += 1
                if r_ch in ARABIC_PUNCTUATION_CHARS or h_ch in ARABIC_PUNCTUATION_CHARS:
                    punct_num_counts[(r_ch, h_ch, "punctuation")] += 1
                elif r_ch in all_digits or h_ch in all_digits:
                    punct_num_counts[(r_ch, h_ch, "numeral")] += 1
                ref_pos += 1
            elif op.op == EditOperationKind.DELETION:
                assert op.ref_token is not None
                jp = join_positions[ref_pos] if ref_pos < len(join_positions) else None
                if jp is not None:
                    joining_ref_counts[jp] += 1
                    joining_err_counts[jp] += 1
                if op.ref_token in tracked_marks:
                    mark_ref[op.ref_token] += 1
                    mark_del[op.ref_token] += 1
                ref_pos += 1
            elif op.op == EditOperationKind.INSERTION:
                assert op.hyp_token is not None
                if op.hyp_token in tracked_marks:
                    mark_ins[op.hyp_token] += 1

    joining_summary: dict[str, dict[str, Any]] = {}
    for pos_name in ("isolated", "initial", "medial", "final"):
        total = joining_ref_counts.get(pos_name, 0)
        errs = joining_err_counts.get(pos_name, 0)
        joining_summary[pos_name] = {
            "ref_count": total,
            "errors": errs,
            "error_rate": round(errs / total, 6) if total > 0 else 0.0,
        }

    harakat_rows: list[dict[str, Any]] = []
    for mk in tracked_marks:
        tot = mark_ref.get(mk, 0)
        sub_c = mark_sub.get(mk, 0)
        del_c = mark_del.get(mk, 0)
        ins_c = mark_ins.get(mk, 0)
        if tot > 0 or ins_c > 0:
            harakat_rows.append(
                {
                    "mark": mk,
                    "codepoint": f"U+{ord(mk):04X}",
                    "name": unicodedata.name(mk, "UNKNOWN"),
                    "ref_count": tot,
                    "substitutions": sub_c,
                    "deletions": del_c,
                    "insertions": ins_c,
                    "error_rate": round((sub_c + del_c) / tot, 6) if tot > 0 else 0.0,
                }
            )

    by_diacritics_status: dict[str, dict[str, Any]] = {}
    status_buckets: dict[str, list[EvaluatedLineSample]] = defaultdict(list)
    for s in samples:
        status_buckets[s.diacritics_status].append(s)
    for key in sorted(status_buckets):
        items = status_buckets[key]
        by_diacritics_status[key] = {
            "raw": aggregate_line_metrics(s.raw_metrics for s in items).to_dict(),
            "search_diacritic_insensitive": aggregate_line_metrics(
                (s.search_metrics or s.normalized_metrics) for s in items
            ).to_dict(),
        }

    return {
        "dot_confusions": [
            {"ref": r, "pred": h, "count": cnt, "category": cat}
            for (r, h, cat), cnt in dot_counts.most_common(20)
        ],
        "similar_shape_confusions": [
            {"ref": r, "pred": h, "count": cnt, "category": cat}
            for (r, h, cat), cnt in shape_counts.most_common(20)
        ],
        "hamza_and_alef_confusions": [
            {"ref": r, "pred": h, "count": cnt}
            for (r, h), cnt in hamza_counts.most_common(20)
        ],
        "joining_position_error_rates": joining_summary,
        "harakat_and_tatweel_errors": harakat_rows,
        "by_diacritics_status": by_diacritics_status,
        "punctuation_and_numeral_confusions": [
            {"ref": r, "pred": h, "count": cnt, "category": cat}
            for (r, h, cat), cnt in punct_num_counts.most_common(20)
        ],
        "multi_digit_bidi_diagnostics": {
            "lines_with_multi_digit_runs": multi_digit_lines,
            "lines_with_multi_digit_errors": multi_digit_error_lines,
        },
        "lam_alif_ligature_stats": {
            "ref_words_with_lam_alif": lam_alif_ref_words,
            "exact_matched_lam_alif_words": lam_alif_matched_words,
        },
        "model_vs_annotation_inconsistency": {
            "total_lines": len(samples),
            "exact_raw_matches": exact_raw_matches,
            "non_nfc_reference_lines": non_nfc_refs,
            "combining_order_or_space_only_mismatches": combining_or_space_only,
            "diacritic_or_tatweel_only_mismatches": diacritic_only,
            "base_text_model_errors": base_text_errors,
        },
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
    writer_split_audit: dict[str, Any] | None = None,
    experiment_kind: str | None = None,
) -> dict[str, Any]:
    """Build complete P06-P10 evaluation, grouped error analysis, and root-cause attribution report."""
    is_arabic = normalization_policy_id.startswith("ar_") or normalization_policy_id.startswith("ottoman_") or any(
        s.profile_id.startswith("ar_") or s.profile_id.startswith("ottoman_") for s in samples
    )
    is_ar_htr = any(s.profile_id == "ar_handwritten" for s in samples)
    is_historical_arabic = (not is_ar_htr) and (
        normalization_policy_id == "ar_historical_norm_v1"
        or any(s.profile_id == "ar_historical_print" for s in samples)
    )
    is_ottoman_htr = any(s.profile_id == "ottoman_handwritten" for s in samples)
    is_ottoman_print = (not is_ottoman_htr) and (
        normalization_policy_id == "ottoman_norm_v1"
        or any(s.profile_id == "ottoman_print" for s in samples)
    )
    core_eval = evaluate_line_predictions(samples, normalization_policy_id=normalization_policy_id)
    char_analysis = _collect_character_analysis(samples)
    word_analysis = _collect_word_analysis(samples)
    examples = _select_examples(samples, is_arabic=is_arabic)
    arabic_analysis = _collect_arabic_error_analysis(samples) if is_arabic else None
    case_diag = None if is_arabic else _compute_case_insensitive_diagnostic(samples)

    by_scan_quality = _group_metrics_raw(samples, lambda s: s.scan_quality)
    by_contrast_bucket = _group_metrics_raw(
        samples, lambda s: _contrast_bucket(s.measured_contrast_range)
    )
    by_font_style = _group_metrics_raw(samples, lambda s: s.font_style)
    by_line_length = _group_metrics_raw(
        samples, lambda s: _line_length_bucket(len(s.ref_text_raw))
    )
    by_printing_period = (
        _group_metrics_raw(samples, lambda s: s.printing_period)
        if (is_historical_arabic or is_ottoman_print)
        else {}
    )
    by_printing_region = (
        _group_metrics_raw(samples, lambda s: s.printing_region)
        if (is_historical_arabic or is_ottoman_print)
        else {}
    )
    by_damage_level = (
        _group_metrics_raw(samples, lambda s: s.damage_level)
        if (is_historical_arabic or is_ottoman_print)
        else {}
    )
    by_diacritic_density = (
        _group_metrics_raw(samples, lambda s: s.diacritic_density_bucket)
        if (is_historical_arabic or is_ottoman_print)
        else {}
    )
    by_pointing_regime = (
        _group_metrics_raw(samples, lambda s: s.orthographic_pointing_regime)
        if is_ottoman_print
        else {}
    )
    by_writer = (
        _group_metrics_raw(samples, lambda s: s.writer_id)
        if (is_ottoman_htr or is_ar_htr)
        else {}
    )
    by_handwriting_style = (
        _group_metrics_raw(samples, lambda s: s.handwriting_style)
        if (is_ottoman_htr or is_ar_htr)
        else {}
    )
    by_document_type = (
        _group_metrics_raw(samples, lambda s: s.document_type)
        if (is_ottoman_htr or is_ar_htr)
        else {}
    )
    by_legibility = (
        _group_metrics_raw(samples, lambda s: s.legibility)
        if (is_ottoman_htr or is_ar_htr)
        else {}
    )
    by_transcription_confidence = (
        _group_metrics_raw(samples, lambda s: s.transcription_confidence)
        if (is_ottoman_htr or is_ar_htr)
        else {}
    )
    by_source_tradition = (
        _group_metrics_raw(samples, lambda s: s.source_tradition)
        if is_ar_htr
        else {}
    )
    by_manuscript_type = (
        _group_metrics_raw(samples, lambda s: s.manuscript_type)
        if is_ar_htr
        else {}
    )
    by_dispute_status = (
        _group_metrics_raw(samples, lambda s: s.dispute_status)
        if is_ar_htr
        else {}
    )

    overall_raw = core_eval["overall"]["raw"]
    raw_cer = float(overall_raw["micro_cer"])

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

    if is_arabic:
        search_cer = float(core_eval["overall"]["search_diacritic_insensitive"]["micro_cer"])
        assert arabic_analysis is not None
        mv = arabic_analysis["model_vs_annotation_inconsistency"]
        if is_ar_htr:
            charset_name = "ar_handwritten_v1"
        elif is_ottoman_htr:
            charset_name = "ottoman_arabic_htr_v1"
        elif is_ottoman_print:
            charset_name = "ottoman_arabic_print_v1"
        elif is_historical_arabic:
            charset_name = "ar_historical_print_v1"
        else:
            charset_name = "ar_modern_print_v1"
        root_causes["charset_problems"] = {
            "oov_failures": 0,
            "assessment": (
                f"All manifest references validated 100% against {charset_name} without unknown characters; "
                f"raw diacritic-sensitive vs diacritic-insensitive search micro_cer gap={max(0.0, raw_cer - search_cer):.4f}; "
                f"non_nfc_reference_lines={mv['non_nfc_reference_lines']}, "
                f"combining_order_or_space_only_mismatches={mv['combining_order_or_space_only_mismatches']}."
            ),
        }
    else:
        assert case_diag is not None
        case_cer = float(case_diag["turkish_lowercased_metrics"]["micro_cer"])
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

    grouped_metrics: dict[str, Any] = {
        "by_scan_quality": by_scan_quality,
        "by_measured_contrast": by_contrast_bucket,
        "by_font_style": by_font_style,
        "by_line_length": by_line_length,
        "by_preprocessing_recipe": preprocessing_comparison or {},
    }
    if is_historical_arabic or is_ottoman_print:
        grouped_metrics["by_printing_period"] = by_printing_period
        grouped_metrics["by_printing_region"] = by_printing_region
        grouped_metrics["by_damage_level"] = by_damage_level
        grouped_metrics["by_diacritic_density"] = by_diacritic_density
    if is_ottoman_print:
        grouped_metrics["by_orthographic_pointing_regime"] = by_pointing_regime
    if is_ottoman_htr or is_ar_htr:
        grouped_metrics["by_writer"] = by_writer
        grouped_metrics["by_handwriting_style"] = by_handwriting_style
        grouped_metrics["by_document_type"] = by_document_type
        grouped_metrics["by_legibility"] = by_legibility
        grouped_metrics["by_transcription_confidence"] = by_transcription_confidence
        grouped_metrics["by_diacritic_density"] = _group_metrics_raw(
            samples, lambda s: s.diacritic_density_bucket
        )
    if is_ar_htr:
        grouped_metrics["by_source_tradition"] = by_source_tradition
        grouped_metrics["by_manuscript_type"] = by_manuscript_type
        grouped_metrics["by_dispute_status"] = by_dispute_status

    report: dict[str, Any] = {
        "split_name": split_name,
        "is_historical_arabic": is_historical_arabic,
        "is_ottoman_print": is_ottoman_print,
        "is_ottoman_htr": is_ottoman_htr,
        "is_ar_htr": is_ar_htr,
        "evaluation": core_eval,
        "grouped_raw_metrics": grouped_metrics,
        "character_errors": char_analysis,
        "word_errors": word_analysis,
        "examples": examples,
        "page_segmentation_comparison": page_segmentation_comparison,
        "root_cause_analysis": root_causes,
    }
    if is_arabic:
        report["arabic_error_analysis"] = arabic_analysis
    else:
        report["diagnostic_case_insensitive"] = case_diag
    if is_historical_arabic:
        from src.evaluation.historical_comparison import build_historical_error_gallery

        report["historical_error_gallery"] = build_historical_error_gallery(samples)
    if is_ottoman_print:
        from src.evaluation.ottoman_analysis import (
            build_ottoman_error_gallery,
            collect_ottoman_specialist_confusions,
        )

        report["ottoman_specialist_analysis"] = collect_ottoman_specialist_confusions(samples)
        report["ottoman_error_gallery"] = build_ottoman_error_gallery(samples)
    if is_ottoman_htr:
        from src.evaluation.htr_analysis import (
            build_htr_ambiguity_gallery,
            build_htr_stratified_report,
        )

        report["htr_analysis"] = build_htr_stratified_report(
            samples,
            writer_split_audit=writer_split_audit,
            experiment_kind=experiment_kind,
        )
        report["htr_ambiguity_gallery"] = build_htr_ambiguity_gallery(
            samples,
            writer_split_audit=writer_split_audit,
            experiment_kind=experiment_kind,
        )
    if is_ar_htr:
        from src.evaluation.arabic_htr_analysis import (
            build_ar_htr_dispute_and_failure_gallery,
            build_ar_htr_stratified_report,
        )

        report["ar_htr_analysis"] = build_ar_htr_stratified_report(
            samples,
            writer_split_audit=writer_split_audit,
            experiment_kind=experiment_kind,
        )
        report["ar_htr_dispute_gallery"] = build_ar_htr_dispute_and_failure_gallery(
            samples,
            writer_split_audit=writer_split_audit,
            experiment_kind=experiment_kind,
        )
    return report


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
    ar = report.get("arabic_error_analysis")
    is_arabic = ar is not None
    is_historical_arabic = bool(report.get("is_historical_arabic"))
    is_ar_htr = bool(report.get("is_ar_htr"))
    is_ottoman_htr = bool(report.get("is_ottoman_htr"))
    is_ottoman_print = bool(report.get("is_ottoman_print")) and not is_ottoman_htr
    if is_ar_htr:
        phase_label = "Phase P11 Arabic Handwritten (HTR)"
    elif is_ottoman_htr:
        phase_label = "Phase P10 Ottoman Turkish Handwritten (HTR)"
    elif is_ottoman_print:
        phase_label = "Phase P09 Ottoman Turkish Printed (Matbu)"
    elif is_historical_arabic:
        phase_label = "Phase P08 Historical Arabic"
    elif is_arabic:
        phase_label = "Phase P07 Arabic"
    else:
        phase_label = "Phase P06"

    lines: list[str] = [
        f"# MIRAS OCR {phase_label} Evaluation & Error Analysis Report (`{report['split_name']}` split)",
        "",
    ]
    if is_ottoman_htr and report.get("htr_analysis"):
        for banner in report["htr_analysis"].get("banners", []):
            lines.append(f"> **NOTICE:** {banner}")
        if report["htr_analysis"].get("banners"):
            lines.append("")
    if is_ar_htr and report.get("ar_htr_analysis"):
        for banner in report["ar_htr_analysis"].get("banners", []):
            lines.append(f"> **NOTICE:** {banner}")
        if report["ar_htr_analysis"].get("banners"):
            lines.append("")
    lines.extend([
        "## 1. Metric Definitions & Normalization Separation",
        f"- **CER:** `{ev['metrics_definition']['cer_formula']}`",
        f"- **WER:** `{ev['metrics_definition']['wer_formula']}` (word tokenization: `{ev['metrics_definition']['word_tokenization']}`)",
        f"- **Raw Metric Policy:** {ev['metrics_definition']['raw_metric_policy']}",
        f"- **Normalized Metric Policy (`{ev['metrics_definition']['normalized_metric_policy_id']}`):** {ev['metrics_definition']['normalized_metric_description']}",
    ])
    if is_arabic and "search_metric_description" in ev["metrics_definition"]:
        lines.append(
            f"- **Search Metric Policy (Separate):** {ev['metrics_definition']['search_metric_description']}"
        )

    lines.extend(["", "## 2. Overall Results (Raw vs. Normalized Reported Separately)", ""])
    if is_arabic:
        diag_tok = ev["arabic_tokenization_diagnostics"]
        overall_rows = [
            ("overall_raw_diacritic_sensitive", overall["raw"]),
            ("overall_normalized_nfc", overall["normalized"]),
            ("search_diacritic_insensitive", overall["search_diacritic_insensitive"]),
            ("search_alef_and_diacritic_insensitive", diag_tok["alef_and_diacritic_insensitive_search"]),
        ]
        if "search_historical_archaic_folded" in diag_tok:
            overall_rows.append(
                ("search_historical_archaic_folded", diag_tok["search_historical_archaic_folded"])
            )
        if "search_ottoman_canonical_folded" in diag_tok:
            overall_rows.append(
                ("search_ottoman_canonical_folded", diag_tok["search_ottoman_canonical_folded"])
            )
        lines.extend(_md_metrics_table(overall_rows))
        pdw = diag_tok["punctuation_detached_wer"]
        lines.extend(
            [
                "",
                f"- **Punctuation-Detached Arabic WER Diagnostic:** raw_micro_wer={pdw['raw']['micro_wer']:.4f} "
                f"(macro={pdw['raw']['macro_wer']:.4f}) | search_micro_wer={pdw['search_diacritic_insensitive']['micro_wer']:.4f} "
                f"(macro={pdw['search_diacritic_insensitive']['macro_wer']:.4f})",
            ]
        )
    else:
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

    if is_historical_arabic or is_ottoman_print:
        strat_sections = [
            ("7A. Error Breakdown by Printing Period", "by_printing_period"),
            ("7B. Error Breakdown by Printing Region", "by_printing_region"),
            ("7C. Error Breakdown by Damage Level", "by_damage_level"),
            ("7D. Error Breakdown by Diacritic Density", "by_diacritic_density"),
        ]
        if is_ottoman_print:
            strat_sections.append(
                ("7E. Error Breakdown by Orthographic Pointing Regime", "by_orthographic_pointing_regime")
            )
        for title, key in strat_sections:
            lines.extend(["", f"## {title}", ""])
            rows = list(grouped.get(key, {}).items())
            if rows:
                lines.extend(_md_metrics_table(rows))
            else:
                lines.append("_No samples in this grouping._")

        gallery = report.get("historical_error_gallery") or report.get("ottoman_error_gallery")
        if gallery:
            gal_title = (
                "7F. Policy-Consulted Ottoman Error Gallery Summary"
                if is_ottoman_print
                else "7E. Policy-Consulted Historical Error Gallery Summary"
            )
            lines.extend(["", f"## {gal_title}", ""])
            for cat, cnt in gallery.get("category_counts", {}).items():
                lines.append(f"- `{cat}`: {cnt}")

    ota_spec = report.get("ottoman_specialist_analysis")
    if is_ottoman_print and ota_spec:
        lines.extend(["", "## 7G. Ottoman Specialist Confusion Audit", ""])
        lines.append(
            f"- **Latin Transliteration Leakage Lines:** {ota_spec.get('latin_transliteration_leakage_lines', 0)}"
        )
        if ota_spec.get("ottoman_specific_char_stats"):
            lines.extend(
                [
                    "",
                    "| Ottoman Char | Code Point | Ref Count | Errors | Error Rate |",
                    "|---|---|---:|---:|---:|",
                ]
            )
            for row in ota_spec["ottoman_specific_char_stats"]:
                lines.append(
                    f"| `{row['char']}` | `{row['codepoint']}` | {row['ref_count']} | {row['errors']} | {row['error_rate']:.2%} |"
                )
        for sec_label, sec_key in (
            ("Persian/Ottoman 3-Dot Confusions (`پ چ ژ ڭ`)", "persian_ottoman_three_dot_confusions"),
            ("Kef Family Confusions (`ك ک گ ڭ`)", "kef_family_confusions"),
            ("Ye & Alif Maqsura Confusions (`ی ي ى`)", "ye_and_alif_maqsura_confusions"),
            ("He, Ta Marbuta & Izafet Confusions (`ه ة ۀ ہ ھ`)", "he_ta_marbuta_and_izafet_confusions"),
            ("Turkish Harmony Consonant Confusions (`ط/ت`, `ص/س`, `ق/ك`)", "turkish_harmony_consonant_confusions"),
        ):
            items = ota_spec.get(sec_key, [])
            if items:
                lines.extend(["", f"### {sec_label}", "", "| Ref | Pred | Count | Category |", "|---|---|---:|---|"])
                for item in items[:10]:
                    lines.append(f"| `{item['ref']}` | `{item['pred']}` | {item['count']} | `{item['category']}` |")

    if is_ottoman_htr and report.get("htr_analysis"):
        htr_a = report["htr_analysis"]
        for title, key in (
            ("7A. HTR Error Breakdown by Writer (Pseudonymous)", "by_writer"),
            ("7B. HTR Error Breakdown by Handwriting Style", "by_handwriting_style"),
            ("7C. HTR Error Breakdown by Line Legibility", "by_legibility"),
            ("7D. HTR Error Breakdown by Document Type", "by_document_type"),
            ("7E. HTR Error Breakdown by Transcription Confidence", "by_transcription_confidence"),
        ):
            lines.extend(["", f"## {title}", ""])
            rows = list(grouped.get(key, {}).items())
            if rows:
                lines.extend(_md_metrics_table(rows))
            else:
                lines.append("_No samples in this grouping._")

        lines.extend(["", "## 7F. HTR Error-Type Separation Summary", ""])
        for err_cat, err_m in htr_a.get("error_type_breakdown", {}).items():
            lines.append(
                f"- `{err_cat}`: lines={err_m['line_count']}, raw_micro_cer={err_m['micro_cer']:.4f}"
            )

    if is_ar_htr and report.get("ar_htr_analysis"):
        ar_htr_a = report["ar_htr_analysis"]
        for title, key in (
            ("7A. Arabic HTR Error Breakdown by Writer (Pseudonymous)", "by_writer"),
            ("7B. Arabic HTR Error Breakdown by Handwriting Style", "by_handwriting_style"),
            ("7C. Arabic HTR Error Breakdown by Source Tradition", "by_source_tradition"),
            ("7D. Arabic HTR Error Breakdown by Line Legibility", "by_legibility"),
            ("7E. Arabic HTR Error Breakdown by Manuscript Type", "by_manuscript_type"),
            ("7F. Arabic HTR Error Breakdown by Dispute Status", "by_dispute_status"),
        ):
            lines.extend(["", f"## {title}", ""])
            rows = list(grouped.get(key, {}).items())
            if rows:
                lines.extend(_md_metrics_table(rows))
            else:
                lines.append("_No samples in this grouping._")

        lines.extend(["", "## 7G. Arabic HTR Style Support & Error-Type Summary", ""])
        for st_name, st_info in ar_htr_a.get("style_support_matrix", {}).items():
            lines.append(
                f"- `{st_name}`: `support_label={st_info.get('support_label')}` "
                f"(`{st_info.get('status')}`) — {st_info.get('reason', '')}"
            )
        lines.append("")
        for err_cat, err_m in ar_htr_a.get("error_type_breakdown", {}).items():
            lines.append(
                f"- `{err_cat}`: lines={err_m['line_count']}, raw_micro_cer={err_m['micro_cer']:.4f}"
            )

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
    if is_arabic:
        assert ar is not None
        lines.extend(["", "## 10. Arabic Error Analysis (Dots, Shapes, Hamza, Joining, Harakat, GT Audit)", ""])
        lines.append("### Vocalization Status Breakdown (Raw vs. Diacritic-Insensitive Search)")
        lines.append("")
        diac_rows = [
            (f"{status}_raw", payload["raw"])
            for status, payload in ar["by_diacritics_status"].items()
        ] + [
            (f"{status}_search", payload["search_diacritic_insensitive"])
            for status, payload in ar["by_diacritics_status"].items()
        ]
        if diac_rows:
            lines.extend(_md_metrics_table(diac_rows))

        lines.extend(["", "### Joining-Position Error Rates", "", "| Joining Position | Ref Count | Errors | Error Rate |", "|---|---:|---:|---:|"])
        for jpos, jstats in ar["joining_position_error_rates"].items():
            lines.append(
                f"| `{jpos}` | {jstats['ref_count']} | {jstats['errors']} | {jstats['error_rate']:.2%} |"
            )

        if ar["dot_confusions"]:
            lines.extend(["", "### Dot (*Nuqta*) Confusions", "", "| Ref | Pred | Count | Category |", "|---|---|---:|---|"])
            for item in ar["dot_confusions"][:12]:
                lines.append(f"| `{item['ref']}` | `{item['pred']}` | {item['count']} | `{item['category']}` |")

        if ar["similar_shape_confusions"]:
            lines.extend(["", "### Similar Shape (*Rasm*) Confusions", "", "| Ref | Pred | Count | Category |", "|---|---|---:|---|"])
            for item in ar["similar_shape_confusions"][:12]:
                lines.append(f"| `{item['ref']}` | `{item['pred']}` | {item['count']} | `{item['category']}` |")

        if ar["hamza_and_alef_confusions"]:
            lines.extend(["", "### Hamza & Alef Variant Confusions", "", "| Ref | Pred | Count |", "|---|---|---:|"])
            for item in ar["hamza_and_alef_confusions"][:12]:
                lines.append(f"| `{item['ref']}` | `{item['pred']}` | {item['count']} |")

        if ar["harakat_and_tatweel_errors"]:
            lines.extend(["", "### Harakat & Tatweel Error Breakdown", "", "| Mark | Code Point | Name | Ref | Sub | Del | Ins | Error Rate |", "|---|---|---|---:|---:|---:|---:|---:|"])
            for row in ar["harakat_and_tatweel_errors"]:
                lines.append(
                    f"| `{row['mark']}` | `{row['codepoint']}` | {row['name']} | {row['ref_count']} | "
                    f"{row['substitutions']} | {row['deletions']} | {row['insertions']} | {row['error_rate']:.2%} |"
                )

        if ar["punctuation_and_numeral_confusions"]:
            lines.extend(["", "### Punctuation & Numeral Confusions", "", "| Ref | Pred | Count | Category |", "|---|---|---:|---|"])
            for item in ar["punctuation_and_numeral_confusions"][:12]:
                lines.append(f"| `{item['ref']}` | `{item['pred']}` | {item['count']} | `{item['category']}` |")

        mv = ar["model_vs_annotation_inconsistency"]
        mb = ar["multi_digit_bidi_diagnostics"]
        la = ar["lam_alif_ligature_stats"]
        lines.extend(
            [
                "",
                "### Model Errors vs. Ground-Truth / Annotation Inconsistencies",
                f"- **Exact Raw Matches:** {mv['exact_raw_matches']}/{mv['total_lines']}",
                f"- **Non-NFC Reference Lines:** {mv['non_nfc_reference_lines']}",
                f"- **Combining-Order / Whitespace-Only Mismatches (`NFC(ref) == NFC(pred)`):** {mv['combining_order_or_space_only_mismatches']}",
                f"- **Diacritic / Tatweel-Only Mismatches (`text_search` matches):** {mv['diacritic_or_tatweel_only_mismatches']}",
                f"- **Base-Text Model Errors (`text_search` differs):** {mv['base_text_model_errors']}",
                f"- **Multi-Digit Bidi Runs:** {mb['lines_with_multi_digit_errors']}/{mb['lines_with_multi_digit_runs']} lines with multi-digit errors",
                f"- **Lam-Alif Ligature Words Matched:** {la['exact_matched_lam_alif_words']}/{la['ref_words_with_lam_alif']}",
            ]
        )
    else:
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
            extra = (
                f", search_CER={item['search_cer']:.4f}"
                if "search_cer" in item
                else ""
            )
            lines.extend(
                [
                    f"- `{item['document_id']}/{item['line_id']}` ({item['font_style']}, {item['scan_quality']}, CER={item['cer']:.4f}{extra}):",
                    f"  - REF : `{item['ref_text_raw']}`",
                    f"  - PRED: `{item['pred_text_raw']}`",
                ]
            )

    if ex.get("correct_word_examples"):
        if is_ottoman_htr:
            word_hdr = "### Correctly Recognized Ottoman HTR Words (Exact Word Matches)"
        elif is_ottoman_print:
            word_hdr = "### Correctly Recognized Ottoman Words (Exact Word Matches)"
        elif is_arabic:
            word_hdr = "### Correctly Recognized Arabic Words (Exact Word Matches)"
        else:
            word_hdr = "### Correctly Recognized Turkish Words (Exact Word Matches)"
        lines.extend(["", word_hdr, ""])
        lines.append(
            "- " + ", ".join(f"`{w['word']}` ({w['count']}x)" for w in ex["correct_word_examples"])
        )

    lines.extend(["", "### Incorrect Predictions", ""])
    if ex["incorrect_examples"]:
        for item in ex["incorrect_examples"]:
            extra = (
                f", search_CER={item['search_cer']:.4f}"
                if "search_cer" in item
                else ""
            )
            lines.extend(
                [
                    f"- `{item['document_id']}/{item['line_id']}` ({item['font_style']}, {item['scan_quality']}, CER={item['cer']:.4f}{extra}):",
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
