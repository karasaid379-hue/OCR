"""From-scratch Wagner-Fischer Levenshtein edit distance, CER, WER, and exact-match metrics."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from src.annotation.policy import derive_normalized_and_search_text


class EditOperationKind(str, Enum):
    """Single symbol-level operation in an optimal Levenshtein alignment."""

    MATCH = "match"
    SUBSTITUTION = "substitution"
    DELETION = "deletion"
    INSERTION = "insertion"


@dataclass(frozen=True)
class EditOp:
    """One aligned step between reference and hypothesis token sequences."""

    op: EditOperationKind
    ref_token: str | None
    hyp_token: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize edit operation to a JSON-compatible dictionary."""
        return {
            "op": self.op.value,
            "ref_token": self.ref_token,
            "hyp_token": self.hyp_token,
        }


@dataclass(frozen=True)
class EditAlignment:
    """Exact edit distance decomposition and aligned operations between two sequences."""

    substitutions: int
    deletions: int
    insertions: int
    matches: int
    distance: int
    ref_length: int
    hyp_length: int
    ops: tuple[EditOp, ...]

    def to_dict(self, *, include_ops: bool = False) -> dict[str, Any]:
        """Serialize alignment counts to JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
            "matches": self.matches,
            "distance": self.distance,
            "ref_length": self.ref_length,
            "hyp_length": self.hyp_length,
        }
        if include_ops:
            payload["ops"] = [op.to_dict() for op in self.ops]
        return payload


def compute_edit_alignment(
    ref_tokens: Sequence[str],
    hyp_tokens: Sequence[str],
) -> EditAlignment:
    """Compute exact Wagner-Fischer Levenshtein edit distance and deterministic alignment.

    Tie-breaking priority during backtracking from ``(N, M)`` to ``(0, 0)``:
    diagonal (match / substitution) > up (deletion) > left (insertion).
    """
    n = len(ref_tokens)
    m = len(hyp_tokens)

    dp: list[list[int]] = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        r_tok = ref_tokens[i - 1]
        row_prev = dp[i - 1]
        row_curr = dp[i]
        for j in range(1, m + 1):
            sub_cost = 0 if r_tok == hyp_tokens[j - 1] else 1
            diag = row_prev[j - 1] + sub_cost
            up = row_prev[j] + 1
            left = row_curr[j - 1] + 1
            best = diag
            if up < best:
                best = up
            if left < best:
                best = left
            row_curr[j] = best

    ops_rev: list[EditOp] = []
    subs = 0
    dels = 0
    ins = 0
    matches = 0

    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            is_match = ref_tokens[i - 1] == hyp_tokens[j - 1]
            sub_cost = 0 if is_match else 1
            if dp[i][j] == dp[i - 1][j - 1] + sub_cost:
                if is_match:
                    ops_rev.append(EditOp(EditOperationKind.MATCH, ref_tokens[i - 1], hyp_tokens[j - 1]))
                    matches += 1
                else:
                    ops_rev.append(
                        EditOp(EditOperationKind.SUBSTITUTION, ref_tokens[i - 1], hyp_tokens[j - 1])
                    )
                    subs += 1
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops_rev.append(EditOp(EditOperationKind.DELETION, ref_tokens[i - 1], None))
            dels += 1
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ops_rev.append(EditOp(EditOperationKind.INSERTION, None, hyp_tokens[j - 1]))
            ins += 1
            j -= 1
        else:  # pragma: no cover
            raise RuntimeError("Unexpected DP backtracking state in compute_edit_alignment.")

    ops_rev.reverse()
    distance = dp[n][m]
    return EditAlignment(
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        matches=matches,
        distance=distance,
        ref_length=n,
        hyp_length=m,
        ops=tuple(ops_rev),
    )


def tokenize_words_whitespace(text: str) -> tuple[str, ...]:
    """Tokenize ``text`` into whitespace-separated words preserving attached punctuation."""
    return tuple(text.split())


def compute_error_rate(distance: int, ref_length: int, hyp_length: int) -> tuple[float, bool]:
    """Return ``(error_rate, zero_reference_flag)`` allowing values > 1.0 on insertions."""
    if ref_length > 0:
        return float(distance) / float(ref_length), False
    if hyp_length == 0:
        return 0.0, True
    return float(hyp_length), True


@dataclass(frozen=True)
class LineMetricResult:
    """Character-level and word-level edit metrics for one line."""

    char_alignment: EditAlignment
    word_alignment: EditAlignment
    cer: float
    wer: float
    exact_match: bool
    zero_ref_chars: bool
    zero_ref_words: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize line metric summary."""
        return {
            "cer": round(self.cer, 6),
            "wer": round(self.wer, 6),
            "exact_match": self.exact_match,
            "zero_ref_chars": self.zero_ref_chars,
            "zero_ref_words": self.zero_ref_words,
            "char_alignment": self.char_alignment.to_dict(),
            "word_alignment": self.word_alignment.to_dict(),
        }


def compute_line_metrics(reference: str, hypothesis: str) -> LineMetricResult:
    """Compute exact CER, WER, and exact line match between ``reference`` and ``hypothesis``."""
    char_align = compute_edit_alignment(tuple(reference), tuple(hypothesis))
    word_align = compute_edit_alignment(
        tokenize_words_whitespace(reference),
        tokenize_words_whitespace(hypothesis),
    )
    cer, zero_chars = compute_error_rate(
        char_align.distance, char_align.ref_length, char_align.hyp_length
    )
    wer, zero_words = compute_error_rate(
        word_align.distance, word_align.ref_length, word_align.hyp_length
    )
    return LineMetricResult(
        char_alignment=char_align,
        word_alignment=word_align,
        cer=cer,
        wer=wer,
        exact_match=(reference == hypothesis),
        zero_ref_chars=zero_chars,
        zero_ref_words=zero_words,
    )


@dataclass(frozen=True)
class AggregateMetrics:
    """Corpus micro-averaged and macro-averaged CER, WER, and exact match counts."""

    line_count: int
    exact_line_matches: int
    exact_line_match_rate: float
    total_ref_chars: int
    total_hyp_chars: int
    char_substitutions: int
    char_deletions: int
    char_insertions: int
    char_edit_distance: int
    micro_cer: float
    macro_cer: float
    total_ref_words: int
    total_hyp_words: int
    word_substitutions: int
    word_deletions: int
    word_insertions: int
    word_edit_distance: int
    micro_wer: float
    macro_wer: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize aggregate metrics to a JSON-compatible dictionary."""
        return {
            "line_count": self.line_count,
            "exact_line_matches": self.exact_line_matches,
            "exact_line_match_rate": round(self.exact_line_match_rate, 6),
            "total_ref_chars": self.total_ref_chars,
            "total_hyp_chars": self.total_hyp_chars,
            "char_substitutions": self.char_substitutions,
            "char_deletions": self.char_deletions,
            "char_insertions": self.char_insertions,
            "char_edit_distance": self.char_edit_distance,
            "micro_cer": round(self.micro_cer, 6),
            "macro_cer": round(self.macro_cer, 6),
            "total_ref_words": self.total_ref_words,
            "total_hyp_words": self.total_hyp_words,
            "word_substitutions": self.word_substitutions,
            "word_deletions": self.word_deletions,
            "word_insertions": self.word_insertions,
            "word_edit_distance": self.word_edit_distance,
            "micro_wer": round(self.micro_wer, 6),
            "macro_wer": round(self.macro_wer, 6),
        }


def aggregate_line_metrics(results: Iterable[LineMetricResult]) -> AggregateMetrics:
    """Aggregate per-line alignments into corpus micro- and macro-averaged CER/WER."""
    items = list(results)
    count = len(items)
    if count == 0:
        return AggregateMetrics(
            line_count=0,
            exact_line_matches=0,
            exact_line_match_rate=0.0,
            total_ref_chars=0,
            total_hyp_chars=0,
            char_substitutions=0,
            char_deletions=0,
            char_insertions=0,
            char_edit_distance=0,
            micro_cer=0.0,
            macro_cer=0.0,
            total_ref_words=0,
            total_hyp_words=0,
            word_substitutions=0,
            word_deletions=0,
            word_insertions=0,
            word_edit_distance=0,
            micro_wer=0.0,
            macro_wer=0.0,
        )

    exact_matches = sum(1 for r in items if r.exact_match)
    tot_ref_c = sum(r.char_alignment.ref_length for r in items)
    tot_hyp_c = sum(r.char_alignment.hyp_length for r in items)
    c_sub = sum(r.char_alignment.substitutions for r in items)
    c_del = sum(r.char_alignment.deletions for r in items)
    c_ins = sum(r.char_alignment.insertions for r in items)
    c_dist = sum(r.char_alignment.distance for r in items)

    tot_ref_w = sum(r.word_alignment.ref_length for r in items)
    tot_hyp_w = sum(r.word_alignment.hyp_length for r in items)
    w_sub = sum(r.word_alignment.substitutions for r in items)
    w_del = sum(r.word_alignment.deletions for r in items)
    w_ins = sum(r.word_alignment.insertions for r in items)
    w_dist = sum(r.word_alignment.distance for r in items)

    micro_cer, _ = compute_error_rate(c_dist, tot_ref_c, tot_hyp_c)
    micro_wer, _ = compute_error_rate(w_dist, tot_ref_w, tot_hyp_w)
    macro_cer = sum(r.cer for r in items) / count
    macro_wer = sum(r.wer for r in items) / count

    return AggregateMetrics(
        line_count=count,
        exact_line_matches=exact_matches,
        exact_line_match_rate=exact_matches / count,
        total_ref_chars=tot_ref_c,
        total_hyp_chars=tot_hyp_c,
        char_substitutions=c_sub,
        char_deletions=c_del,
        char_insertions=c_ins,
        char_edit_distance=c_dist,
        micro_cer=micro_cer,
        macro_cer=macro_cer,
        total_ref_words=tot_ref_w,
        total_hyp_words=tot_hyp_w,
        word_substitutions=w_sub,
        word_deletions=w_del,
        word_insertions=w_ins,
        word_edit_distance=w_dist,
        micro_wer=micro_wer,
        macro_wer=macro_wer,
    )


@dataclass(frozen=True)
class EvaluatedLineSample:
    """Evaluated single-line prediction with both raw and normalized metric views."""

    line_id: str
    document_id: str
    source_id: str
    page_id: str
    profile_id: str
    ref_text_raw: str
    pred_text_raw: str
    ref_text_normalized: str
    pred_text_normalized: str
    confidence: float | None
    raw_metrics: LineMetricResult
    normalized_metrics: LineMetricResult
    font_style: str = "unspecified"
    scan_quality: str = "unspecified"
    preprocessing_recipe: str = "no_preprocessing"
    measured_contrast_range: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluated line sample."""
        return {
            "line_id": self.line_id,
            "document_id": self.document_id,
            "source_id": self.source_id,
            "page_id": self.page_id,
            "profile_id": self.profile_id,
            "font_style": self.font_style,
            "scan_quality": self.scan_quality,
            "preprocessing_recipe": self.preprocessing_recipe,
            "measured_contrast_range": (
                round(self.measured_contrast_range, 2)
                if self.measured_contrast_range is not None
                else None
            ),
            "confidence": round(self.confidence, 6) if self.confidence is not None else None,
            "ref_text_raw": self.ref_text_raw,
            "pred_text_raw": self.pred_text_raw,
            "ref_text_normalized": self.ref_text_normalized,
            "pred_text_normalized": self.pred_text_normalized,
            "raw_metrics": self.raw_metrics.to_dict(),
            "normalized_metrics": self.normalized_metrics.to_dict(),
        }


def build_evaluated_line_sample(
    *,
    line_id: str,
    document_id: str,
    source_id: str,
    page_id: str,
    profile_id: str,
    ref_text_raw: str,
    pred_text_raw: str,
    normalization_policy_id: str = "tr_latin_norm_v1",
    confidence: float | None = None,
    font_style: str = "unspecified",
    scan_quality: str = "unspecified",
    preprocessing_recipe: str = "no_preprocessing",
    measured_contrast_range: float | None = None,
) -> EvaluatedLineSample:
    """Create an ``EvaluatedLineSample`` computing separate raw and normalized metrics."""
    ref_norm, _ = derive_normalized_and_search_text(
        ref_text_raw,
        profile_id=profile_id,
        normalization_policy_id=normalization_policy_id,
    )
    pred_norm, _ = derive_normalized_and_search_text(
        pred_text_raw,
        profile_id=profile_id,
        normalization_policy_id=normalization_policy_id,
    )
    raw_res = compute_line_metrics(ref_text_raw, pred_text_raw)
    norm_res = compute_line_metrics(ref_norm, pred_norm)
    return EvaluatedLineSample(
        line_id=line_id,
        document_id=document_id,
        source_id=source_id,
        page_id=page_id,
        profile_id=profile_id,
        ref_text_raw=ref_text_raw,
        pred_text_raw=pred_text_raw,
        ref_text_normalized=ref_norm,
        pred_text_normalized=pred_norm,
        confidence=confidence,
        raw_metrics=raw_res,
        normalized_metrics=norm_res,
        font_style=font_style,
        scan_quality=scan_quality,
        preprocessing_recipe=preprocessing_recipe,
        measured_contrast_range=measured_contrast_range,
    )


def _group_aggregate(
    samples: Sequence[EvaluatedLineSample],
    key_fn: Any,
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[EvaluatedLineSample]] = {}
    for s in samples:
        buckets.setdefault(str(key_fn(s)), []).append(s)

    grouped: dict[str, dict[str, Any]] = {}
    for key in sorted(buckets):
        items = buckets[key]
        grouped[key] = {
            "raw": aggregate_line_metrics(s.raw_metrics for s in items).to_dict(),
            "normalized": aggregate_line_metrics(s.normalized_metrics for s in items).to_dict(),
        }
    return grouped


def evaluate_line_predictions(
    samples: Sequence[EvaluatedLineSample],
    *,
    normalization_policy_id: str = "tr_latin_norm_v1",
) -> dict[str, Any]:
    """Compute overall, per-document, and per-source raw and normalized metrics."""
    overall_raw = aggregate_line_metrics(s.raw_metrics for s in samples)
    overall_norm = aggregate_line_metrics(s.normalized_metrics for s in samples)
    return {
        "metrics_definition": {
            "cer_formula": "(substitutions + deletions + insertions) / number_of_reference_characters",
            "wer_formula": "(word_substitutions + word_deletions + word_insertions) / number_of_reference_words",
            "word_tokenization": "whitespace_split (punctuation attached to adjacent word token)",
            "raw_metric_policy": "Exact diplomatic UTF-8 text_raw comparison preserving case, punctuation, diacritics, and I/İ/ı/i.",
            "normalized_metric_policy_id": normalization_policy_id,
            "normalized_metric_description": (
                "Unicode NFC normalization + collapsed/trimmed ASCII spaces and tabs; "
                "preserves Turkish case (I/İ/ı/i), circumflexes, and punctuation."
            ),
        },
        "overall": {
            "raw": overall_raw.to_dict(),
            "normalized": overall_norm.to_dict(),
        },
        "per_document": _group_aggregate(samples, lambda s: s.document_id),
        "per_source": _group_aggregate(samples, lambda s: s.source_id),
    }
