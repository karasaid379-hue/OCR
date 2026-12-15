"""From-scratch Wagner-Fischer Levenshtein edit distance, CER, WER, and exact-match metrics."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
import re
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


_ARABIC_DETACH_PUNCT_RE = re.compile(r"([،؛؟٪٭«».,:!?\'\"()\[\]\-–/])")


def tokenize_words_arabic_punctuation_detached(text: str) -> tuple[str, ...]:
    """Tokenize ``text`` on whitespace while separating punctuation marks into standalone tokens.

    Preserves attached Arabic conjunction/article prefixes (e.g. ``والعلم``) as part of
    the word while isolating punctuation (e.g. ``،``, ``؛``, ``؟``, ``(``, ``)``).
    """
    spaced = _ARABIC_DETACH_PUNCT_RE.sub(r" \1 ", text)
    return tuple(spaced.split())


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
    ref_text_search: str = ""
    pred_text_search: str = ""
    diacritics_status: str = "not_applicable"
    search_metrics: LineMetricResult | None = None
    printing_period: str = "unspecified"
    printing_region: str = "unspecified"
    damage_level: str = "unspecified"
    diacritic_density: float | None = None
    diacritic_density_bucket: str = "not_applicable"
    orthographic_pointing_regime: str = "unspecified"
    writer_id: str = "unspecified"
    handwriting_style: str = "unspecified"
    source_tradition: str = "unspecified"
    manuscript_type: str = "unspecified"
    document_type: str = "unspecified"
    legibility: str = "unspecified"
    transcription_confidence: str = "unspecified"
    reviewer_ambiguity_flag: bool = False
    contains_abbreviation: bool = False
    contains_insertion: bool = False
    contains_deletion: bool = False
    dispute_status: str = "none"
    disputed_candidate_readings: tuple[str, ...] = ()
    access_control_policy: str = "public_open"

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluated line sample."""
        payload: dict[str, Any] = {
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
        if self.search_metrics is not None or self.ref_text_search or self.pred_text_search:
            payload["diacritics_status"] = self.diacritics_status
            payload["ref_text_search"] = self.ref_text_search
            payload["pred_text_search"] = self.pred_text_search
            payload["search_metrics"] = (
                self.search_metrics.to_dict() if self.search_metrics is not None else None
            )
        if (
            self.profile_id in ("ar_historical_print", "ottoman_print")
            or self.printing_period != "unspecified"
            or self.damage_level != "unspecified"
            or self.diacritic_density is not None
        ):
            payload["printing_period"] = self.printing_period
            payload["printing_region"] = self.printing_region
            payload["damage_level"] = self.damage_level
            payload["diacritic_density"] = self.diacritic_density
            payload["diacritic_density_bucket"] = self.diacritic_density_bucket
        if self.profile_id == "ottoman_print" or self.orthographic_pointing_regime != "unspecified":
            payload["orthographic_pointing_regime"] = self.orthographic_pointing_regime
        if self.profile_id in ("ottoman_handwritten", "ar_handwritten") or self.writer_id != "unspecified":
            payload["writer_id"] = self.writer_id
            payload["handwriting_style"] = self.handwriting_style
            payload["document_type"] = self.document_type
            payload["legibility"] = self.legibility
            payload["transcription_confidence"] = self.transcription_confidence
            payload["reviewer_ambiguity_flag"] = self.reviewer_ambiguity_flag
            payload["contains_abbreviation"] = self.contains_abbreviation
            payload["contains_insertion"] = self.contains_insertion
            payload["contains_deletion"] = self.contains_deletion
            payload["access_control_policy"] = self.access_control_policy
        if (
            self.profile_id == "ar_handwritten"
            or self.source_tradition != "unspecified"
            or self.dispute_status != "none"
        ):
            payload["source_tradition"] = self.source_tradition
            payload["manuscript_type"] = self.manuscript_type
            payload["dispute_status"] = self.dispute_status
            payload["disputed_candidate_readings"] = list(self.disputed_candidate_readings)
        return payload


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
    diacritics_status: str = "not_applicable",
    printing_period: str = "unspecified",
    printing_region: str = "unspecified",
    damage_level: str = "unspecified",
    orthographic_pointing_regime: str = "unspecified",
    writer_id: str = "unspecified",
    handwriting_style: str = "unspecified",
    source_tradition: str = "unspecified",
    manuscript_type: str = "unspecified",
    document_type: str = "unspecified",
    legibility: str = "unspecified",
    transcription_confidence: str = "unspecified",
    reviewer_ambiguity_flag: bool = False,
    contains_abbreviation: bool = False,
    contains_insertion: bool = False,
    contains_deletion: bool = False,
    dispute_status: str = "none",
    disputed_candidate_readings: tuple[str, ...] = (),
    access_control_policy: str = "public_open",
) -> EvaluatedLineSample:
    """Create an ``EvaluatedLineSample`` computing separate raw, normalized, and search metrics."""
    ref_norm, ref_search = derive_normalized_and_search_text(
        ref_text_raw,
        profile_id=profile_id,
        normalization_policy_id=normalization_policy_id,
    )
    pred_norm, pred_search = derive_normalized_and_search_text(
        pred_text_raw,
        profile_id=profile_id,
        normalization_policy_id=normalization_policy_id,
    )
    raw_res = compute_line_metrics(ref_text_raw, pred_text_raw)
    norm_res = compute_line_metrics(ref_norm, pred_norm)
    search_res = compute_line_metrics(ref_search, pred_search)

    diac_density: float | None = None
    diac_bucket = "not_applicable"
    if profile_id.startswith("ar_") or profile_id.startswith("ottoman_"):
        from src.unicode_text.arabic_unicode import (
            classify_diacritic_density_bucket,
            compute_diacritic_density,
        )

        diac_density = compute_diacritic_density(ref_text_raw)
        diac_bucket = classify_diacritic_density_bucket(diac_density)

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
        ref_text_search=ref_search,
        pred_text_search=pred_search,
        diacritics_status=diacritics_status,
        search_metrics=search_res,
        printing_period=printing_period,
        printing_region=printing_region,
        damage_level=damage_level,
        diacritic_density=diac_density,
        diacritic_density_bucket=diac_bucket,
        orthographic_pointing_regime=orthographic_pointing_regime,
        writer_id=writer_id,
        handwriting_style=handwriting_style,
        source_tradition=source_tradition,
        manuscript_type=manuscript_type,
        document_type=document_type,
        legibility=legibility,
        transcription_confidence=transcription_confidence,
        reviewer_ambiguity_flag=reviewer_ambiguity_flag,
        contains_abbreviation=contains_abbreviation,
        contains_insertion=contains_insertion,
        contains_deletion=contains_deletion,
        dispute_status=dispute_status,
        disputed_candidate_readings=tuple(disputed_candidate_readings),
        access_control_policy=access_control_policy,
    )


def _group_aggregate(
    samples: Sequence[EvaluatedLineSample],
    key_fn: Any,
    *,
    include_search: bool = False,
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[EvaluatedLineSample]] = {}
    for s in samples:
        buckets.setdefault(str(key_fn(s)), []).append(s)

    grouped: dict[str, dict[str, Any]] = {}
    for key in sorted(buckets):
        items = buckets[key]
        entry: dict[str, Any] = {
            "raw": aggregate_line_metrics(s.raw_metrics for s in items).to_dict(),
            "normalized": aggregate_line_metrics(s.normalized_metrics for s in items).to_dict(),
        }
        if include_search:
            entry["search_diacritic_insensitive"] = aggregate_line_metrics(
                (s.search_metrics or s.normalized_metrics) for s in items
            ).to_dict()
        grouped[key] = entry
    return grouped


def evaluate_line_predictions(
    samples: Sequence[EvaluatedLineSample],
    *,
    normalization_policy_id: str = "tr_latin_norm_v1",
) -> dict[str, Any]:
    """Compute overall, per-document, and per-source raw, normalized, and Arabic search metrics."""
    is_arabic = normalization_policy_id.startswith("ar_") or normalization_policy_id.startswith("ottoman_") or any(
        s.profile_id.startswith("ar_") or s.profile_id.startswith("ottoman_") for s in samples
    )
    overall_raw = aggregate_line_metrics(s.raw_metrics for s in samples)
    overall_norm = aggregate_line_metrics(s.normalized_metrics for s in samples)

    if not is_arabic:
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

    from src.unicode_text.arabic_unicode import (
        fold_historical_arabic_archaic_letters_for_search,
        fold_ottoman_variants_for_search,
        normalize_arabic_alef_variants_for_search,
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
    is_any_ottoman = is_ottoman_print or is_ottoman_htr

    overall_search = aggregate_line_metrics(
        (s.search_metrics or s.normalized_metrics) for s in samples
    )
    alef_search_results = [
        compute_line_metrics(
            normalize_arabic_alef_variants_for_search(s.ref_text_search),
            normalize_arabic_alef_variants_for_search(s.pred_text_search),
        )
        for s in samples
    ]
    overall_alef_search = aggregate_line_metrics(alef_search_results)

    hist_folded_results = (
        [
            compute_line_metrics(
                normalize_arabic_alef_variants_for_search(
                    fold_historical_arabic_archaic_letters_for_search(s.ref_text_search)
                ),
                normalize_arabic_alef_variants_for_search(
                    fold_historical_arabic_archaic_letters_for_search(s.pred_text_search)
                ),
            )
            for s in samples
        ]
        if (is_historical_arabic or is_ar_htr)
        else []
    )
    overall_hist_folded = (
        aggregate_line_metrics(hist_folded_results) if (is_historical_arabic or is_ar_htr) else None
    )

    ottoman_folded_results = (
        [
            compute_line_metrics(
                fold_ottoman_variants_for_search(s.ref_text_search),
                fold_ottoman_variants_for_search(s.pred_text_search),
            )
            for s in samples
        ]
        if is_any_ottoman
        else []
    )
    overall_ottoman_folded = aggregate_line_metrics(ottoman_folded_results) if is_any_ottoman else None

    # Secondary punctuation-detached WER diagnostic for Arabic print lines.
    raw_punct_word_aligns = [
        compute_edit_alignment(
            tokenize_words_arabic_punctuation_detached(s.ref_text_raw),
            tokenize_words_arabic_punctuation_detached(s.pred_text_raw),
        )
        for s in samples
    ]
    search_punct_word_aligns = [
        compute_edit_alignment(
            tokenize_words_arabic_punctuation_detached(s.ref_text_search),
            tokenize_words_arabic_punctuation_detached(s.pred_text_search),
        )
        for s in samples
    ]

    def _agg_word_only(aligns: list[EditAlignment]) -> dict[str, Any]:
        if not aligns:
            return {"ref_words": 0, "micro_wer": 0.0, "macro_wer": 0.0}
        tot_ref = sum(a.ref_length for a in aligns)
        tot_dist = sum(a.distance for a in aligns)
        micro_w, _ = compute_error_rate(tot_dist, tot_ref, sum(a.hyp_length for a in aligns))
        macro_w = sum(compute_error_rate(a.distance, a.ref_length, a.hyp_length)[0] for a in aligns) / len(aligns)
        return {
            "ref_words": tot_ref,
            "micro_wer": round(micro_w, 6),
            "macro_wer": round(macro_w, 6),
        }

    arabic_tok_diag: dict[str, Any] = {
        "alef_and_diacritic_insensitive_search": overall_alef_search.to_dict(),
        "punctuation_detached_wer": {
            "raw": _agg_word_only(raw_punct_word_aligns),
            "search_diacritic_insensitive": _agg_word_only(search_punct_word_aligns),
        },
    }
    if overall_hist_folded is not None:
        arabic_tok_diag["search_historical_archaic_folded"] = overall_hist_folded.to_dict()
    if overall_ottoman_folded is not None:
        arabic_tok_diag["search_ottoman_canonical_folded"] = overall_ottoman_folded.to_dict()

    if is_ar_htr:
        raw_policy_desc = (
            "Exact diplomatic Arabic HTR (ar_htr_diplomatic_v1) UTF-8 code-point comparison on text_raw "
            "preserving visible harakat, hamza/alef variants, ة/ه/ھ, ى/ي, Maghrebi ڢ/ڧ, dotless rasm (ٮ/ٯ/ں), "
            "unexpanded abbreviations (اهـ, الخ), punctuation, and numerals."
        )
        norm_policy_desc = (
            "Unicode NFC normalization + collapsed/trimmed ASCII spaces and tabs (ar_historical_norm_v1); "
            "preserves visible harakat, tatweel, Maghrebi/dotless forms, hamza variants, ة/ه/ھ, and ى/ي."
        )
    elif is_ottoman_htr:
        raw_policy_desc = (
            "Exact diplomatic Ottoman HTR (ottoman_htr_diplomatic_v1) UTF-8 comparison on text_raw "
            "preserving Ottoman/Persian letters, unexpanded abbreviations, diacritics, punctuation, and numerals."
        )
        norm_policy_desc = (
            "Unicode NFC normalization + collapsed/trimmed ASCII spaces and tabs (ottoman_norm_v1); "
            "preserves Ottoman/Persian letters, kef/ye/he-izafet distinctions, harakat, tatweel, and numerals."
        )
    elif is_ottoman_print:
        raw_policy_desc = (
            "Exact diplomatic Ottoman-script UTF-8 code-point comparison on text_raw preserving "
            "Ottoman/Persian letters (پ چ ژ گ ڭ ک ی ۀ ہ ھ), kef/ye/he-izafet forms (ك vs ک, "
            "ی vs ي vs ى, ه vs ة vs ۀ vs هٔ), harakat, tatweel, rubric stars (٭), and numerals."
        )
        norm_policy_desc = (
            "Unicode NFC normalization + collapsed/trimmed ASCII spaces and tabs; preserves "
            "Ottoman/Persian letters, kef/ye/he-izafet distinctions, harakat, tatweel, and numerals."
        )
    elif is_historical_arabic:
        raw_policy_desc = (
            "Exact diplomatic UTF-8 code-point comparison on text_raw preserving archaic/Maghrebi "
            "letters (ٮ ٯ ڢ ڧ), rubric stars (٭), superscript alef (ٰ), harakat, tatweel, "
            "hamza/alef variants, ة/ه, ى/ي, and unexpanded classical abbreviations."
        )
        norm_policy_desc = (
            "Unicode NFC normalization + collapsed/trimmed ASCII spaces and tabs; "
            "preserves archaic/Maghrebi letters (ٮ ٯ ڢ ڧ), ٭, ٰ, harakat, tatweel, ة/ه, ى/ي, and abbreviations."
        )
    else:
        raw_policy_desc = (
            "Exact diplomatic UTF-8 code-point comparison on text_raw preserving harakat, tatweel, "
            "hamza/alef variants (ء آ أ ؤ إ ئ ا), ta marbuta vs ha (ة/ه), and alif maqsura vs ya (ى/ي)."
        )
        norm_policy_desc = (
            "Unicode NFC normalization + collapsed/trimmed ASCII spaces and tabs; "
            "preserves Arabic harakat, tatweel, hamza variants, ة/ه, and ى/ي."
        )

    return {
        "metrics_definition": {
            "cer_formula": "(substitutions + deletions + insertions) / number_of_reference_characters",
            "wer_formula": "(word_substitutions + word_deletions + word_insertions) / number_of_reference_words",
            "word_tokenization": (
                "whitespace_split (primary WER); punctuation_detached_arabic diagnostic also reported "
                "separating Arabic/Latin punctuation marks while keeping attached prefixes (و/ال) intact."
            ),
            "raw_metric_policy": raw_policy_desc,
            "normalized_metric_policy_id": normalization_policy_id,
            "normalized_metric_description": norm_policy_desc,
            "search_metric_description": (
                "Separate diacritic- and tatweel-insensitive search comparison (text_search); "
                "never overwrites text_raw or text_normalized, and preserves ة vs ه and ى vs ي."
            ),
        },
        "overall": {
            "raw": overall_raw.to_dict(),
            "normalized": overall_norm.to_dict(),
            "search_diacritic_insensitive": overall_search.to_dict(),
        },
        "arabic_tokenization_diagnostics": arabic_tok_diag,
        "per_document": _group_aggregate(samples, lambda s: s.document_id, include_search=True),
        "per_source": _group_aggregate(samples, lambda s: s.source_id, include_search=True),
    }
