"""Profile-aware multi-script normalization and raw-span projection for Phase P12."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import Any, Literal
import unicodedata

from src.annotation.policy import derive_normalized_and_search_text, turkish_lower
from src.datasets.profiles import ProfileRegistry
from src.search.exceptions import SearchGovernanceError, SearchQueryError
from src.unicode_text.arabic_unicode import (
    fold_historical_arabic_archaic_letters_for_search,
    fold_ottoman_variants_for_search,
    normalize_arabic_alef_variants_for_search,
)

SEARCH_NORMALIZATION_ENGINE_VERSION: str = "p12_multiscript_norm_v1"
CROSS_SCRIPT_AUTO_INDEXING_ENABLED: bool = False

ACTIVE_SEARCH_PROFILES: tuple[str, ...] = (
    "tr_latin_print",
    "ar_modern_print",
    "ar_historical_print",
    "ottoman_print",
    "ottoman_handwritten",
    "ar_handwritten",
)

SearchTier = Literal["raw", "normalized", "strict", "broad"]
MatchMode = Literal["substring", "token", "phrase"]

VALID_SEARCH_TIERS: frozenset[str] = frozenset({"raw", "normalized", "strict", "broad"})
VALID_MATCH_MODES: frozenset[str] = frozenset({"substring", "token", "phrase"})

_ARABIC_STRICT_STRIP_CHARS: frozenset[str] = frozenset(
    {
        "\u0640",  # Tatweel / Kashida
        "\u064b",  # Fathatan
        "\u064c",  # Dammatan
        "\u064d",  # Kasratan
        "\u064e",  # Fatha
        "\u064f",  # Damma
        "\u0650",  # Kasra
        "\u0651",  # Shadda
        "\u0652",  # Sukun
        "\u0653",  # Maddah above
        "\u0654",  # Hamza above
        "\u0655",  # Hamza below
        "\u0670",  # Superscript Alef
    }
)

_TR_CIRCUMFLEX_FOLD_MAP: dict[int, str] = str.maketrans(
    {
        "â": "a",
        "î": "i",
        "û": "u",
        "ê": "e",
        "ô": "o",
    }
)

_DISALLOWED_CROSS_SCRIPT_KEYS: frozenset[str] = frozenset(
    {
        "transliteration",
        "latin_transliteration",
        "translation",
        "turkish_translation",
        "modern_turkish_equivalent",
        "cevriyazi",
    }
)

_BROAD_SEARCH_POLICY_IDS: dict[str, str] = {
    "tr_latin_print": "tr_latin_search_v1",
    "ar_modern_print": "ar_modern_search_v1",
    "ar_historical_print": "ar_historical_search_v1",
    "ar_handwritten": "ar_htr_search_v1",
    "ottoman_print": "ottoman_print_search_v1",
    "ottoman_handwritten": "ottoman_htr_search_v1",
    "quran_mushaf_future": "quran_no_destructive_search_locked",
}


@dataclass(frozen=True)
class MultiTierTextForms:
    """Immutable 4-tier text representation derived from verbatim diplomatic ``text_raw``."""

    text_raw: str
    text_normalized: str
    text_search_strict: str
    text_search_broad: str
    normalization_policy_id: str
    search_policy_id: str

    def to_dict(self) -> dict[str, str]:
        """Serialize all 4 separated text tiers and policy IDs."""
        return {
            "text_raw": self.text_raw,
            "text_normalized": self.text_normalized,
            "text_search_strict": self.text_search_strict,
            "text_search_broad": self.text_search_broad,
            "normalization_policy_id": self.normalization_policy_id,
            "search_policy_id": self.search_policy_id,
        }


@dataclass(frozen=True)
class MappedSpan:
    """Half-open character interval ``[start, end)`` in logical Unicode index order."""

    start: int
    end: int
    matched_text: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize span to JSON-compatible dictionary."""
        return {
            "start": self.start,
            "end": self.end,
            "matched_text": self.matched_text,
        }


def _resolve_profile_and_policy(
    profile_id: str,
    normalization_policy_id: str | None = None,
    *,
    registry: ProfileRegistry | None = None,
) -> tuple[str, str]:
    reg = registry or ProfileRegistry.from_yaml_file()
    canonical_id, _ = reg.resolve_profile_id(profile_id, allow_aliases=True)
    spec = reg.get(canonical_id, allow_aliases=False)
    norm_pol = normalization_policy_id or spec.normalization_policy_id
    return canonical_id, norm_pol


def guard_no_cross_script_auto_indexing(
    extra_fields: dict[str, Any] | None,
    *,
    allow_experimental_transliteration: bool = False,
) -> None:
    """Refuse conflating cross-script transliteration/translation with automatic OCR/HTR indexing."""
    if not extra_fields:
        return
    present = sorted(k for k in extra_fields if k in _DISALLOWED_CROSS_SCRIPT_KEYS and extra_fields[k])
    if not present:
        return
    if not allow_experimental_transliteration:
        raise SearchGovernanceError(
            "Cross-script transliteration/translation fields "
            f"{present} cannot be automatically indexed alongside OCR/HTR output. "
            "Keep OCR/HTR search strictly in the native script unless explicitly flagged "
            "as an unverified experimental helper."
        )
    if not bool(extra_fields.get("experimental_unverified_helper", False)):
        raise SearchGovernanceError(
            "Experimental cross-script helper requires explicit 'experimental_unverified_helper=True' "
            "provenance flag so it is never confused with OCR/HTR output."
        )


def _apply_broad_folding(strict_text: str, profile_id: str) -> str:
    if not strict_text:
        return ""
    if profile_id == "tr_latin_print":
        return strict_text.translate(_TR_CIRCUMFLEX_FOLD_MAP)
    if profile_id == "ar_modern_print":
        return normalize_arabic_alef_variants_for_search(strict_text)
    if profile_id in ("ar_historical_print", "ar_handwritten"):
        # Unambiguous historical/Maghrebi folding (ڢ->ف, ڧ/ٯ->ق, أ/إ/آ->ا).
        # Never guesses 5-way ambiguous dotless 'ٮ' (U+066E) and preserves ة!=ه, ى!=ي.
        return normalize_arabic_alef_variants_for_search(
            fold_historical_arabic_archaic_letters_for_search(strict_text)
        )
    if profile_id in ("ottoman_print", "ottoman_handwritten"):
        # Folds typographic ک->ك, ی->ي, ۀ/ہ/ھ->ه, أ/إ/آ->ا while keeping پ چ ژ گ ڭ, ة!=ه, ى!=ي.
        return fold_ottoman_variants_for_search(strict_text)
    if profile_id == "quran_mushaf_future":
        return strict_text
    raise SearchQueryError(f"Unsupported profile_id for search normalization: {profile_id!r}.")


def build_multitier_text_forms(
    text_raw: str,
    profile_id: str,
    *,
    normalization_policy_id: str | None = None,
    registry: ProfileRegistry | None = None,
) -> MultiTierTextForms:
    """Derive 4 separated representations from ``text_raw`` without ever mutating ``text_raw``."""
    if not isinstance(text_raw, str):
        raise TypeError(f"text_raw must be a str; got {type(text_raw).__name__}.")

    canonical_id, norm_pol = _resolve_profile_and_policy(
        profile_id, normalization_policy_id, registry=registry
    )
    text_norm, text_strict = derive_normalized_and_search_text(
        text_raw,
        profile_id=canonical_id,
        normalization_policy_id=norm_pol,
    )
    text_broad = _apply_broad_folding(text_strict, canonical_id)
    search_policy_id = _BROAD_SEARCH_POLICY_IDS.get(canonical_id, "p12_multiscript_search_v1")

    return MultiTierTextForms(
        text_raw=text_raw,
        text_normalized=text_norm,
        text_search_strict=text_strict,
        text_search_broad=text_broad,
        normalization_policy_id=norm_pol,
        search_policy_id=search_policy_id,
    )


def normalize_query_for_profile(
    query: str,
    profile_id: str,
    tier: SearchTier,
    *,
    registry: ProfileRegistry | None = None,
) -> str:
    """Normalize a user search query symmetrically to match the selected index tier."""
    if not isinstance(query, str) or not query.strip():
        raise SearchQueryError("Search query must be a non-empty string.")
    if tier not in VALID_SEARCH_TIERS:
        raise SearchQueryError(
            f"Invalid search tier {tier!r}; expected one of {sorted(VALID_SEARCH_TIERS)}."
        )
    if tier == "raw":
        return query
    forms = build_multitier_text_forms(query, profile_id, registry=registry)
    if tier == "normalized":
        return forms.text_normalized
    if tier == "strict":
        return forms.text_search_strict
    return forms.text_search_broad


def _nfc_with_raw_spans(text_raw: str) -> tuple[str, list[tuple[int, int]]]:
    """Compute ``unicodedata.normalize('NFC', text_raw)`` with ``[raw_start, raw_end)`` per char."""
    if not text_raw:
        return "", []
    direct_nfc = unicodedata.normalize("NFC", text_raw)
    if text_raw == direct_nfc:
        return text_raw, [(i, i + 1) for i in range(len(text_raw))]

    # Partition into starter + trailing combining marks so NFC reordering/composition keeps cluster spans.
    clusters: list[tuple[int, int, str]] = []
    idx = 0
    n = len(text_raw)
    while idx < n:
        c_start = idx
        idx += 1
        while idx < n and unicodedata.category(text_raw[idx]) in ("Mn", "Mc", "Me"):
            idx += 1
        clusters.append((c_start, idx, text_raw[c_start:idx]))

    out_chars: list[str] = []
    out_spans: list[tuple[int, int]] = []
    for c_start, c_end, chunk in clusters:
        norm_chunk = unicodedata.normalize("NFC", chunk)
        for ch in norm_chunk:
            out_chars.append(ch)
            out_spans.append((c_start, c_end))

    joined = "".join(out_chars)
    if joined == direct_nfc:
        return joined, out_spans

    # Conservative fallback if cross-cluster Hangul/exotic composition occurred.
    return direct_nfc, [(0, len(text_raw)) for _ in direct_nfc]


def _collapse_ascii_spaces_with_spans(
    chars: Sequence[str],
    spans: Sequence[tuple[int, int]],
) -> tuple[str, list[tuple[int, int]]]:
    """Collapse ``[ \\t]+`` to a single space and strip leading/trailing spaces while tracking spans."""
    out_chars: list[str] = []
    out_spans: list[tuple[int, int]] = []

    idx = 0
    n = len(chars)
    while idx < n:
        if chars[idx] in (" ", "\t"):
            run_start_raw = spans[idx][0]
            run_end_raw = spans[idx][1]
            idx += 1
            while idx < n and chars[idx] in (" ", "\t"):
                run_end_raw = max(run_end_raw, spans[idx][1])
                idx += 1
            out_chars.append(" ")
            out_spans.append((run_start_raw, run_end_raw))
        else:
            out_chars.append(chars[idx])
            out_spans.append(spans[idx])
            idx += 1

    start_idx = 0
    end_idx = len(out_chars)
    while start_idx < end_idx and out_chars[start_idx] == " ":
        start_idx += 1
    while end_idx > start_idx and out_chars[end_idx - 1] == " ":
        end_idx -= 1

    return "".join(out_chars[start_idx:end_idx]), out_spans[start_idx:end_idx]


def compute_tier_with_raw_index_map(
    text_raw: str,
    profile_id: str,
    tier: SearchTier,
    *,
    registry: ProfileRegistry | None = None,
) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Return ``(tier_text, raw_spans_per_tier_char)`` preserving exact provenance into ``text_raw``."""
    if tier not in VALID_SEARCH_TIERS:
        raise SearchQueryError(
            f"Invalid search tier {tier!r}; expected one of {sorted(VALID_SEARCH_TIERS)}."
        )
    if not text_raw:
        return "", ()
    if tier == "raw":
        return text_raw, tuple((i, i + 1) for i in range(len(text_raw)))

    canonical_id, _ = _resolve_profile_and_policy(profile_id, None, registry=registry)
    nfc_text, nfc_spans = _nfc_with_raw_spans(text_raw)
    norm_text, norm_spans = _collapse_ascii_spaces_with_spans(list(nfc_text), nfc_spans)
    if tier == "normalized":
        return norm_text, tuple(norm_spans)

    if canonical_id == "tr_latin_print":
        strict_chars: list[str] = []
        strict_spans: list[tuple[int, int]] = []
        for ch, sp in zip(norm_text, norm_spans):
            lowered = turkish_lower(ch)
            for l_ch in lowered:
                strict_chars.append(l_ch)
                strict_spans.append(sp)
        strict_text = "".join(strict_chars)
        if tier == "strict":
            return strict_text, tuple(strict_spans)
        broad_text = _apply_broad_folding(strict_text, canonical_id)
        return broad_text, tuple(strict_spans)

    if canonical_id == "quran_mushaf_future":
        return norm_text, tuple(norm_spans)

    # Arabic / Ottoman: strip harakat & tatweel, then collapse spaces & strip edges.
    kept_chars: list[str] = []
    kept_spans: list[tuple[int, int]] = []
    for ch, sp in zip(norm_text, norm_spans):
        if ch not in _ARABIC_STRICT_STRIP_CHARS:
            kept_chars.append(ch)
            kept_spans.append(sp)
    strict_text, strict_spans_list = _collapse_ascii_spaces_with_spans(kept_chars, kept_spans)
    if tier == "strict":
        return strict_text, tuple(strict_spans_list)

    broad_text = _apply_broad_folding(strict_text, canonical_id)
    return broad_text, tuple(strict_spans_list)


def _is_word_char(ch: str) -> bool:
    if not ch:
        return False
    cat = unicodedata.category(ch)
    return bool(cat) and cat[0] in ("L", "M", "N")


def _has_token_boundaries(text: str, start: int, end: int) -> bool:
    left_ok = start == 0 or not _is_word_char(text[start - 1])
    right_ok = end == len(text) or not _is_word_char(text[end])
    return left_ok and right_ok


def _find_all_substrings(
    haystack: str,
    needle: str,
    *,
    require_boundaries: bool = False,
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    if not needle:
        return spans
    n_len = len(needle)
    pos = 0
    while True:
        idx = haystack.find(needle, pos)
        if idx < 0:
            break
        end = idx + n_len
        if not require_boundaries or _has_token_boundaries(haystack, idx, end):
            spans.append((idx, end))
            pos = end
        else:
            pos = idx + 1
    return spans


def _merge_overlapping_spans(
    raw_intervals: Sequence[tuple[int, int]],
    text_raw: str,
) -> tuple[MappedSpan, ...]:
    if not raw_intervals:
        return ()
    sorted_iv = sorted(raw_intervals)
    merged: list[tuple[int, int]] = [sorted_iv[0]]
    for st, en in sorted_iv[1:]:
        prev_st, prev_en = merged[-1]
        if st <= prev_en:
            merged[-1] = (prev_st, max(prev_en, en))
        else:
            merged.append((st, en))
    return tuple(
        MappedSpan(start=st, end=en, matched_text=text_raw[st:en]) for st, en in merged
    )


def _project_tier_spans_to_raw(
    text_raw: str,
    tier_spans_map: Sequence[tuple[int, int]],
    tier_intervals: Sequence[tuple[int, int]],
) -> tuple[MappedSpan, ...]:
    raw_intervals: list[tuple[int, int]] = []
    n_raw = len(text_raw)
    for t_start, t_end in tier_intervals:
        r_start = tier_spans_map[t_start][0]
        r_end = tier_spans_map[t_end - 1][1]
        # Keep trailing non-spacing combining marks attached to the matched final base letter
        # so Arabic/Ottoman cluster shaping and harakat remain intact inside highlights.
        while r_end < n_raw and unicodedata.category(text_raw[r_end]) == "Mn":
            r_end += 1
        raw_intervals.append((r_start, r_end))
    return _merge_overlapping_spans(raw_intervals, text_raw)


def find_tier_matches_with_raw_spans(
    text_raw: str,
    profile_id: str,
    query: str,
    tier: SearchTier,
    *,
    match_mode: MatchMode = "substring",
    registry: ProfileRegistry | None = None,
) -> tuple[tuple[MappedSpan, ...], tuple[MappedSpan, ...]]:
    """Find matches of ``query`` in ``tier`` and project spans back into logical ``text_raw``.

    Returns ``(tier_spans, raw_spans)``. Returns ``((), ())`` when no match exists.
    Never mutates ``text_raw``.
    """
    if match_mode not in VALID_MATCH_MODES:
        raise SearchQueryError(
            f"Invalid match_mode {match_mode!r}; expected one of {sorted(VALID_MATCH_MODES)}."
        )

    norm_query = normalize_query_for_profile(query, profile_id, tier, registry=registry)
    if not norm_query:
        return (), ()

    tier_text, tier_index_map = compute_tier_with_raw_index_map(
        text_raw, profile_id, tier, registry=registry
    )
    if not tier_text:
        return (), ()

    if match_mode == "substring":
        tier_intervals = _find_all_substrings(tier_text, norm_query, require_boundaries=False)
    elif match_mode == "phrase":
        collapsed_q = re.sub(r"\s+", " ", norm_query).strip()
        if not collapsed_q:
            return (), ()
        # Require word boundaries only at edges if edge chars are word chars.
        raw_hits = _find_all_substrings(tier_text, collapsed_q, require_boundaries=False)
        tier_intervals = []
        for s, e in raw_hits:
            left_ok = not _is_word_char(collapsed_q[0]) or s == 0 or not _is_word_char(tier_text[s - 1])
            right_ok = (
                not _is_word_char(collapsed_q[-1])
                or e == len(tier_text)
                or not _is_word_char(tier_text[e])
            )
            if left_ok and right_ok:
                tier_intervals.append((s, e))
    else:
        # Token mode: every whitespace-separated query token must appear at token boundaries.
        tokens = [tok for tok in norm_query.split() if tok]
        if not tokens:
            return (), ()
        per_token_hits: list[list[tuple[int, int]]] = []
        for tok in tokens:
            tok_hits = _find_all_substrings(
                tier_text,
                tok,
                require_boundaries=_is_word_char(tok[0]) and _is_word_char(tok[-1]),
            )
            if not tok_hits:
                return (), ()
            per_token_hits.append(tok_hits)
        flat = sorted({span for group in per_token_hits for span in group})
        tier_intervals = flat

    if not tier_intervals:
        return (), ()

    tier_spans = tuple(
        MappedSpan(start=s, end=e, matched_text=tier_text[s:e]) for s, e in tier_intervals
    )
    raw_spans = _project_tier_spans_to_raw(text_raw, tier_index_map, tier_intervals)
    return tier_spans, raw_spans


def format_highlighted_text(
    text_raw: str,
    spans: Sequence[MappedSpan],
    *,
    open_tag: str = "<<",
    close_tag: str = ">>",
) -> str:
    """Wrap logical-order ``spans`` inside ``text_raw`` with markers without altering characters."""
    if not spans:
        return text_raw
    ordered = sorted(spans, key=lambda sp: (sp.start, sp.end))
    parts: list[str] = []
    cursor = 0
    for sp in ordered:
        if sp.start < cursor:
            continue
        parts.append(text_raw[cursor : sp.start])
        parts.append(f"{open_tag}{text_raw[sp.start : sp.end]}{close_tag}")
        cursor = sp.end
    parts.append(text_raw[cursor:])
    return "".join(parts)
