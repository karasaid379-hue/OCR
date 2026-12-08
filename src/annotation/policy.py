"""Diplomatic transcription policy, controlled special tokens, and derived text rules."""

from __future__ import annotations

from enum import Enum
import re
import unicodedata

from src.annotation.exceptions import TranscriptionPolicyError


class AnnotationType(str, Enum):
    """Supported line-level annotation categories."""

    TEXT_LINE = "text_line"
    ILLEGIBLE_LINE = "illegible_line"
    NON_TEXT = "non_text"


class DiacriticsStatus(str, Enum):
    """Explicit indicator of vowel/diacritic presence on the annotated line."""

    PRESENT = "present"
    ABSENT = "absent"
    PARTIAL = "partial"
    NOT_APPLICABLE = "not_applicable"


class ReviewStatus(str, Enum):
    """Two-stage ground-truth review state."""

    PENDING_REVIEW = "pending_review"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    CORRECTED = "corrected"


SPECIAL_TOKENS_V1: dict[str, str] = {
    "[[ILLEGIBLE]]": "Unreadable glyph, word, or span where no reliable reading is possible.",
    "[[UNCERTAIN:<candidate>]]": "Partially readable span with candidate transcription inside the tag.",
    "[[LACUNA]]": "Physical tear, hole, stain, or missing paper area where text was lost.",
    "[[STRIKE:<text>]]": "Struck-through or crossed-out historical text still legible in the image.",
    "[[INSERTION:<text>]]": "Interlinear or marginal scribal insertion anchored into the line.",
    "[[SYMBOL]]": "Inline non-linguistic ornament, seal, or marginal sign inside a text line.",
}

_SIMPLE_TOKENS = frozenset({"[[ILLEGIBLE]]", "[[LACUNA]]", "[[SYMBOL]]"})
_DOUBLE_BRACKET_RE = re.compile(r"\[\[([^\[\]]*)\]\]")
_ADHOC_PLACEHOLDER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\?{2,}"), "repeated '?' placeholders"),
    (re.compile(r"\[\s*\?+\s*\]"), "'[?]' placeholders"),
    (re.compile(r"<\s*(?:unk|illegible|uncertain|lacuna)\s*>", re.IGNORECASE), "'<unk>'/'<illegible>' tags"),
    (re.compile(r"\[\s*(?:illegible|unclear|unreadable)\s*\]", re.IGNORECASE), "single-bracket '[illegible]' tags"),
)

_ARABIC_SEARCH_STRIP_CHARS = frozenset(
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


def validate_raw_transcription(
    text_raw: str,
    annotation_type: AnnotationType,
) -> tuple[tuple[str, ...], bool]:
    """Validate ``text_raw`` strictly WITHOUT normalizing, stripping, or altering it.

    Returns ``(special_tokens_used, has_uncertainty)``.
    """
    if not isinstance(text_raw, str):
        raise TranscriptionPolicyError(f"text_raw must be a str; got {type(text_raw).__name__}.")
    if not isinstance(annotation_type, AnnotationType):
        raise TranscriptionPolicyError(f"Invalid annotation_type: {annotation_type!r}.")

    for idx, ch in enumerate(text_raw):
        code = ord(ch)
        if code < 32 or code == 127:
            raise TranscriptionPolicyError(
                f"text_raw contains forbidden control character U+{code:04X} at index {idx}. "
                "Single-line annotations must not contain embedded newlines or control codes."
            )

    if annotation_type == AnnotationType.TEXT_LINE and text_raw.strip() == "":
        raise TranscriptionPolicyError(
            "text_raw cannot be empty for annotation_type='text_line'. "
            "Use annotation_type='illegible_line' or 'non_text' if no readable text exists."
        )

    # Reject unbalanced '[[' or ']]' outside valid double-bracket tokens.
    stripped_valid = _DOUBLE_BRACKET_RE.sub("", text_raw)
    if "[[" in stripped_valid or "]]" in stripped_valid:
        raise TranscriptionPolicyError(
            "text_raw contains malformed or nested '[[' / ']]' special-token delimiters."
        )

    # Check ad-hoc placeholders only outside already-matched [[...]] tokens.
    for pattern, label in _ADHOC_PLACEHOLDER_PATTERNS:
        if pattern.search(stripped_valid):
            raise TranscriptionPolicyError(
                f"text_raw uses inconsistent ad-hoc {label}. "
                "Use documented SPECIAL_TOKENS_V1 markers instead: "
                "[[ILLEGIBLE]], [[UNCERTAIN:candidate]], [[LACUNA]], [[STRIKE:text]], "
                "[[INSERTION:text]], or [[SYMBOL]]."
            )

    tokens_used: list[str] = []
    has_uncertainty = False

    for match in _DOUBLE_BRACKET_RE.finditer(text_raw):
        full_token = match.group(0)
        inner = match.group(1)
        if full_token in _SIMPLE_TOKENS:
            tokens_used.append(full_token)
            if full_token in ("[[ILLEGIBLE]]", "[[LACUNA]]"):
                has_uncertainty = True
        elif inner.startswith("UNCERTAIN:"):
            candidate = inner[len("UNCERTAIN:") :]
            if not candidate.strip():
                raise TranscriptionPolicyError(
                    "[[UNCERTAIN:...]] requires a non-empty candidate inside the tag; "
                    "use [[ILLEGIBLE]] if no candidate can be read."
                )
            tokens_used.append(full_token)
            has_uncertainty = True
        elif inner.startswith("STRIKE:"):
            struck = inner[len("STRIKE:") :]
            if not struck.strip():
                raise TranscriptionPolicyError("[[STRIKE:...]] requires non-empty text.")
            tokens_used.append(full_token)
        elif inner.startswith("INSERTION:"):
            inserted = inner[len("INSERTION:") :]
            if not inserted.strip():
                raise TranscriptionPolicyError("[[INSERTION:...]] requires non-empty inserted text.")
            tokens_used.append(full_token)
        else:
            raise TranscriptionPolicyError(
                f"Unknown special token {full_token!r}. Allowed SPECIAL_TOKENS_V1: "
                f"{list(SPECIAL_TOKENS_V1.keys())}."
            )

    if annotation_type == AnnotationType.ILLEGIBLE_LINE and not text_raw.strip():
        has_uncertainty = True

    return tuple(dict.fromkeys(tokens_used)), has_uncertainty


def turkish_lower(text: str) -> str:
    """Locale-safe Turkish lowercase preserving dotted ``İ -> i`` and dotless ``I -> ı``."""
    mapped = text.replace("I", "ı").replace("İ", "i")
    return mapped.lower()


def derive_normalized_and_search_text(
    text_raw: str,
    profile_id: str,
    normalization_policy_id: str,
) -> tuple[str, str]:
    """Derive ``(text_normalized, text_search)`` from ``text_raw`` without mutating ``text_raw``.

    - ``text_normalized`` applies canonical Unicode NFC and collapses redundant ASCII
      whitespace while preserving all historical spelling, Arabic harakat, tatweel,
      and Turkish case distinctions.
    - ``text_search`` is strictly a secondary search-index variant:
      - ``tr_latin_print`` applies ``turkish_lower``.
      - Arabic/Ottoman general profiles strip optional harakat & tatweel ONLY in ``text_search``.
      - ``quran_mushaf_future`` keeps ``text_search == text_normalized`` (no destructive stripping).
    """
    if not text_raw:
        return "", ""

    # NFC keeps combining characters in canonical order without collapsing compatibility forms (unlike NFKC).
    nfc = unicodedata.normalize("NFC", text_raw)
    normalized = re.sub(r"[ \t]+", " ", nfc).strip()

    if profile_id == "tr_latin_print" or normalization_policy_id.startswith("tr_latin"):
        search = turkish_lower(normalized)
    elif profile_id == "quran_mushaf_future" or normalization_policy_id.startswith("quran"):
        search = normalized
    else:
        # Remove harakat & tatweel ONLY in the secondary search field; never touch text_raw or text_normalized.
        without_marks = "".join(ch for ch in normalized if ch not in _ARABIC_SEARCH_STRIP_CHARS)
        search = re.sub(r"[ \t]+", " ", without_marks).strip()

    return normalized, search
