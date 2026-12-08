"""Arabic Unicode inspection, contextual joining, combining-mark audit, and search normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
import unicodedata

from src.annotation.policy import derive_normalized_and_search_text

ARABIC_TATWEEL: str = "\u0640"

ARABIC_HARAKAT_MARKS: frozenset[str] = frozenset(
    {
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

ARABIC_SHORT_VOWEL_MARKS: frozenset[str] = frozenset(
    {
        "\u064b",  # Fathatan
        "\u064c",  # Dammatan
        "\u064d",  # Kasratan
        "\u064e",  # Fatha
        "\u064f",  # Damma
        "\u0650",  # Kasra
        "\u0652",  # Sukun
    }
)

ARABIC_HAMZA_ALEF_CHARS: frozenset[str] = frozenset("ءآأؤإئا")

# Historical Arabic print/lithograph letters (dotless rasm and Maghrebi pointing) & rubric star.
ARABIC_HISTORICAL_ARCHAIC_LETTERS: frozenset[str] = frozenset("ٮٯڢڧ")
ARABIC_HISTORICAL_RUBRIC_SYMBOLS: frozenset[str] = frozenset("٭")
# Diagnostic indicator characters from Ottoman Turkish, Persian, or Urdu Arabic-script orthographies.
# Absence of these characters does NOT prove a document is Arabic (language must come from metadata).
ARABIC_SCRIPT_NON_ARABIC_INDICATOR_CHARS: frozenset[str] = frozenset("پچژگڭکیہٹڈڑے")

# Ottoman Turkish / Persian letters and orthographic variant families (P09).
OTTOMAN_PERSIAN_SPECIFIC_LETTERS: frozenset[str] = frozenset("پچژگڭکیۀہھ")
OTTOMAN_KEF_FAMILY: frozenset[str] = frozenset("كکگڭ")
OTTOMAN_YE_FAMILY: frozenset[str] = frozenset("یيى")
OTTOMAN_HE_IZAFET_FAMILY: frozenset[str] = frozenset("هةۀہھ")

# Standard + historical Arabic + Ottoman/Persian letter joining classes (Unicode ArabicShaping.txt).
ARABIC_DUAL_JOINING: frozenset[str] = frozenset("بتثجحخسشصضطظعغفقكلمنهيئٮٯڢڧپچکگڭیہھ")
ARABIC_RIGHT_JOINING: frozenset[str] = frozenset("اأإآدذرزوؤةىژۀ")
ARABIC_NON_JOINING: frozenset[str] = frozenset("ء")

EASTERN_ARABIC_DIGITS: str = "٠١٢٣٤٥٦٧٨٩"
EXTENDED_ARABIC_INDIC_DIGITS: str = "۰۱۲۳۴۵۶۷۸۹"
WESTERN_DIGITS: str = "0123456789"

ARABIC_PUNCTUATION_CHARS: frozenset[str] = frozenset(
    "،؛؟٪٭«».,:!?'\"""()[]-–/"
)

_ALEF_SEARCH_MAP: dict[int, str] = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
    }
)
# Opt-in search-only mapping for unambiguous Maghrebi / dotless-qaf historical letters.
# Intentionally excludes 'ٮ' (U+066E) because it is 5-way ambiguous (ب/ت/ث/ن/ي) and must never be guessed.
_HISTORICAL_ARCHAIC_SEARCH_MAP: dict[int, str] = str.maketrans(
    {
        "ڢ": "ف",
        "ڧ": "ق",
        "ٯ": "ق",
    }
)
_EASTERN_TO_WESTERN_TRANS = str.maketrans(
    EASTERN_ARABIC_DIGITS + EXTENDED_ARABIC_INDIC_DIGITS,
    WESTERN_DIGITS + WESTERN_DIGITS,
)
_WESTERN_TO_EASTERN_TRANS = str.maketrans(
    WESTERN_DIGITS + EXTENDED_ARABIC_INDIC_DIGITS,
    EASTERN_ARABIC_DIGITS + EASTERN_ARABIC_DIGITS,
)
# Opt-in search-only folding for cross-edition Ottoman typographic code-point variants.
# Preserves phonemic Ottoman letters (پ چ ژ گ ڭ), ta marbuta vs ha (ة/ه), and alif maksura vs ya (ى/ي).
_OTTOMAN_CANONICAL_SEARCH_MAP: dict[int, str] = str.maketrans(
    {
        "ک": "ك",
        "ی": "ي",
        "ۀ": "ه",
        "ہ": "ه",
        "ھ": "ه",
    }
)


def _classify_joining_type(ch: str) -> str:
    if ch in ARABIC_DUAL_JOINING:
        return "dual_joining"
    if ch in ARABIC_RIGHT_JOINING:
        return "right_joining"
    if ch in ARABIC_NON_JOINING:
        return "non_joining"
    if ch == ARABIC_TATWEEL:
        return "join_causing"
    if unicodedata.category(ch) == "Mn":
        return "transparent_mark"
    return "non_joining_other"


def _classify_role(ch: str) -> str:
    if ch == " ":
        return "whitespace"
    if ch == ARABIC_TATWEEL:
        return "tatweel"
    if ch in ARABIC_HARAKAT_MARKS or unicodedata.category(ch) == "Mn":
        return "combining_mark"
    if ch in ARABIC_HISTORICAL_ARCHAIC_LETTERS:
        return "historical_arabic_letter"
    if ch in ARABIC_HISTORICAL_RUBRIC_SYMBOLS:
        return "historical_rubric_symbol"
    if ch in OTTOMAN_PERSIAN_SPECIFIC_LETTERS:
        return "ottoman_persian_letter"
    if ch in ARABIC_HAMZA_ALEF_CHARS:
        return "hamza_or_alef_letter"
    if ch in ARABIC_DUAL_JOINING or ch in ARABIC_RIGHT_JOINING:
        return "arabic_letter"
    if ch in EASTERN_ARABIC_DIGITS:
        return "eastern_arabic_digit"
    if ch in EXTENDED_ARABIC_INDIC_DIGITS:
        return "extended_arabic_indic_digit"
    if ch in WESTERN_DIGITS:
        return "western_digit"
    if ch in ARABIC_PUNCTUATION_CHARS:
        return "punctuation"
    return "other"


@dataclass(frozen=True)
class ArabicCodePointInfo:
    """Detailed Unicode metadata for one code point inside a logical Arabic string."""

    index: int
    char: str
    codepoint_hex: str
    unicode_name: str
    category: str
    combining_class: int
    role: str
    joining_type: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize code-point metadata to a JSON-compatible dictionary."""
        return {
            "index": self.index,
            "char": self.char,
            "codepoint_hex": self.codepoint_hex,
            "unicode_name": self.unicode_name,
            "category": self.category,
            "combining_class": self.combining_class,
            "role": self.role,
            "joining_type": self.joining_type,
        }


@dataclass(frozen=True)
class ArabicCombiningIssue:
    """Detected combining-mark ordering or attachment anomaly in an Arabic string."""

    kind: Literal[
        "non_nfc_sequence",
        "shadda_before_vowel",
        "orphaned_combining_mark",
        "duplicate_vowel_mark",
    ]
    index: int
    snippet: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize combining issue to a JSON-compatible dictionary."""
        return {
            "kind": self.kind,
            "index": self.index,
            "snippet": self.snippet,
            "message": self.message,
        }


@dataclass(frozen=True)
class ArabicCombiningAudit:
    """Summary of NFC status, harakat/tatweel presence, and combining-mark validity."""

    is_nfc: bool
    has_harakat: bool
    has_tatweel: bool
    base_letter_count: int
    harakat_count: int
    tatweel_count: int
    issues: tuple[ArabicCombiningIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize combining audit summary to a JSON-compatible dictionary."""
        return {
            "is_nfc": self.is_nfc,
            "has_harakat": self.has_harakat,
            "has_tatweel": self.has_tatweel,
            "base_letter_count": self.base_letter_count,
            "harakat_count": self.harakat_count,
            "tatweel_count": self.tatweel_count,
            "issues": [issue.to_dict() for issue in self.issues],
        }


@dataclass(frozen=True)
class ArabicTextForms:
    """Explicit separation between verbatim raw text, NFC normalized text, and search variants."""

    text_raw: str
    text_normalized: str
    text_search_diacritic_insensitive: str
    text_search_alef_diacritic_insensitive: str

    def to_dict(self) -> dict[str, str]:
        """Serialize all separated Arabic text representations."""
        return {
            "text_raw": self.text_raw,
            "text_normalized": self.text_normalized,
            "text_search_diacritic_insensitive": self.text_search_diacritic_insensitive,
            "text_search_alef_diacritic_insensitive": self.text_search_alef_diacritic_insensitive,
        }


@dataclass(frozen=True)
class HistoricalArabicTextForms:
    """Separated diplomatic raw, NFC normalized, and opt-in historical search representations."""

    text_raw: str
    text_normalized: str
    text_search_diacritic_insensitive: str
    text_search_historical_folded: str

    def to_dict(self) -> dict[str, str]:
        """Serialize all separated historical Arabic text representations."""
        return {
            "text_raw": self.text_raw,
            "text_normalized": self.text_normalized,
            "text_search_diacritic_insensitive": self.text_search_diacritic_insensitive,
            "text_search_historical_folded": self.text_search_historical_folded,
        }


@dataclass(frozen=True)
class OttomanTextForms:
    """Separated diplomatic raw, NFC normalized, and opt-in Ottoman search representations."""

    text_raw: str
    text_normalized: str
    text_search_diacritic_insensitive: str
    text_search_ottoman_canonical_folded: str

    def to_dict(self) -> dict[str, str]:
        """Serialize all separated Ottoman Turkish text representations."""
        return {
            "text_raw": self.text_raw,
            "text_normalized": self.text_normalized,
            "text_search_diacritic_insensitive": self.text_search_diacritic_insensitive,
            "text_search_ottoman_canonical_folded": self.text_search_ottoman_canonical_folded,
        }


def inspect_arabic_codepoints(text: str) -> tuple[ArabicCodePointInfo, ...]:
    """Inspect every logical Unicode code point in ``text`` without altering it."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str; got {type(text).__name__}.")
    items: list[ArabicCodePointInfo] = []
    for idx, ch in enumerate(text):
        items.append(
            ArabicCodePointInfo(
                index=idx,
                char=ch,
                codepoint_hex=f"U+{ord(ch):04X}",
                unicode_name=unicodedata.name(ch, "UNKNOWN"),
                category=unicodedata.category(ch),
                combining_class=unicodedata.combining(ch),
                role=_classify_role(ch),
                joining_type=_classify_joining_type(ch),
            )
        )
    return tuple(items)


def segment_arabic_base_and_marks(text: str) -> tuple[tuple[str, str], ...]:
    """Group each base character with its immediately following ``Mn`` combining marks.

    Leading orphaned combining marks (appearing before any base character) are paired
    with an empty base string ``""``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str; got {type(text).__name__}.")
    clusters: list[tuple[str, str]] = []
    current_base: str | None = None
    current_marks: list[str] = []

    for ch in text:
        if unicodedata.category(ch) == "Mn":
            if current_base is None:
                clusters.append(("", ch))
            else:
                current_marks.append(ch)
        else:
            if current_base is not None:
                clusters.append((current_base, "".join(current_marks)))
            current_base = ch
            current_marks = []

    if current_base is not None:
        clusters.append((current_base, "".join(current_marks)))
    return tuple(clusters)


def audit_arabic_combining_sequences(text: str) -> ArabicCombiningAudit:
    """Audit Unicode NFC canonical order, orphaned marks, and stacked vowel sequences."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str; got {type(text).__name__}.")

    nfc_text = unicodedata.normalize("NFC", text)
    is_nfc = text == nfc_text
    issues: list[ArabicCombiningIssue] = []

    if not is_nfc:
        issues.append(
            ArabicCombiningIssue(
                kind="non_nfc_sequence",
                index=0,
                snippet=text[:32],
                message=(
                    "String differs from canonical Unicode NFC (for example due to decomposed "
                    "alef/hamza marks or non-canonical combining-mark ordering)."
                ),
            )
        )

    base_letter_count = 0
    harakat_count = 0
    tatweel_count = 0

    for idx, ch in enumerate(text):
        if ch == ARABIC_TATWEEL:
            tatweel_count += 1
        elif ch in ARABIC_HARAKAT_MARKS or unicodedata.category(ch) == "Mn":
            harakat_count += 1
        elif ch in ARABIC_DUAL_JOINING or ch in ARABIC_RIGHT_JOINING or ch in ARABIC_NON_JOINING:
            base_letter_count += 1

        if ch == "\u0651" and idx + 1 < len(text) and text[idx + 1] in ARABIC_SHORT_VOWEL_MARKS:
            issues.append(
                ArabicCombiningIssue(
                    kind="shadda_before_vowel",
                    index=idx,
                    snippet=text[max(0, idx - 1) : idx + 2],
                    message=(
                        "Shadda (U+0651, ccc=33) precedes a short vowel/tanween mark (ccc=27..32); "
                        "Unicode NFC places the vowel mark before shadda."
                    ),
                )
            )

    # Audit orphaned marks and duplicate vowel marks on a single base character.
    pos = 0
    while pos < len(text):
        ch = text[pos]
        if unicodedata.category(ch) == "Mn":
            issues.append(
                ArabicCombiningIssue(
                    kind="orphaned_combining_mark",
                    index=pos,
                    snippet=text[pos : pos + 2],
                    message=f"Combining mark U+{ord(ch):04X} appears without a preceding base character.",
                )
            )
            pos += 1
            continue

        base_idx = pos
        pos += 1
        marks_on_base: list[tuple[int, str]] = []
        while pos < len(text) and unicodedata.category(text[pos]) == "Mn":
            marks_on_base.append((pos, text[pos]))
            pos += 1

        if marks_on_base and (ch == " " or ch in ARABIC_PUNCTUATION_CHARS):
            first_m_idx, first_m = marks_on_base[0]
            issues.append(
                ArabicCombiningIssue(
                    kind="orphaned_combining_mark",
                    index=first_m_idx,
                    snippet=text[base_idx : marks_on_base[-1][0] + 1],
                    message=(
                        f"Combining mark U+{ord(first_m):04X} is attached to whitespace or punctuation "
                        f"({ch!r}) rather than an Arabic base letter."
                    ),
                )
            )

        vowel_marks = [(m_idx, m_ch) for m_idx, m_ch in marks_on_base if m_ch in ARABIC_SHORT_VOWEL_MARKS]
        if len(vowel_marks) > 1:
            issues.append(
                ArabicCombiningIssue(
                    kind="duplicate_vowel_mark",
                    index=vowel_marks[1][0],
                    snippet=text[base_idx : marks_on_base[-1][0] + 1],
                    message=(
                        f"Base character {ch!r} carries {len(vowel_marks)} conflicting short-vowel/sukun marks."
                    ),
                )
            )

    return ArabicCombiningAudit(
        is_nfc=is_nfc,
        has_harakat=harakat_count > 0,
        has_tatweel=tatweel_count > 0,
        base_letter_count=base_letter_count,
        harakat_count=harakat_count,
        tatweel_count=tatweel_count,
        issues=tuple(issues),
    )


def compute_arabic_joining_positions(text: str) -> tuple[str | None, ...]:
    """Compute contextual joining positions (``isolated|initial|medial|final``) per code point.

    Transparent combining marks (``Mn``), spaces, digits, punctuation, and ``tatweel``
    receive ``None``. Combining marks are skipped when determining left/right letter
    neighbors, while ``tatweel`` acts as join-causing.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str; got {type(text).__name__}.")

    n = len(text)
    if n == 0:
        return ()

    def _is_transparent(ch: str) -> bool:
        return unicodedata.category(ch) == "Mn"

    prev_non_trans: list[str | None] = [None] * n
    last_base: str | None = None
    for idx, ch in enumerate(text):
        prev_non_trans[idx] = last_base
        if not _is_transparent(ch):
            last_base = ch

    next_non_trans: list[str | None] = [None] * n
    next_base: str | None = None
    for idx in range(n - 1, -1, -1):
        ch = text[idx]
        next_non_trans[idx] = next_base
        if not _is_transparent(ch):
            next_base = ch

    positions: list[str | None] = []
    for idx, ch in enumerate(text):
        if ch in ARABIC_NON_JOINING:
            positions.append("isolated")
            continue
        if ch not in ARABIC_DUAL_JOINING and ch not in ARABIC_RIGHT_JOINING:
            positions.append(None)
            continue

        prev_ch = prev_non_trans[idx]
        next_ch = next_non_trans[idx]

        joins_prev = prev_ch is not None and (
            prev_ch in ARABIC_DUAL_JOINING or prev_ch == ARABIC_TATWEEL
        )
        joins_next = (
            ch in ARABIC_DUAL_JOINING
            and next_ch is not None
            and (
                next_ch in ARABIC_DUAL_JOINING
                or next_ch in ARABIC_RIGHT_JOINING
                or next_ch == ARABIC_TATWEEL
            )
        )

        if joins_prev and joins_next:
            positions.append("medial")
        elif not joins_prev and joins_next:
            positions.append("initial")
        elif joins_prev and not joins_next:
            positions.append("final")
        else:
            positions.append("isolated")

    return tuple(positions)


def strip_arabic_diacritics(text: str) -> str:
    """Return a copy of ``text`` with Arabic combining marks (harakat) removed.

    Never mutates or replaces ``text_raw``. Does NOT alter tatweel, hamza-on-alef,
    ta marbuta, or alif maqsura.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str; got {type(text).__name__}.")
    return "".join(ch for ch in text if ch not in ARABIC_HARAKAT_MARKS)


def strip_arabic_tatweel(text: str) -> str:
    """Return a copy of ``text`` with tatweel/kashida (U+0640) removed."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str; got {type(text).__name__}.")
    return text.replace(ARABIC_TATWEEL, "")


def normalize_arabic_alef_variants_for_search(text: str) -> str:
    """Search-only Alef folding (``أ / إ / آ -> ا``); preserves ``ة/ه``, ``ى/ي``, ``ؤ``, ``ئ``, ``ء``.

    Strictly for opt-in search matching; never overwrite ``text_raw`` or ``text_normalized``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str; got {type(text).__name__}.")
    return text.translate(_ALEF_SEARCH_MAP)


def normalize_arabic_numerals_for_search(
    text: str,
    *,
    target: Literal["western", "eastern"] = "western",
) -> str:
    """Convert Arabic digits for search normalization without mutating raw transcriptions."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str; got {type(text).__name__}.")
    if target == "western":
        return text.translate(_EASTERN_TO_WESTERN_TRANS)
    if target == "eastern":
        return text.translate(_WESTERN_TO_EASTERN_TRANS)
    raise ValueError(f"Unsupported numeral target {target!r}; expected 'western' or 'eastern'.")


def build_arabic_search_variants(text_raw: str) -> ArabicTextForms:
    """Build ``text_normalized`` and separate search variants from verbatim ``text_raw``."""
    text_norm, text_search = derive_normalized_and_search_text(
        text_raw,
        profile_id="ar_modern_print",
        normalization_policy_id="ar_standard_norm_v1",
    )
    text_search_alef = normalize_arabic_alef_variants_for_search(text_search)
    return ArabicTextForms(
        text_raw=text_raw,
        text_normalized=text_norm,
        text_search_diacritic_insensitive=text_search,
        text_search_alef_diacritic_insensitive=text_search_alef,
    )


def compute_diacritic_density(text: str) -> float:
    """Compute per-line harakat-to-base-letter density ``harakat_count / max(1, base_letter_count)``."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str; got {type(text).__name__}.")
    audit = audit_arabic_combining_sequences(text)
    if audit.harakat_count == 0:
        return 0.0
    return round(audit.harakat_count / max(1, audit.base_letter_count), 6)


def classify_diacritic_density_bucket(density: float) -> str:
    """Map a numeric diacritic density ratio into a deterministic stratification bucket."""
    if density <= 0.0:
        return "unvocalized_0.00"
    if density <= 0.25:
        return "sparse_0.01_to_0.25"
    return "dense_gt_0.25"


def fold_historical_arabic_archaic_letters_for_search(text: str) -> str:
    """Opt-in search-only folding of unambiguous archaic/Maghrebi letters (``ڢ->ف``, ``ڧ/ٯ->ق``).

    Never mutates ``text_raw`` or ``text_normalized``, never folds ``ة/ه`` or ``ى/ي``,
    and never guesses 5-way ambiguous dotless ``ٮ`` (U+066E).
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str; got {type(text).__name__}.")
    return text.translate(_HISTORICAL_ARCHAIC_SEARCH_MAP)


def build_historical_arabic_search_variants(text_raw: str) -> HistoricalArabicTextForms:
    """Build diplomatic ``text_normalized`` and opt-in historical search fields without altering ``text_raw``."""
    text_norm, text_search = derive_normalized_and_search_text(
        text_raw,
        profile_id="ar_historical_print",
        normalization_policy_id="ar_historical_norm_v1",
    )
    folded_archaic = fold_historical_arabic_archaic_letters_for_search(text_search)
    folded_full = normalize_arabic_alef_variants_for_search(folded_archaic)
    return HistoricalArabicTextForms(
        text_raw=text_raw,
        text_normalized=text_norm,
        text_search_diacritic_insensitive=text_search,
        text_search_historical_folded=folded_full,
    )


def fold_ottoman_variants_for_search(text: str) -> str:
    """Opt-in search-only folding of Ottoman typographic variants (``ک->ك``, ``ی->ي``, ``ۀ/ہ/ھ->ه``, ``أ/إ/آ->ا``).

    Never mutates ``text_raw`` or ``text_normalized``; preserves phonemic Ottoman letters
    (``پ چ ژ گ ڭ``), ``ة/ه``, and ``ى/ي``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str; got {type(text).__name__}.")
    return normalize_arabic_alef_variants_for_search(text.translate(_OTTOMAN_CANONICAL_SEARCH_MAP))


def build_ottoman_search_variants(text_raw: str) -> OttomanTextForms:
    """Build diplomatic ``text_normalized`` and opt-in Ottoman search fields without altering ``text_raw``."""
    text_norm, text_search = derive_normalized_and_search_text(
        text_raw,
        profile_id="ottoman_print",
        normalization_policy_id="ottoman_norm_v1",
    )
    folded = fold_ottoman_variants_for_search(text_search)
    return OttomanTextForms(
        text_raw=text_raw,
        text_normalized=text_norm,
        text_search_diacritic_insensitive=text_search,
        text_search_ottoman_canonical_folded=folded,
    )
