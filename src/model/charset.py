"""Profile-separated, versioned character vocabularies for MIRAS OCR Phase P05."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from pathlib import Path
from typing import Any
import unicodedata

from src.datasets.exceptions import ProfileValidationError
from src.datasets.profiles import ProfileRegistry, ProfileSpec
from src.model.exceptions import (
    CharsetValidationError,
    ProfileMismatchError,
    ProfileNotTrainableError,
    SpecialTokenInTargetError,
    UnknownCharacterError,
)

CTC_BLANK_INDEX: int = 0
CTC_BLANK_SYMBOL: str = "<CTC_BLANK>"
CHARSET_SCHEMA_VERSION: str = "p05_charset_spec_v1"

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHARSETS_DIR = _REPO_ROOT / "configs" / "charsets"


class UnknownCharPolicy(str, Enum):
    """Policy governing characters absent from a profile's character vocabulary."""

    ERROR = "error"


def _is_arabic_presentation_form(code: int) -> bool:
    """Return True if ``code`` is an Arabic Presentation Form-A or Form-B glyph."""
    return (0xFB50 <= code <= 0xFDFF) or (0xFE70 <= code <= 0xFEFF)


def _is_arabic_script_codepoint(code: int) -> bool:
    """Return True if ``code`` lies in standard Arabic Unicode blocks."""
    return (
        (0x0600 <= code <= 0x06FF)
        or (0x0750 <= code <= 0x077F)
        or (0x08A0 <= code <= 0x08FF)
    )


def _is_latin_alphabetic_codepoint(code: int) -> bool:
    """Return True if ``code`` is a Basic or Extended Latin alphabetic letter."""
    return (
        (0x0041 <= code <= 0x005A)
        or (0x0061 <= code <= 0x007A)
        or (0x00C0 <= code <= 0x024F)
    )


def _validate_character_tuple(
    characters: tuple[str, ...],
    *,
    script_code: str,
    charset_policy_id: str,
) -> None:
    """Validate vocabulary uniqueness, canonical Unicode code points, and script isolation."""
    if not characters:
        raise CharsetValidationError(
            f"Charset '{charset_policy_id}' must define at least one character."
        )

    seen: set[str] = set()
    for idx, ch in enumerate(characters):
        if not isinstance(ch, str) or len(ch) != 1:
            raise CharsetValidationError(
                f"Charset '{charset_policy_id}' entry at index {idx} must be a single Unicode "
                f"character; got {ch!r}."
            )
        code = ord(ch)
        if code < 32 or code == 127:
            raise CharsetValidationError(
                f"Charset '{charset_policy_id}' forbids control character U+{code:04X} at index {idx}."
            )
        if ch in seen:
            raise CharsetValidationError(
                f"Charset '{charset_policy_id}' contains duplicate character {ch!r} (U+{code:04X})."
            )
        if _is_arabic_presentation_form(code):
            raise CharsetValidationError(
                f"Charset '{charset_policy_id}' forbids Arabic Presentation Form {ch!r} "
                f"(U+{code:04X}). Use canonical base Unicode characters only."
            )
        if script_code == "Latn" and _is_arabic_script_codepoint(code):
            raise CharsetValidationError(
                f"Latin-script charset '{charset_policy_id}' cannot include Arabic-block "
                f"character {ch!r} (U+{code:04X}). Keep inventories strictly separated."
            )
        if script_code == "Arab" and _is_latin_alphabetic_codepoint(code):
            raise CharsetValidationError(
                f"Arabic-script charset '{charset_policy_id}' cannot include Latin alphabetic "
                f"letter {ch!r} (U+{code:04X}). Keep inventories strictly separated."
            )
        seen.add(ch)


def _validate_against_profile_registry(
    *,
    profile_id: str,
    charset_policy_id: str,
    language_code: str,
    script_code: str,
    reading_direction: str,
    registry: ProfileRegistry | None,
) -> ProfileSpec:
    """Verify that the charset metadata strictly matches the canonical ``ProfileSpec``."""
    reg = registry if registry is not None else ProfileRegistry.from_yaml_file()
    try:
        spec = reg.get(profile_id, allow_aliases=False)
    except ProfileValidationError as exc:
        raise ProfileMismatchError(str(exc)) from exc

    eligible, block_reason = reg.check_general_training_eligibility(
        spec.profile_id, allow_aliases=False
    )
    if not eligible:
        raise ProfileNotTrainableError(
            block_reason
            or f"Profile '{spec.profile_id}' is blocked from general model training."
        )

    mismatches: list[str] = []
    if charset_policy_id != spec.charset_policy_id:
        mismatches.append(
            f"charset_policy_id={charset_policy_id!r} (expected {spec.charset_policy_id!r})"
        )
    if language_code != spec.language_code:
        mismatches.append(f"language_code={language_code!r} (expected {spec.language_code!r})")
    if script_code != spec.script_code:
        mismatches.append(f"script_code={script_code!r} (expected {spec.script_code!r})")
    if reading_direction != spec.reading_direction:
        mismatches.append(
            f"reading_direction={reading_direction!r} (expected {spec.reading_direction!r})"
        )
    if mismatches:
        raise ProfileMismatchError(
            f"Charset '{charset_policy_id}' conflicts with profile '{spec.profile_id}': "
            + ", ".join(mismatches)
            + "."
        )
    return spec


@dataclass(frozen=True)
class CharacterSet:
    """Immutable, profile-bound character vocabulary with reserved CTC blank index ``0``."""

    charset_policy_id: str
    charset_version: str
    profile_id: str
    language_code: str
    script_code: str
    reading_direction: str
    characters: tuple[str, ...]
    blank_index: int = CTC_BLANK_INDEX
    blank_symbol: str = CTC_BLANK_SYMBOL
    description: str = ""
    _char_to_idx: dict[str, int] = field(init=False, repr=False, compare=False)
    _idx_to_char: dict[int, str] = field(init=False, repr=False, compare=False)
    _sha256: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.charset_policy_id, str) or not self.charset_policy_id.strip():
            raise CharsetValidationError("charset_policy_id must be a non-empty string.")
        if not isinstance(self.charset_version, str) or not self.charset_version.strip():
            raise CharsetValidationError("charset_version must be a non-empty string.")
        if self.blank_index != CTC_BLANK_INDEX:
            raise CharsetValidationError(
                f"CTC blank_index must be reserved at {CTC_BLANK_INDEX}; got {self.blank_index!r}."
            )
        if self.blank_symbol != CTC_BLANK_SYMBOL:
            raise CharsetValidationError(
                f"CTC blank_symbol must be {CTC_BLANK_SYMBOL!r}; got {self.blank_symbol!r}."
            )
        if not isinstance(self.characters, tuple):
            object.__setattr__(self, "characters", tuple(self.characters))

        _validate_character_tuple(
            self.characters,
            script_code=self.script_code,
            charset_policy_id=self.charset_policy_id,
        )

        # Reserve index 0 for CTC blank; characters occupy indices 1 .. N.
        char_to_idx: dict[str, int] = {}
        idx_to_char: dict[int, str] = {}
        for offset, ch in enumerate(self.characters, start=1):
            char_to_idx[ch] = offset
            idx_to_char[offset] = ch

        canonical = json.dumps(
            {
                "charset_policy_id": self.charset_policy_id,
                "charset_version": self.charset_version,
                "profile_id": self.profile_id,
                "blank_index": self.blank_index,
                "characters": list(self.characters),
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()

        object.__setattr__(self, "_char_to_idx", char_to_idx)
        object.__setattr__(self, "_idx_to_char", idx_to_char)
        object.__setattr__(self, "_sha256", digest)

    @property
    def vocab_size(self) -> int:
        """Number of non-blank text characters in this vocabulary."""
        return len(self.characters)

    @property
    def num_classes(self) -> int:
        """Total classifier output classes: ``1 (CTC blank at 0) + vocab_size``."""
        return 1 + len(self.characters)

    @property
    def charset_sha256(self) -> str:
        """Deterministic SHA-256 fingerprint of this charset identity and character order."""
        return self._sha256

    def validate_profile(self, profile_id: str) -> None:
        """Verify that ``profile_id`` matches this charset's bound profile."""
        if profile_id != self.profile_id:
            raise ProfileMismatchError(
                f"Profile mismatch: charset '{self.charset_policy_id}' belongs to "
                f"'{self.profile_id}', not {profile_id!r}."
            )

    def contains_char(self, ch: str) -> bool:
        """Return True if ``ch`` is present in this charset's non-blank inventory."""
        return ch in self._char_to_idx

    def char_to_index(self, ch: str) -> int:
        """Return the 1-based class index for ``ch``, raising ``UnknownCharacterError`` if absent."""
        if ch not in self._char_to_idx:
            name = unicodedata.name(ch, "UNKNOWN") if len(ch) == 1 else "INVALID"
            raise UnknownCharacterError(
                character=ch if len(ch) == 1 else "?",
                position=0,
                profile_id=self.profile_id,
                charset_policy_id=self.charset_policy_id,
                unicode_name=name,
            )
        return self._char_to_idx[ch]

    def index_to_char(self, idx: int) -> str:
        """Return the character at 1-based index ``idx``, rejecting CTC blank ``0`` and out-of-range."""
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise CharsetValidationError(f"Token index must be an int; got {idx!r}.")
        if idx == self.blank_index:
            raise CharsetValidationError(
                f"Index {self.blank_index} is reserved for CTC blank ({self.blank_symbol}) "
                "and does not represent a Unicode character."
            )
        if idx not in self._idx_to_char:
            raise CharsetValidationError(
                f"Token index {idx} is out of range [1, {self.vocab_size}] for "
                f"charset '{self.charset_policy_id}'."
            )
        return self._idx_to_char[idx]

    def index_to_symbol(self, idx: int) -> str:
        """Return ``<CTC_BLANK>`` for index ``0`` or the character for ``1..vocab_size``."""
        if not isinstance(idx, int) or isinstance(idx, bool):
            raise CharsetValidationError(f"Token index must be an int; got {idx!r}.")
        if idx == self.blank_index:
            return self.blank_symbol
        return self.index_to_char(idx)

    def encode(
        self,
        text: str,
        *,
        profile_id: str | None = None,
        unknown_policy: UnknownCharPolicy = UnknownCharPolicy.ERROR,
        reject_special_tokens: bool = True,
    ) -> tuple[int, ...]:
        """Encode ``text`` into exact 1-based class indices without normalizing Unicode code points.

        Args:
            text: Ground-truth Unicode string in logical reading order.
            profile_id: Optional caller profile ID checked strictly against this charset.
            unknown_policy: Must be ``UnknownCharPolicy.ERROR``; unknown chars are never
                silently remapped or dropped.
            reject_special_tokens: When True, rejects P04 ``[[...]]`` markers such as
                ``[[ILLEGIBLE]]`` or ``[[LACUNA]]`` from entering CTC training targets.
        """
        if not isinstance(text, str):
            raise CharsetValidationError(f"text must be a str; got {type(text).__name__}.")
        if profile_id is not None:
            self.validate_profile(profile_id)
        if not isinstance(unknown_policy, UnknownCharPolicy):
            raise CharsetValidationError(
                f"Invalid unknown_policy {unknown_policy!r}; expected UnknownCharPolicy.ERROR."
            )
        if reject_special_tokens and ("[[" in text or "]]" in text):
            raise SpecialTokenInTargetError(
                f"Target text for profile '{self.profile_id}' contains P04 '[[...]]' special-token "
                "markers. Filter or resolve diplomatic annotations before CTC encoding."
            )

        indices: list[int] = []
        for pos, ch in enumerate(text):
            idx = self._char_to_idx.get(ch)
            if idx is None:
                raise UnknownCharacterError(
                    character=ch,
                    position=pos,
                    profile_id=self.profile_id,
                    charset_policy_id=self.charset_policy_id,
                    unicode_name=unicodedata.name(ch, "UNKNOWN"),
                )
            indices.append(idx)
        return tuple(indices)

    def decode_indices(
        self,
        indices: Sequence[int],
        *,
        reject_blank: bool = True,
    ) -> str:
        """Convert class indices back into an unmodified logical Unicode string."""
        chars: list[str] = []
        for raw_idx in indices:
            idx = int(raw_idx)
            if idx == self.blank_index:
                if reject_blank:
                    raise CharsetValidationError(
                        f"CTC blank index ({self.blank_index}) cannot appear in decoded text."
                    )
                continue
            chars.append(self.index_to_char(idx))
        return "".join(chars)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this charset into a ``p05_charset_spec_v1`` dictionary."""
        return {
            "schema_version": CHARSET_SCHEMA_VERSION,
            "charset_policy_id": self.charset_policy_id,
            "charset_version": self.charset_version,
            "profile_id": self.profile_id,
            "language_code": self.language_code,
            "script_code": self.script_code,
            "reading_direction": self.reading_direction,
            "blank_index": self.blank_index,
            "blank_symbol": self.blank_symbol,
            "description": self.description,
            "characters": list(self.characters),
        }

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        registry: ProfileRegistry | None = None,
    ) -> CharacterSet:
        """Validate and construct a ``CharacterSet`` from a decoded JSON dictionary."""
        if not isinstance(payload, dict):
            raise CharsetValidationError("Charset payload must be a JSON object.")
        schema_ver = payload.get("schema_version")
        if schema_ver != CHARSET_SCHEMA_VERSION:
            raise CharsetValidationError(
                f"Expected schema_version={CHARSET_SCHEMA_VERSION!r}; got {schema_ver!r}."
            )

        required_keys = (
            "charset_policy_id",
            "charset_version",
            "profile_id",
            "language_code",
            "script_code",
            "reading_direction",
            "blank_index",
            "blank_symbol",
            "description",
            "characters",
        )
        for key in required_keys:
            if key not in payload:
                raise CharsetValidationError(f"Charset spec missing required key '{key}'.")

        raw_chars = payload["characters"]
        if not isinstance(raw_chars, list) or not raw_chars:
            raise CharsetValidationError("Charset 'characters' must be a non-empty list.")

        profile_id = str(payload["profile_id"])
        charset_policy_id = str(payload["charset_policy_id"])
        language_code = str(payload["language_code"])
        script_code = str(payload["script_code"])
        reading_direction = str(payload["reading_direction"])

        _validate_against_profile_registry(
            profile_id=profile_id,
            charset_policy_id=charset_policy_id,
            language_code=language_code,
            script_code=script_code,
            reading_direction=reading_direction,
            registry=registry,
        )

        blank_index_raw = payload["blank_index"]
        if isinstance(blank_index_raw, bool) or not isinstance(blank_index_raw, int):
            raise CharsetValidationError(
                f"Charset blank_index must be integer {CTC_BLANK_INDEX}; got {blank_index_raw!r}."
            )

        return cls(
            charset_policy_id=charset_policy_id,
            charset_version=str(payload["charset_version"]),
            profile_id=profile_id,
            language_code=language_code,
            script_code=script_code,
            reading_direction=reading_direction,
            characters=tuple(raw_chars),
            blank_index=blank_index_raw,
            blank_symbol=str(payload["blank_symbol"]),
            description=str(payload["description"]),
        )

    @classmethod
    def from_json_file(
        cls,
        path: str | Path,
        *,
        registry: ProfileRegistry | None = None,
    ) -> CharacterSet:
        """Load and validate a ``CharacterSet`` from a JSON file on disk."""
        resolved = Path(path)
        if not resolved.exists():
            raise CharsetValidationError(f"Charset file not found: '{resolved}'.")
        try:
            payload = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CharsetValidationError(
                f"Failed to read charset JSON '{resolved}': {exc}"
            ) from exc
        return cls.from_dict(payload, registry=registry)

    @classmethod
    def for_profile(
        cls,
        profile_id: str,
        *,
        charsets_dir: str | Path = DEFAULT_CHARSETS_DIR,
        registry: ProfileRegistry | None = None,
    ) -> CharacterSet:
        """Load the canonical ``CharacterSet`` bound to ``profile_id``."""
        reg = registry if registry is not None else ProfileRegistry.from_yaml_file()
        try:
            spec = reg.get(profile_id, allow_aliases=False)
        except ProfileValidationError as exc:
            raise ProfileMismatchError(str(exc)) from exc

        eligible, block_reason = reg.check_general_training_eligibility(
            spec.profile_id, allow_aliases=False
        )
        if not eligible:
            raise ProfileNotTrainableError(
                block_reason
                or f"Profile '{spec.profile_id}' is blocked from general model training."
            )

        charset_path = Path(charsets_dir) / f"{spec.charset_policy_id}.json"
        return cls.from_json_file(charset_path, registry=reg)
