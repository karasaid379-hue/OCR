"""Profile registry and strict script/language/style separation for MIRAS OCR."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from src.datasets.exceptions import ProfileValidationError

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES_PATH = _REPO_ROOT / "project_profiles.yaml"

_VALID_DIRECTIONS = frozenset({"ltr", "rtl"})
_VALID_TASKS = frozenset({"OCR", "HTR"})
_VALID_MODALITIES = frozenset({"printed", "handwritten"})


def _parse_commented_yaml_json(raw_text: str, source_name: str) -> dict[str, Any]:
    """Parse ``project_profiles.yaml`` formatted as YAML-1.2-compliant JSON with ``#`` comments."""
    cleaned_lines = [
        line for line in raw_text.splitlines() if not line.lstrip().startswith("#") and line.strip() != ""
    ]
    if not cleaned_lines:
        raise ProfileValidationError(f"Profile registry '{source_name}' is empty.")
    try:
        data = json.loads("\n".join(cleaned_lines))
    except json.JSONDecodeError as exc:
        raise ProfileValidationError(
            f"Failed to parse profile registry '{source_name}': {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise ProfileValidationError(f"Profile registry '{source_name}' must decode to a JSON object.")
    return data


@dataclass(frozen=True)
class ProfileSpec:
    """Immutable metadata contract separating language, script, direction, modality, and style."""

    profile_id: str
    language_code: str
    script_code: str
    reading_direction: str
    recognition_task: str
    text_modality: str
    requires_handwriting_style: bool
    allowed_handwriting_styles: tuple[str, ...]
    eligible_for_general_training: bool
    training_block_reason: str | None
    charset_policy_id: str
    normalization_policy_id: str
    transcription_policy_id: str
    augmentation_policy_id: str
    legacy_aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.profile_id or not isinstance(self.profile_id, str):
            raise ProfileValidationError("profile_id must be a non-empty string.")
        if self.reading_direction not in _VALID_DIRECTIONS:
            raise ProfileValidationError(
                f"Profile '{self.profile_id}' has invalid reading_direction: {self.reading_direction!r}."
            )
        if self.recognition_task not in _VALID_TASKS:
            raise ProfileValidationError(
                f"Profile '{self.profile_id}' has invalid recognition_task: {self.recognition_task!r}."
            )
        if self.text_modality not in _VALID_MODALITIES:
            raise ProfileValidationError(
                f"Profile '{self.profile_id}' has invalid text_modality: {self.text_modality!r}."
            )
        if self.text_modality == "handwritten" and self.recognition_task != "HTR":
            raise ProfileValidationError(
                f"Handwritten profile '{self.profile_id}' must use recognition_task='HTR'."
            )
        if self.text_modality == "printed" and self.recognition_task != "OCR":
            raise ProfileValidationError(
                f"Printed profile '{self.profile_id}' must use recognition_task='OCR'."
            )
        if self.requires_handwriting_style and not self.allowed_handwriting_styles:
            raise ProfileValidationError(
                f"Profile '{self.profile_id}' requires handwriting style but defines none."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this profile spec to a JSON-compatible dictionary."""
        return {
            "profile_id": self.profile_id,
            "language_code": self.language_code,
            "script_code": self.script_code,
            "reading_direction": self.reading_direction,
            "recognition_task": self.recognition_task,
            "text_modality": self.text_modality,
            "requires_handwriting_style": self.requires_handwriting_style,
            "allowed_handwriting_styles": list(self.allowed_handwriting_styles),
            "eligible_for_general_training": self.eligible_for_general_training,
            "training_block_reason": self.training_block_reason,
            "charset_policy_id": self.charset_policy_id,
            "normalization_policy_id": self.normalization_policy_id,
            "transcription_policy_id": self.transcription_policy_id,
            "augmentation_policy_id": self.augmentation_policy_id,
            "legacy_aliases": list(self.legacy_aliases),
        }


class ProfileRegistry:
    """Registry of MIRAS OCR recognition profiles enforcing strict metadata separation."""

    def __init__(self, profiles: tuple[ProfileSpec, ...]) -> None:
        if not profiles:
            raise ProfileValidationError("ProfileRegistry requires at least one ProfileSpec.")
        by_id: dict[str, ProfileSpec] = {}
        alias_map: dict[str, str] = {}
        for spec in profiles:
            if spec.profile_id in by_id:
                raise ProfileValidationError(f"Duplicate profile_id '{spec.profile_id}'.")
            by_id[spec.profile_id] = spec
            for alias in spec.legacy_aliases:
                if alias in by_id or alias in alias_map:
                    raise ProfileValidationError(f"Conflicting legacy alias '{alias}'.")
                alias_map[alias] = spec.profile_id
        self._profiles = by_id
        self._aliases = alias_map

    @classmethod
    def from_yaml_file(cls, path: str | Path = DEFAULT_PROFILES_PATH) -> ProfileRegistry:
        """Load and validate a ``p04_project_profiles_v1`` registry from disk."""
        resolved = Path(path)
        if not resolved.exists():
            raise ProfileValidationError(f"Profile registry file not found: '{resolved}'.")
        payload = _parse_commented_yaml_json(
            resolved.read_text(encoding="utf-8"),
            resolved.name,
        )
        if payload.get("schema_version") != "p04_project_profiles_v1":
            raise ProfileValidationError(
                f"Expected schema_version='p04_project_profiles_v1'; got {payload.get('schema_version')!r}."
            )
        raw_profiles = payload.get("profiles")
        if not isinstance(raw_profiles, list) or not raw_profiles:
            raise ProfileValidationError("'profiles' must be a non-empty list.")

        specs: list[ProfileSpec] = []
        for idx, item in enumerate(raw_profiles):
            if not isinstance(item, dict):
                raise ProfileValidationError(f"profiles[{idx}] must be an object.")
            try:
                spec = ProfileSpec(
                    profile_id=str(item["profile_id"]),
                    language_code=str(item["language_code"]),
                    script_code=str(item["script_code"]),
                    reading_direction=str(item["reading_direction"]),
                    recognition_task=str(item["recognition_task"]),
                    text_modality=str(item["text_modality"]),
                    requires_handwriting_style=bool(item["requires_handwriting_style"]),
                    allowed_handwriting_styles=tuple(str(s) for s in item["allowed_handwriting_styles"]),
                    eligible_for_general_training=bool(item["eligible_for_general_training"]),
                    training_block_reason=(
                        str(item["training_block_reason"])
                        if item["training_block_reason"] is not None
                        else None
                    ),
                    charset_policy_id=str(item["charset_policy_id"]),
                    normalization_policy_id=str(item["normalization_policy_id"]),
                    transcription_policy_id=str(item["transcription_policy_id"]),
                    augmentation_policy_id=str(item["augmentation_policy_id"]),
                    legacy_aliases=tuple(str(a) for a in item.get("legacy_aliases", [])),
                )
            except KeyError as exc:
                raise ProfileValidationError(
                    f"profiles[{idx}] missing required key {exc}."
                ) from exc
            specs.append(spec)
        return cls(tuple(specs))

    def resolve_profile_id(
        self,
        profile_id: str,
        *,
        allow_aliases: bool = True,
    ) -> tuple[str, bool]:
        """Resolve a profile ID or legacy alias into ``(canonical_profile_id, was_alias)``."""
        if not isinstance(profile_id, str) or not profile_id.strip():
            raise ProfileValidationError(f"profile_id must be a non-empty string; got {profile_id!r}.")
        clean = profile_id.strip()
        if clean in self._profiles:
            return clean, False
        if allow_aliases and clean in self._aliases:
            return self._aliases[clean], True
        valid = ", ".join(sorted(self._profiles))
        raise ProfileValidationError(
            f"Unknown profile_id {clean!r}. Canonical profiles: {valid}."
        )

    def get(self, profile_id: str, *, allow_aliases: bool = True) -> ProfileSpec:
        """Fetch a ``ProfileSpec`` by canonical ID or optional legacy alias."""
        canonical_id, _ = self.resolve_profile_id(profile_id, allow_aliases=allow_aliases)
        return self._profiles[canonical_id]

    def list_profiles(self) -> tuple[ProfileSpec, ...]:
        """Return all registered ``ProfileSpec`` records in declaration order."""
        return tuple(self._profiles.values())

    def validate_profile_metadata(
        self,
        profile_id: str,
        *,
        language_code: str | None = None,
        script_code: str | None = None,
        reading_direction: str | None = None,
        text_modality: str | None = None,
        handwriting_style: str | None = None,
        allow_aliases: bool = True,
    ) -> ProfileSpec:
        """Validate that provided metadata axes and handwriting style strictly match ``profile_id``."""
        spec = self.get(profile_id, allow_aliases=allow_aliases)

        checks = (
            ("language_code", language_code, spec.language_code),
            ("script_code", script_code, spec.script_code),
            ("reading_direction", reading_direction, spec.reading_direction),
            ("text_modality", text_modality, spec.text_modality),
        )
        for field_name, provided, expected in checks:
            if provided is not None and provided != expected:
                raise ProfileValidationError(
                    f"Profile '{spec.profile_id}' requires {field_name}={expected!r}, "
                    f"but got {provided!r}."
                )

        if spec.requires_handwriting_style:
            if not handwriting_style or not isinstance(handwriting_style, str) or not handwriting_style.strip():
                raise ProfileValidationError(
                    f"Handwritten profile '{spec.profile_id}' requires an explicit handwriting_style "
                    f"(allowed: {list(spec.allowed_handwriting_styles)})."
                )
            clean_style = handwriting_style.strip()
            if clean_style not in spec.allowed_handwriting_styles:
                raise ProfileValidationError(
                    f"Invalid handwriting_style {clean_style!r} for profile '{spec.profile_id}'. "
                    f"Allowed styles: {list(spec.allowed_handwriting_styles)}. "
                    "Note: Ottoman Rik'a ('ottoman_rika') and Arabic Ruq'ah ('ar_ruqah') are kept strictly separate."
                )
        return spec

    def check_general_training_eligibility(
        self,
        profile_id: str,
        *,
        allow_aliases: bool = True,
    ) -> tuple[bool, str | None]:
        """Return ``(eligible, block_reason)`` for general model training under ``profile_id``."""
        spec = self.get(profile_id, allow_aliases=allow_aliases)
        return spec.eligible_for_general_training, spec.training_block_reason
