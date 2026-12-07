"""Structured exception hierarchy for MIRAS OCR Phase P05 recognition models."""

from __future__ import annotations


class ModelError(Exception):
    """Base exception for character sets, model config, CRNN forward pass, CTC, and checkpoints."""


class CharsetValidationError(ModelError):
    """Raised when a profile character vocabulary or index mapping is invalid."""


class UnknownCharacterError(CharsetValidationError):
    """Raised when an input text contains a Unicode character absent from the profile charset."""

    def __init__(
        self,
        *,
        character: str,
        position: int,
        profile_id: str,
        charset_policy_id: str,
        unicode_name: str = "UNKNOWN",
    ) -> None:
        self.character = character
        self.code_point_hex = f"U+{ord(character):04X}"
        self.position = position
        self.profile_id = profile_id
        self.charset_policy_id = charset_policy_id
        self.unicode_name = unicode_name
        super().__init__(
            f"Unknown character {character!r} ({self.code_point_hex}, {unicode_name}) at position "
            f"{position} for profile '{profile_id}' (charset '{charset_policy_id}'). "
            "Unknown characters are never silently mapped or dropped."
        )


class SpecialTokenInTargetError(CharsetValidationError):
    """Raised when P04 diplomatic special tokens (e.g., [[ILLEGIBLE]]) appear in CTC targets."""


class ProfileMismatchError(ModelError):
    """Raised when a profile ID or reading direction disagrees across model, charset, batch, or checkpoint."""


class ProfileNotTrainableError(ModelError):
    """Raised when a specialist-locked profile (such as quran_mushaf_future) is passed to general modeling."""


class ModelConfigError(ModelError):
    """Raised when CRNN architecture parameters or config JSON files fail validation."""


class LinePreprocessingError(ModelError):
    """Raised when a line image cannot be normalized safely without distortion or invalid values."""


class CTCLengthError(ModelError):
    """Raised when CTC target indices or lengths violate T_i >= L_i + R_i or blank constraints."""


class CheckpointCompatibilityError(ModelError):
    """Raised when a model checkpoint fails format, weights_only, charset, or architecture checks."""
