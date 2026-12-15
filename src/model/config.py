"""Versioned CRNN architecture configuration bound to a MIRAS OCR profile and charset."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from src.datasets.exceptions import ProfileValidationError
from src.datasets.profiles import ProfileRegistry
from src.model.charset import CTC_BLANK_INDEX, CharacterSet
from src.model.exceptions import (
    ModelConfigError,
    ProfileMismatchError,
    ProfileNotTrainableError,
)

MODEL_CONFIG_SCHEMA_VERSION: str = "p05_crnn_model_config_v1"
ARCHITECTURE_NAME: str = "crnn_bilstm_ctc"
SUPPORTED_ARCHITECTURE_NAMES: tuple[str, ...] = ("crnn_bilstm_ctc", "crnn_res_bilstm_ctc_v2")
SUPPORTED_CONTRAST_MODES: tuple[str, ...] = ("none", "percentile_polarity_v1")
SUPPORTED_DECODER_MODES: tuple[str, ...] = ("greedy", "beam_search")

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = _REPO_ROOT / "configs" / "models"


def _require_int(val: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ModelConfigError(f"Config '{name}' must be an int; got {val!r}.")
    if minimum is not None and val < minimum:
        raise ModelConfigError(f"Config '{name}' must be >= {minimum}; got {val}.")
    return val


@dataclass(frozen=True)
class CRNNModelConfig:
    """Immutable architecture configuration for a profile-aware CRNN + BiLSTM + CTC model."""

    model_version: str
    architecture_name: str
    profile_id: str
    reading_direction: str
    charset_policy_id: str
    charset_version: str
    num_classes: int
    blank_index: int = CTC_BLANK_INDEX
    in_channels: int = 1
    input_height: int = 64
    min_image_width: int = 16
    max_image_width: int | None = 2048
    cnn_channels: tuple[int, int, int, int] = (64, 128, 256, 512)
    lstm_hidden_size: int = 256
    lstm_layers: int = 2
    lstm_dropout: float = 0.1
    init_seed: int = 42
    contrast_normalization: str = "none"
    decoder_mode: str = "greedy"

    def __post_init__(self) -> None:
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise ModelConfigError("model_version must be a non-empty string.")
        if self.architecture_name not in SUPPORTED_ARCHITECTURE_NAMES:
            raise ModelConfigError(
                f"Unsupported architecture_name {self.architecture_name!r}; "
                f"expected one of {SUPPORTED_ARCHITECTURE_NAMES!r}."
            )
        if self.contrast_normalization not in SUPPORTED_CONTRAST_MODES:
            raise ModelConfigError(
                f"Unsupported contrast_normalization {self.contrast_normalization!r}; "
                f"expected one of {SUPPORTED_CONTRAST_MODES!r}."
            )
        if self.decoder_mode not in SUPPORTED_DECODER_MODES:
            raise ModelConfigError(
                f"Unsupported decoder_mode {self.decoder_mode!r}; "
                f"expected one of {SUPPORTED_DECODER_MODES!r}."
            )
        if self.reading_direction not in ("ltr", "rtl"):
            raise ModelConfigError(
                f"reading_direction must be 'ltr' or 'rtl'; got {self.reading_direction!r}."
            )
        if not isinstance(self.charset_policy_id, str) or not self.charset_policy_id.strip():
            raise ModelConfigError("charset_policy_id must be a non-empty string.")
        if not isinstance(self.charset_version, str) or not self.charset_version.strip():
            raise ModelConfigError("charset_version must be a non-empty string.")

        _require_int(self.num_classes, "num_classes", minimum=2)
        if self.blank_index != CTC_BLANK_INDEX:
            raise ModelConfigError(
                f"blank_index must be {CTC_BLANK_INDEX}; got {self.blank_index!r}."
            )
        if self.in_channels not in (1, 3):
            raise ModelConfigError(f"in_channels must be 1 or 3; got {self.in_channels!r}.")

        _require_int(self.input_height, "input_height", minimum=16)
        if self.input_height % 16 != 0:
            raise ModelConfigError(
                f"input_height must be divisible by 16 for 4 vertical downsamples; got {self.input_height}."
            )

        _require_int(self.min_image_width, "min_image_width", minimum=16)
        if self.max_image_width is not None:
            _require_int(self.max_image_width, "max_image_width", minimum=self.min_image_width)

        if not isinstance(self.cnn_channels, tuple):
            object.__setattr__(self, "cnn_channels", tuple(self.cnn_channels))
        if len(self.cnn_channels) != 4:
            raise ModelConfigError(
                f"cnn_channels must contain exactly 4 stage channel counts; got {self.cnn_channels!r}."
            )
        for idx, ch in enumerate(self.cnn_channels):
            _require_int(ch, f"cnn_channels[{idx}]", minimum=1)

        _require_int(self.lstm_hidden_size, "lstm_hidden_size", minimum=16)
        _require_int(self.lstm_layers, "lstm_layers", minimum=1)
        if (
            isinstance(self.lstm_dropout, bool)
            or not isinstance(self.lstm_dropout, (int, float))
            or not (0.0 <= float(self.lstm_dropout) < 1.0)
        ):
            raise ModelConfigError(
                f"lstm_dropout must be in [0.0, 1.0); got {self.lstm_dropout!r}."
            )
        _require_int(self.init_seed, "init_seed", minimum=0)

    def validate_against_registry(self, registry: ProfileRegistry | None = None) -> None:
        """Verify profile eligibility and reading direction against ``project_profiles.yaml``."""
        reg = registry if registry is not None else ProfileRegistry.from_yaml_file()
        try:
            spec = reg.get(self.profile_id, allow_aliases=False)
        except ProfileValidationError as exc:
            raise ProfileMismatchError(str(exc)) from exc

        eligible, reason = reg.check_general_training_eligibility(
            spec.profile_id, allow_aliases=False
        )
        if not eligible:
            raise ProfileNotTrainableError(
                reason or f"Profile '{spec.profile_id}' is blocked from general model training."
            )
        if self.reading_direction != spec.reading_direction:
            raise ProfileMismatchError(
                f"Config reading_direction={self.reading_direction!r} does not match profile "
                f"'{spec.profile_id}' reading_direction={spec.reading_direction!r}."
            )
        if self.charset_policy_id != spec.charset_policy_id:
            raise ProfileMismatchError(
                f"Config charset_policy_id={self.charset_policy_id!r} does not match profile "
                f"'{spec.profile_id}' charset_policy_id={spec.charset_policy_id!r}."
            )

    def validate_against_charset(self, charset: CharacterSet) -> None:
        """Verify that this model config matches ``charset`` in profile, version, and class count."""
        if self.profile_id != charset.profile_id:
            raise ProfileMismatchError(
                f"Model profile '{self.profile_id}' does not match charset profile '{charset.profile_id}'."
            )
        if self.reading_direction != charset.reading_direction:
            raise ProfileMismatchError(
                f"Model direction '{self.reading_direction}' does not match charset direction "
                f"'{charset.reading_direction}'."
            )
        if self.charset_policy_id != charset.charset_policy_id:
            raise ModelConfigError(
                f"Model charset_policy_id '{self.charset_policy_id}' does not match "
                f"'{charset.charset_policy_id}'."
            )
        if self.charset_version != charset.charset_version:
            raise ModelConfigError(
                f"Model charset_version '{self.charset_version}' does not match "
                f"'{charset.charset_version}'."
            )
        if self.num_classes != charset.num_classes:
            raise ModelConfigError(
                f"Model num_classes={self.num_classes} does not match charset.num_classes={charset.num_classes}."
            )
        if self.blank_index != charset.blank_index:
            raise ModelConfigError(
                f"Model blank_index={self.blank_index} does not match charset.blank_index={charset.blank_index}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this bound CRNN configuration to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "schema_version": MODEL_CONFIG_SCHEMA_VERSION,
            "model_version": self.model_version,
            "architecture_name": self.architecture_name,
            "profile_id": self.profile_id,
            "reading_direction": self.reading_direction,
            "charset_policy_id": self.charset_policy_id,
            "charset_version": self.charset_version,
            "num_classes": self.num_classes,
            "blank_index": self.blank_index,
            "in_channels": self.in_channels,
            "input_height": self.input_height,
            "min_image_width": self.min_image_width,
            "max_image_width": self.max_image_width,
            "cnn_channels": list(self.cnn_channels),
            "lstm_hidden_size": self.lstm_hidden_size,
            "lstm_layers": self.lstm_layers,
            "lstm_dropout": float(self.lstm_dropout),
            "init_seed": self.init_seed,
        }
        if self.contrast_normalization != "none":
            out["contrast_normalization"] = self.contrast_normalization
        if self.decoder_mode != "greedy":
            out["decoder_mode"] = self.decoder_mode
        return out

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        registry: ProfileRegistry | None = None,
    ) -> CRNNModelConfig:
        """Reconstruct and validate a bound ``CRNNModelConfig`` from a dictionary."""
        if not isinstance(payload, dict):
            raise ModelConfigError("CRNN model config payload must be a dictionary.")
        schema_ver = payload.get("schema_version")
        if schema_ver != MODEL_CONFIG_SCHEMA_VERSION:
            raise ModelConfigError(
                f"Expected schema_version={MODEL_CONFIG_SCHEMA_VERSION!r}; got {schema_ver!r}."
            )
        required = (
            "model_version",
            "architecture_name",
            "profile_id",
            "reading_direction",
            "charset_policy_id",
            "charset_version",
            "num_classes",
            "blank_index",
            "in_channels",
            "input_height",
            "min_image_width",
            "max_image_width",
            "cnn_channels",
            "lstm_hidden_size",
            "lstm_layers",
            "lstm_dropout",
            "init_seed",
        )
        for key in required:
            if key not in payload:
                raise ModelConfigError(f"CRNN model config missing required key '{key}'.")

        cfg = cls(
            model_version=str(payload["model_version"]),
            architecture_name=str(payload["architecture_name"]),
            profile_id=str(payload["profile_id"]),
            reading_direction=str(payload["reading_direction"]),
            charset_policy_id=str(payload["charset_policy_id"]),
            charset_version=str(payload["charset_version"]),
            num_classes=payload["num_classes"],
            blank_index=payload["blank_index"],
            in_channels=payload["in_channels"],
            input_height=payload["input_height"],
            min_image_width=payload["min_image_width"],
            max_image_width=payload["max_image_width"],
            cnn_channels=tuple(payload["cnn_channels"]),
            lstm_hidden_size=payload["lstm_hidden_size"],
            lstm_layers=payload["lstm_layers"],
            lstm_dropout=float(payload["lstm_dropout"]),
            init_seed=payload["init_seed"],
            contrast_normalization=str(payload.get("contrast_normalization", "none")),
            decoder_mode=str(payload.get("decoder_mode", "greedy")),
        )
        cfg.validate_against_registry(registry=registry)
        return cfg

    @classmethod
    def from_template_and_charset(
        cls,
        template_path: str | Path,
        charset: CharacterSet,
        *,
        init_seed: int | None = None,
        in_channels: int | None = None,
        registry: ProfileRegistry | None = None,
    ) -> CRNNModelConfig:
        """Bind an architecture template JSON (e.g. ``crnn_base_v1.json``) to a ``CharacterSet``."""
        resolved = Path(template_path)
        if not resolved.exists():
            raise ModelConfigError(f"Model architecture template not found: '{resolved}'.")
        try:
            template = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelConfigError(
                f"Failed to read model template '{resolved}': {exc}"
            ) from exc

        if not isinstance(template, dict):
            raise ModelConfigError(f"Model template '{resolved}' must be a JSON object.")
        if template.get("schema_version") != MODEL_CONFIG_SCHEMA_VERSION:
            raise ModelConfigError(
                f"Template '{resolved}' must use schema_version={MODEL_CONFIG_SCHEMA_VERSION!r}; "
                f"got {template.get('schema_version')!r}."
            )

        required_template_keys = (
            "model_version",
            "architecture_name",
            "in_channels",
            "input_height",
            "min_image_width",
            "max_image_width",
            "cnn_channels",
            "lstm_hidden_size",
            "lstm_layers",
            "lstm_dropout",
            "blank_index",
            "init_seed",
        )
        for key in required_template_keys:
            if key not in template:
                raise ModelConfigError(f"Model template '{resolved}' missing required key '{key}'.")

        cfg = cls(
            model_version=str(template["model_version"]),
            architecture_name=str(template["architecture_name"]),
            profile_id=charset.profile_id,
            reading_direction=charset.reading_direction,
            charset_policy_id=charset.charset_policy_id,
            charset_version=charset.charset_version,
            num_classes=charset.num_classes,
            blank_index=template["blank_index"],
            in_channels=in_channels if in_channels is not None else template["in_channels"],
            input_height=template["input_height"],
            min_image_width=template["min_image_width"],
            max_image_width=template["max_image_width"],
            cnn_channels=tuple(template["cnn_channels"]),
            lstm_hidden_size=template["lstm_hidden_size"],
            lstm_layers=template["lstm_layers"],
            lstm_dropout=float(template["lstm_dropout"]),
            init_seed=init_seed if init_seed is not None else template["init_seed"],
            contrast_normalization=str(template.get("contrast_normalization", "none")),
            decoder_mode=str(template.get("decoder_mode", "greedy")),
        )
        cfg.validate_against_registry(registry=registry)
        cfg.validate_against_charset(charset)
        return cfg
