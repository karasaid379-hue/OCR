"""Validated, schema-checked training configuration for MIRAS OCR Phase P06."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Literal

from src.datasets.exceptions import ProfileValidationError
from src.datasets.profiles import ProfileRegistry
from src.training.exceptions import TrainingConfigError

TRAINING_CONFIG_SCHEMA_VERSION: str = "p06_training_config_v1"
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAINING_CONFIGS_DIR = _REPO_ROOT / "configs" / "training"


def _require_pos_int(val: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
        raise TrainingConfigError(f"TrainingConfig.{name} must be an integer >= {minimum}; got {val!r}.")
    return val


def _require_finite_float(
    val: Any,
    name: str,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TrainingConfigError(f"TrainingConfig.{name} must be a number; got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise TrainingConfigError(f"TrainingConfig.{name} must be finite; got {val!r}.")
    if strictly_positive and fval <= 0.0:
        raise TrainingConfigError(f"TrainingConfig.{name} must be > 0; got {val!r}.")
    if minimum is not None and fval < minimum:
        raise TrainingConfigError(f"TrainingConfig.{name} must be >= {minimum}; got {val!r}.")
    return fval


@dataclass(frozen=True)
class TrainingConfig:
    """Immutable Phase P06 training configuration enforcing validation-only model selection."""

    run_name: str
    profile_id: str
    model_template_path: str
    preprocessing_recipe: str = "no_preprocessing"
    use_augmentation: bool = True
    augmentation_policy_id: str | None = "ltr_printed_conservative_v1"
    batch_size: int = 16
    eval_batch_size: int = 16
    epochs: int = 85
    optimizer: Literal["adamw", "adam", "rmsprop"] = "adamw"
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    lr_scheduler: Literal["reduce_on_plateau", "cosine", "cosine_warmup", "none"] = "reduce_on_plateau"
    scheduler_factor: float = 0.5
    scheduler_patience: int = 8
    min_learning_rate: float = 1e-5
    grad_clip_max_norm: float | None = 5.0
    use_amp: bool = False
    selection_metric: Literal["val_cer", "val_loss"] = "val_cer"
    early_stopping_patience: int = 25
    early_stopping_min_delta: float = 0.0001
    early_stopping_warmup_epochs: int = 20
    disallow_width_clamping: bool = True
    num_workers: int = 0
    random_seed: int = 42
    charset_path: str | None = None
    warmup_epochs: int = 0
    use_width_bucketing: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.run_name, str) or not self.run_name.strip():
            raise TrainingConfigError("TrainingConfig.run_name must be a non-empty string.")
        if not isinstance(self.profile_id, str) or not self.profile_id.strip():
            raise TrainingConfigError("TrainingConfig.profile_id must be a non-empty string.")
        if not isinstance(self.model_template_path, str) or not self.model_template_path.strip():
            raise TrainingConfigError("TrainingConfig.model_template_path must be a non-empty string.")
        if not isinstance(self.preprocessing_recipe, str) or not self.preprocessing_recipe.strip():
            raise TrainingConfigError("TrainingConfig.preprocessing_recipe must be a non-empty string.")
        if not isinstance(self.use_augmentation, bool):
            raise TrainingConfigError("TrainingConfig.use_augmentation must be a bool.")
        if self.use_augmentation and (
            not isinstance(self.augmentation_policy_id, str) or not self.augmentation_policy_id.strip()
        ):
            raise TrainingConfigError(
                "TrainingConfig.augmentation_policy_id is required when use_augmentation=True."
            )

        _require_pos_int(self.batch_size, "batch_size", minimum=1)
        _require_pos_int(self.eval_batch_size, "eval_batch_size", minimum=1)
        _require_pos_int(self.epochs, "epochs", minimum=1)

        if self.optimizer not in ("adamw", "adam", "rmsprop"):
            raise TrainingConfigError(
                f"Unsupported optimizer {self.optimizer!r}; expected 'adamw', 'adam', or 'rmsprop'."
            )
        _require_finite_float(self.learning_rate, "learning_rate", strictly_positive=True)
        _require_finite_float(self.weight_decay, "weight_decay", minimum=0.0)

        if self.lr_scheduler not in ("reduce_on_plateau", "cosine", "cosine_warmup", "none"):
            raise TrainingConfigError(
                f"Unsupported lr_scheduler {self.lr_scheduler!r}; "
                "expected 'reduce_on_plateau', 'cosine', 'cosine_warmup', or 'none'."
            )
        _require_pos_int(self.warmup_epochs, "warmup_epochs", minimum=0)
        if not isinstance(self.use_width_bucketing, bool):
            raise TrainingConfigError("TrainingConfig.use_width_bucketing must be a bool.")
        if self.charset_path is not None and (
            not isinstance(self.charset_path, str) or not self.charset_path.strip()
        ):
            raise TrainingConfigError("TrainingConfig.charset_path must be None or a non-empty string.")
        factor = _require_finite_float(self.scheduler_factor, "scheduler_factor", strictly_positive=True)
        if factor >= 1.0:
            raise TrainingConfigError(f"TrainingConfig.scheduler_factor must be < 1.0; got {factor}.")
        _require_pos_int(self.scheduler_patience, "scheduler_patience", minimum=1)
        _require_finite_float(self.min_learning_rate, "min_learning_rate", minimum=0.0)

        if self.grad_clip_max_norm is not None:
            _require_finite_float(
                self.grad_clip_max_norm, "grad_clip_max_norm", strictly_positive=True
            )
        if not isinstance(self.use_amp, bool):
            raise TrainingConfigError("TrainingConfig.use_amp must be a bool.")

        # Explicitly reject test metrics so test data can never steer checkpoint selection.
        if "test" in str(self.selection_metric).lower():
            raise TrainingConfigError(
                f"Checkpoint selection or early stopping on test metrics ({self.selection_metric!r}) "
                "is strictly forbidden; use 'val_cer' or 'val_loss'."
            )
        if self.selection_metric not in ("val_cer", "val_loss"):
            raise TrainingConfigError(
                f"selection_metric must be 'val_cer' or 'val_loss'; got {self.selection_metric!r}."
            )

        _require_pos_int(self.early_stopping_patience, "early_stopping_patience", minimum=1)
        _require_finite_float(self.early_stopping_min_delta, "early_stopping_min_delta", minimum=0.0)
        _require_pos_int(self.early_stopping_warmup_epochs, "early_stopping_warmup_epochs", minimum=0)
        if not isinstance(self.disallow_width_clamping, bool):
            raise TrainingConfigError("TrainingConfig.disallow_width_clamping must be a bool.")
        _require_pos_int(self.num_workers, "num_workers", minimum=0)
        _require_pos_int(self.random_seed, "random_seed", minimum=0)

    def validate_against_registry(self, registry: ProfileRegistry | None = None) -> None:
        """Verify profile eligibility against ``project_profiles.yaml``."""
        reg = registry or ProfileRegistry.from_yaml_file()
        try:
            spec = reg.get(self.profile_id, allow_aliases=False)
        except ProfileValidationError as exc:
            raise TrainingConfigError(str(exc)) from exc
        eligible, reason = reg.check_general_training_eligibility(spec.profile_id, allow_aliases=False)
        if not eligible:
            raise TrainingConfigError(reason or f"Profile '{spec.profile_id}' is not trainable.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize training configuration to a schema-compliant JSON dictionary."""
        return {
            "schema_version": TRAINING_CONFIG_SCHEMA_VERSION,
            "run_name": self.run_name,
            "profile_id": self.profile_id,
            "model_template_path": self.model_template_path,
            "preprocessing_recipe": self.preprocessing_recipe,
            "use_augmentation": self.use_augmentation,
            "augmentation_policy_id": self.augmentation_policy_id,
            "batch_size": self.batch_size,
            "eval_batch_size": self.eval_batch_size,
            "epochs": self.epochs,
            "optimizer": self.optimizer,
            "learning_rate": float(self.learning_rate),
            "weight_decay": float(self.weight_decay),
            "lr_scheduler": self.lr_scheduler,
            "scheduler_factor": float(self.scheduler_factor),
            "scheduler_patience": self.scheduler_patience,
            "min_learning_rate": float(self.min_learning_rate),
            "grad_clip_max_norm": (
                float(self.grad_clip_max_norm) if self.grad_clip_max_norm is not None else None
            ),
            "use_amp": self.use_amp,
            "selection_metric": self.selection_metric,
            "early_stopping_patience": self.early_stopping_patience,
            "early_stopping_min_delta": float(self.early_stopping_min_delta),
            "early_stopping_warmup_epochs": self.early_stopping_warmup_epochs,
            "disallow_width_clamping": self.disallow_width_clamping,
            "num_workers": self.num_workers,
            "random_seed": self.random_seed,
            **(
                {"charset_path": self.charset_path}
                if self.charset_path is not None
                else {}
            ),
            **({"warmup_epochs": self.warmup_epochs} if self.warmup_epochs > 0 else {}),
            **({"use_width_bucketing": True} if self.use_width_bucketing else {}),
        }

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        registry: ProfileRegistry | None = None,
    ) -> TrainingConfig:
        """Load and validate a ``TrainingConfig`` from a parsed JSON dictionary."""
        if not isinstance(payload, dict):
            raise TrainingConfigError("Training config payload must be a JSON object.")
        schema_ver = payload.get("schema_version")
        if schema_ver != TRAINING_CONFIG_SCHEMA_VERSION:
            raise TrainingConfigError(
                f"Expected schema_version={TRAINING_CONFIG_SCHEMA_VERSION!r}; got {schema_ver!r}."
            )
        required = (
            "run_name",
            "profile_id",
            "model_template_path",
            "preprocessing_recipe",
            "use_augmentation",
            "augmentation_policy_id",
            "batch_size",
            "eval_batch_size",
            "epochs",
            "optimizer",
            "learning_rate",
            "weight_decay",
            "lr_scheduler",
            "scheduler_factor",
            "scheduler_patience",
            "min_learning_rate",
            "grad_clip_max_norm",
            "use_amp",
            "selection_metric",
            "early_stopping_patience",
            "early_stopping_min_delta",
            "early_stopping_warmup_epochs",
            "disallow_width_clamping",
            "num_workers",
            "random_seed",
        )
        for key in required:
            if key not in payload:
                raise TrainingConfigError(f"Training config missing required key '{key}'.")

        cfg = cls(
            run_name=payload["run_name"],
            profile_id=payload["profile_id"],
            model_template_path=payload["model_template_path"],
            preprocessing_recipe=payload["preprocessing_recipe"],
            use_augmentation=payload["use_augmentation"],
            augmentation_policy_id=payload["augmentation_policy_id"],
            batch_size=payload["batch_size"],
            eval_batch_size=payload["eval_batch_size"],
            epochs=payload["epochs"],
            optimizer=payload["optimizer"],
            learning_rate=payload["learning_rate"],
            weight_decay=payload["weight_decay"],
            lr_scheduler=payload["lr_scheduler"],
            scheduler_factor=payload["scheduler_factor"],
            scheduler_patience=payload["scheduler_patience"],
            min_learning_rate=payload["min_learning_rate"],
            grad_clip_max_norm=payload["grad_clip_max_norm"],
            use_amp=payload["use_amp"],
            selection_metric=payload["selection_metric"],
            early_stopping_patience=payload["early_stopping_patience"],
            early_stopping_min_delta=payload["early_stopping_min_delta"],
            early_stopping_warmup_epochs=payload["early_stopping_warmup_epochs"],
            disallow_width_clamping=payload["disallow_width_clamping"],
            num_workers=payload["num_workers"],
            random_seed=payload["random_seed"],
            charset_path=payload.get("charset_path"),
            warmup_epochs=int(payload.get("warmup_epochs", 0)),
            use_width_bucketing=bool(payload.get("use_width_bucketing", False)),
        )
        cfg.validate_against_registry(registry=registry)
        return cfg

    @classmethod
    def from_json_file(
        cls,
        path: str | Path,
        *,
        registry: ProfileRegistry | None = None,
    ) -> TrainingConfig:
        """Load and validate a ``TrainingConfig`` from a JSON file on disk."""
        resolved = Path(path)
        if not resolved.exists():
            raise TrainingConfigError(f"Training config file not found: '{resolved}'.")
        try:
            payload = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TrainingConfigError(
                f"Failed to read training config '{resolved}': {exc}"
            ) from exc
        return cls.from_dict(payload, registry=registry)
