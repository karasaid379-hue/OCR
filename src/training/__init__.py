"""Public API for MIRAS OCR Phase P06 training."""

from __future__ import annotations

from src.training.config import (
    DEFAULT_TRAINING_CONFIGS_DIR,
    TRAINING_CONFIG_SCHEMA_VERSION,
    TrainingConfig,
)
from src.training.exceptions import (
    DatasetValidationFailureError,
    TrainingConfigError,
    TrainingError,
    TrainingOutOfMemoryError,
)
from src.training.htr_diagnostics import (
    analyze_htr_training_run,
    render_htr_training_diagnostics_markdown,
)
from src.training.reproducibility import collect_environment_provenance, seed_everything
from src.training.trainer import CRNNLineTrainer, EpochMetrics, TrainingRunResult

__all__ = [
    "CRNNLineTrainer",
    "DEFAULT_TRAINING_CONFIGS_DIR",
    "DatasetValidationFailureError",
    "EpochMetrics",
    "TRAINING_CONFIG_SCHEMA_VERSION",
    "TrainingConfig",
    "TrainingConfigError",
    "TrainingError",
    "TrainingOutOfMemoryError",
    "TrainingRunResult",
    "analyze_htr_training_run",
    "collect_environment_provenance",
    "render_htr_training_diagnostics_markdown",
    "seed_everything",
]
