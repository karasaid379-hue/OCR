"""Safe, atomic, versioned checkpoint save/load for MIRAS OCR CRNN models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

import torch

from src.datasets.profiles import ProfileRegistry
from src.model.charset import CharacterSet
from src.model.config import CRNNModelConfig
from src.model.crnn import CRNNRecognizer
from src.model.exceptions import CheckpointCompatibilityError, ProfileMismatchError

CHECKPOINT_FORMAT_VERSION: str = "p05_crnn_checkpoint_v1"


@dataclass(frozen=True)
class LoadedCheckpoint:
    """Reconstructed model, bound charset, config, and metadata loaded from a checkpoint."""

    model: CRNNRecognizer
    charset: CharacterSet
    config: CRNNModelConfig
    checkpoint_format_version: str
    created_at_utc: str
    parameter_counts: dict[str, int]
    training_metadata: dict[str, Any]
    optimizer_state_dict: dict[str, Any] | None


def _validate_json_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Ensure checkpoint metadata uses only JSON-safe primitive types."""
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise CheckpointCompatibilityError(
            f"training_metadata must be a dict or None; got {type(metadata).__name__}."
        )
    try:
        json.dumps(metadata, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise CheckpointCompatibilityError(
            f"training_metadata must be strictly JSON-serializable: {exc}"
        ) from exc
    return dict(metadata)


def save_model_checkpoint(
    path: str | Path,
    *,
    model: CRNNRecognizer,
    charset: CharacterSet,
    optimizer: torch.optim.Optimizer | None = None,
    training_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a versioned CRNN checkpoint atomically with full config and charset provenance."""
    model.config.validate_against_charset(charset)
    safe_meta = _validate_json_metadata(training_metadata)

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    cpu_state_dict = {
        key: tensor.detach().cpu() for key, tensor in model.state_dict().items()
    }

    payload: dict[str, Any] = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": model.config.model_version,
        "profile_id": model.config.profile_id,
        "reading_direction": model.config.reading_direction,
        "pretrained_ocr_weights_used": False,
        "model_config": model.config.to_dict(),
        "charset_manifest": charset.to_dict(),
        "charset_sha256": charset.charset_sha256,
        "parameter_counts": model.count_parameters(),
        "training_metadata": safe_meta,
        "model_state_dict": cpu_state_dict,
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
    }

    tmp_path = resolved.with_suffix(resolved.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, resolved)
    return resolved


def load_model_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    expected_profile_id: str | None = None,
    expected_charset: CharacterSet | None = None,
    registry: ProfileRegistry | None = None,
) -> LoadedCheckpoint:
    """Safely load a versioned CRNN checkpoint using ``weights_only=True`` and strict checks."""
    resolved = Path(path)
    if not resolved.exists():
        raise CheckpointCompatibilityError(f"Checkpoint file not found: '{resolved}'.")

    try:
        payload = torch.load(resolved, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise CheckpointCompatibilityError(
            f"Failed to safely load checkpoint '{resolved}' with weights_only=True: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise CheckpointCompatibilityError(
            f"Checkpoint '{resolved}' did not deserialize to a dictionary."
        )

    fmt_ver = payload.get("checkpoint_format_version")
    if fmt_ver != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointCompatibilityError(
            f"Incompatible checkpoint_format_version={fmt_ver!r}; "
            f"expected {CHECKPOINT_FORMAT_VERSION!r}."
        )

    if payload.get("pretrained_ocr_weights_used") is not False:
        raise CheckpointCompatibilityError(
            "Checkpoint must explicitly declare pretrained_ocr_weights_used=False."
        )

    try:
        charset = CharacterSet.from_dict(payload["charset_manifest"], registry=registry)
    except KeyError as exc:
        raise CheckpointCompatibilityError(f"Checkpoint missing key {exc}.") from exc

    expected_sha = payload.get("charset_sha256")
    if expected_sha != charset.charset_sha256:
        raise CheckpointCompatibilityError(
            f"Checkpoint charset SHA-256 mismatch: stored {expected_sha!r} != computed "
            f"{charset.charset_sha256!r}."
        )

    config = CRNNModelConfig.from_dict(payload["model_config"], registry=registry)
    config.validate_against_charset(charset)

    if expected_profile_id is not None and config.profile_id != expected_profile_id:
        raise ProfileMismatchError(
            f"Checkpoint profile '{config.profile_id}' does not match expected profile "
            f"{expected_profile_id!r}."
        )

    if expected_charset is not None:
        if expected_charset.profile_id != charset.profile_id:
            raise ProfileMismatchError(
                f"Checkpoint charset profile '{charset.profile_id}' conflicts with expected "
                f"'{expected_charset.profile_id}'."
            )
        if (
            expected_charset.charset_policy_id != charset.charset_policy_id
            or expected_charset.charset_version != charset.charset_version
            or expected_charset.charset_sha256 != charset.charset_sha256
        ):
            raise CheckpointCompatibilityError(
                f"Checkpoint charset ({charset.charset_policy_id} / {charset.charset_version} / "
                f"{charset.charset_sha256[:12]}) is incompatible with expected charset "
                f"({expected_charset.charset_policy_id} / {expected_charset.charset_version} / "
                f"{expected_charset.charset_sha256[:12]})."
            )

    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise CheckpointCompatibilityError("Checkpoint missing valid 'model_state_dict'.")

    model = CRNNRecognizer(config, registry=registry).to(map_location)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise CheckpointCompatibilityError(
            f"Checkpoint weights do not match CRNN architecture: {exc}"
        ) from exc

    return LoadedCheckpoint(
        model=model,
        charset=charset,
        config=config,
        checkpoint_format_version=fmt_ver,
        created_at_utc=str(payload.get("created_at_utc", "")),
        parameter_counts=dict(payload.get("parameter_counts", model.count_parameters())),
        training_metadata=dict(payload.get("training_metadata", {})),
        optimizer_state_dict=payload.get("optimizer_state_dict"),
    )
