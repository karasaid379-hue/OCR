"""Profile, checkpoint, preprocessing recipe, and layout discovery for Phase P13."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import threading
from typing import Any

import torch

from src.api.exceptions import (
    ApiCheckpointMismatchError,
    ApiCheckpointUnavailableError,
    ApiNotFoundError,
    ApiProfileLockedError,
    ApiValidationError,
)
from src.datasets.exceptions import ProfileValidationError
from src.datasets.line_dataset import load_preprocessing_recipe
from src.datasets.profiles import ProfileRegistry, ProfileSpec
from src.image_processing.pipeline import PipelineConfig
from src.layout_analysis.models import LayoutConfig
from src.model.checkpoint import load_model_checkpoint
from src.model.exceptions import CheckpointCompatibilityError, ProfileMismatchError
from src.recognition.inference import LineRecognizer

LOGGER = logging.getLogger("miras_ocr.api.registry")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_OUTPUTS_DIR = _REPO_ROOT / "outputs"
_DEFAULT_CHECKPOINTS_DIR = _REPO_ROOT / "models" / "checkpoints"
_DEFAULT_PREPROCESSING_DIR = _REPO_ROOT / "configs" / "preprocessing"
_DEFAULT_LAYOUT_DIR = _REPO_ROOT / "configs" / "layout"


def resolve_torch_device(device_pref: str = "auto") -> str:
    """Resolve ``auto`` / ``cpu`` / ``cuda`` safely."""
    clean = (device_pref or "auto").strip().lower()
    if clean == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if clean == "cuda":
        if not torch.cuda.is_available():
            raise ApiValidationError("Requested device='cuda', but CUDA is not available on this host.")
        return "cuda"
    if clean == "cpu":
        return "cpu"
    raise ApiValidationError(f"Unsupported device preference {device_pref!r}; expected 'auto', 'cpu', or 'cuda'.")


def _classify_checkpoint_maturity(
    *,
    dataset_version: str | None,
    run_name: str | None,
    training_metadata: dict[str, Any],
    real_data_approved_override: bool | None = None,
) -> tuple[str, str]:
    """Return honest ``(maturity_badge, honesty_note)`` distinguishing synthetic validation from real models."""
    if real_data_approved_override is True:
        return (
            "real_data_approved",
            "Approved real-data checkpoint; evaluate on held-out archival pages before citing accuracy.",
        )
    explicit = str(training_metadata.get("model_maturity", "")).strip()
    if explicit == "real_data_approved" and real_data_approved_override is not False:
        return (
            "real_data_approved",
            "Approved real-data checkpoint; evaluate on held-out archival pages before citing accuracy.",
        )

    ds_lower = (dataset_version or "").lower()
    run_lower = (run_name or "").lower()
    if "realistic" in ds_lower or "v2_large" in run_lower:
        return (
            "synthetic_pipeline_validation",
            "Trained from scratch on multi-font realistic open-text corpus; not yet sign-off validated on real archival scans.",
        )
    if "synth" in ds_lower or "synth" in run_lower or not ds_lower:
        return (
            "synthetic_pipeline_validation",
            "Trained on synthetic validation data only; not validated for production accuracy on real archival manuscripts.",
        )
    return (
        "synthetic_pipeline_validation",
        "Unverified local checkpoint; treat recognition output as experimental pipeline validation until real-corpus sign-off.",
    )


@dataclass(frozen=True)
class CheckpointEntry:
    """Discovered or user-registered CRNN checkpoint descriptor (without loading full weights upfront)."""

    checkpoint_id: str
    profile_id: str
    run_name: str
    path: Path
    model_version: str
    charset_version: str
    preprocessing_recipe: str
    dataset_version: str | None
    best_val_cer: float | None
    best_val_wer: float | None
    maturity_badge: str
    honesty_note: str
    source_kind: str  # "auto_discovered" | "cli_registered" | "user_registered"

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize checkpoint descriptor without exposing raw host filesystem paths."""
        return {
            "checkpoint_id": self.checkpoint_id,
            "profile_id": self.profile_id,
            "run_name": self.run_name,
            "file_name": self.path.name,
            "model_version": self.model_version,
            "charset_version": self.charset_version,
            "preprocessing_recipe": self.preprocessing_recipe,
            "dataset_version": self.dataset_version,
            "best_val_cer": round(self.best_val_cer, 6) if self.best_val_cer is not None else None,
            "best_val_wer": round(self.best_val_wer, 6) if self.best_val_wer is not None else None,
            "maturity_badge": self.maturity_badge,
            "honesty_note": self.honesty_note,
            "source_kind": self.source_kind,
        }


def _make_unique_checkpoint_id(base_id: str, existing: dict[str, CheckpointEntry]) -> str:
    if base_id not in existing:
        return base_id
    idx = 2
    while f"{base_id}_{idx}" in existing:
        idx += 1
    return f"{base_id}_{idx}"


def _entry_from_run_metadata(
    ckpt_path: Path,
    meta_path: Path,
    *,
    profile_registry: ProfileRegistry,
    existing: dict[str, CheckpointEntry],
    source_kind: str,
) -> CheckpointEntry | None:
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("Skipping unreadable run_metadata.json at '%s': %s", meta_path, exc)
        return None
    if not isinstance(meta, dict):
        return None

    mc = meta.get("model_config") or {}
    tc = meta.get("training_config") or {}
    ds = meta.get("dataset") or {}
    ch = meta.get("charset") or {}
    rs = meta.get("result_summary") or {}

    raw_profile = str(mc.get("profile_id") or tc.get("profile_id") or "").strip()
    if not raw_profile:
        return None
    try:
        canonical_pid, _ = profile_registry.resolve_profile_id(raw_profile, allow_aliases=True)
        spec = profile_registry.get(canonical_pid, allow_aliases=False)
    except ProfileValidationError:
        return None
    if not spec.eligible_for_general_training:
        return None

    run_name = str(tc.get("run_name") or ckpt_path.parent.name)
    exp_scope = ckpt_path.parent.parent.parent.name if ckpt_path.parent.parent.name == "runs" else ckpt_path.parent.name
    base_id = f"{canonical_pid}::{exp_scope}::{ckpt_path.parent.name}"
    ckpt_id = _make_unique_checkpoint_id(base_id, existing)

    ds_version = str(ds.get("dataset_version")) if ds.get("dataset_version") is not None else None
    val_cer = float(rs["best_val_cer"]) if rs.get("best_val_cer") is not None else None
    val_wer = float(rs["best_val_wer"]) if rs.get("best_val_wer") is not None else None
    badge, note = _classify_checkpoint_maturity(
        dataset_version=ds_version,
        run_name=run_name,
        training_metadata=meta,
    )
    return CheckpointEntry(
        checkpoint_id=ckpt_id,
        profile_id=canonical_pid,
        run_name=run_name,
        path=ckpt_path.resolve(),
        model_version=str(mc.get("model_version") or "crnn_base_v1.0.0"),
        charset_version=str(ch.get("charset_version") or mc.get("charset_version") or "unknown"),
        preprocessing_recipe=str(tc.get("preprocessing_recipe") or "no_preprocessing"),
        dataset_version=ds_version,
        best_val_cer=val_cer,
        best_val_wer=val_wer,
        maturity_badge=badge,
        honesty_note=note,
        source_kind=source_kind,
    )


def _entry_from_pt_header(
    ckpt_path: Path,
    *,
    profile_registry: ProfileRegistry,
    existing: dict[str, CheckpointEntry],
    expected_profile_id: str | None = None,
    source_kind: str = "user_registered",
    real_data_approved: bool | None = None,
) -> CheckpointEntry:
    """Safely inspect a ``.pt`` checkpoint using ``weights_only=True`` and strict profile validation."""
    resolved = ckpt_path.resolve()
    try:
        loaded = load_model_checkpoint(
            resolved,
            map_location="cpu",
            expected_profile_id=expected_profile_id,
            registry=profile_registry,
        )
    except ProfileMismatchError as exc:
        raise ApiCheckpointMismatchError(str(exc)) from exc
    except CheckpointCompatibilityError as exc:
        raise ApiValidationError(str(exc)) from exc

    spec = profile_registry.get(loaded.config.profile_id, allow_aliases=False)
    if not spec.eligible_for_general_training:
        raise ApiProfileLockedError(
            f"Profile '{spec.profile_id}' is locked from general recognition: {spec.training_block_reason}"
        )

    tmeta = loaded.training_metadata
    run_name = str(tmeta.get("run_name") or resolved.stem)
    ds_version = str(tmeta.get("dataset_version")) if tmeta.get("dataset_version") is not None else None
    val_cer = float(tmeta["val_cer"]) if tmeta.get("val_cer") is not None else None
    val_wer = float(tmeta["val_wer"]) if tmeta.get("val_wer") is not None else None
    badge, note = _classify_checkpoint_maturity(
        dataset_version=ds_version,
        run_name=run_name,
        training_metadata=tmeta,
        real_data_approved_override=real_data_approved,
    )
    base_id = f"{loaded.config.profile_id}::{resolved.stem}"
    ckpt_id = _make_unique_checkpoint_id(base_id, existing)
    return CheckpointEntry(
        checkpoint_id=ckpt_id,
        profile_id=loaded.config.profile_id,
        run_name=run_name,
        path=resolved,
        model_version=loaded.config.model_version,
        charset_version=loaded.charset.charset_version,
        preprocessing_recipe=str(tmeta.get("preprocessing_recipe") or "no_preprocessing"),
        dataset_version=ds_version,
        best_val_cer=val_cer,
        best_val_wer=val_wer,
        maturity_badge=badge,
        honesty_note=note,
        source_kind=source_kind,
    )


def discover_preprocessing_recipes(
    preprocessing_dir: Path = _DEFAULT_PREPROCESSING_DIR,
) -> list[dict[str, Any]]:
    """List available Phase P02 preprocessing recipes (always starting with ``no_preprocessing``)."""
    recipes: list[dict[str, Any]] = []
    seen: set[str] = set()

    candidates: list[tuple[Path, str]] = []
    if preprocessing_dir.is_dir():
        for p in sorted(preprocessing_dir.glob("*.json")):
            candidates.append((p, "page"))
        lines_dir = preprocessing_dir / "lines"
        if lines_dir.is_dir():
            for p in sorted(lines_dir.glob("*.json")):
                candidates.append((p, "line"))

    for path, scope in candidates:
        try:
            cfg = PipelineConfig.from_json_file(path)
        except Exception as exc:
            LOGGER.warning("Skipping invalid preprocessing recipe '%s': %s", path, exc)
            continue
        if cfg.recipe_name in seen:
            continue
        seen.add(cfg.recipe_name)
        recipes.append(
            {
                "recipe_name": cfg.recipe_name,
                "profile_id": cfg.profile_id,
                "scope": scope,
                "description": cfg.description,
                "enabled_steps": [s.operation for s in cfg.steps if s.enabled],
                "is_default_baseline": cfg.recipe_name == "no_preprocessing",
            }
        )

    if "no_preprocessing" not in seen:
        recipes.insert(
            0,
            {
                "recipe_name": "no_preprocessing",
                "profile_id": None,
                "scope": "page",
                "description": "Pass-through baseline (no pixel modification).",
                "enabled_steps": [],
                "is_default_baseline": True,
            },
        )
    else:
        recipes.sort(key=lambda r: (0 if r["recipe_name"] == "no_preprocessing" else 1, r["scope"], r["recipe_name"]))
    return recipes


def discover_layout_configs(layout_dir: Path = _DEFAULT_LAYOUT_DIR) -> list[dict[str, Any]]:
    """List available Phase P03 layout configurations."""
    configs: list[dict[str, Any]] = []
    if layout_dir.is_dir():
        for path in sorted(layout_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                cfg = LayoutConfig.from_dict(payload)
            except Exception as exc:
                LOGGER.warning("Skipping invalid layout config '%s': %s", path, exc)
                continue
            configs.append(
                {
                    "config_name": cfg.config_name,
                    "profile_id": cfg.profile_id,
                    "reading_direction": cfg.reading_direction.value,
                    "enable_deskew": cfg.enable_deskew,
                    "detect_paragraphs": cfg.detect_paragraphs,
                    "binarization_policy": cfg.binarization_policy,
                }
            )
    return configs


class ModelCheckpointRegistry:
    """Strict profile-isolated checkpoint registry and lazy LRU ``LineRecognizer`` cache."""

    def __init__(
        self,
        *,
        profile_registry: ProfileRegistry | None = None,
        outputs_dir: Path = _DEFAULT_OUTPUTS_DIR,
        checkpoints_dir: Path = _DEFAULT_CHECKPOINTS_DIR,
        preprocessing_dir: Path = _DEFAULT_PREPROCESSING_DIR,
        layout_dir: Path = _DEFAULT_LAYOUT_DIR,
        device: str = "auto",
        max_cached_models: int = 2,
        auto_discover: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self.profile_registry = profile_registry or ProfileRegistry.from_yaml_file()
        self.outputs_dir = Path(outputs_dir)
        self.checkpoints_dir = Path(checkpoints_dir)
        self.preprocessing_dir = Path(preprocessing_dir)
        self.layout_dir = Path(layout_dir)
        self.device = resolve_torch_device(device)
        self.max_cached_models = max(1, int(max_cached_models))

        self._checkpoints: dict[str, CheckpointEntry] = {}
        self._preferred_by_profile: dict[str, str] = {}
        self._recognizer_cache: OrderedDict[tuple[str, str], LineRecognizer] = OrderedDict()

        self._recipes = discover_preprocessing_recipes(self.preprocessing_dir)
        self._layout_configs = discover_layout_configs(self.layout_dir)

        if auto_discover:
            self.discover_local_checkpoints()

    def discover_local_checkpoints(self) -> list[CheckpointEntry]:
        """Scan ``outputs/*/runs/*/best_checkpoint.pt`` and ``models/checkpoints/*.pt`` without loading weights."""
        with self._lock:
            discovered: list[CheckpointEntry] = []
            candidates: list[Path] = []
            if self.outputs_dir.is_dir():
                candidates.extend(sorted(self.outputs_dir.glob("*/runs/*/best_checkpoint.pt")))
            if self.checkpoints_dir.is_dir():
                candidates.extend(sorted(self.checkpoints_dir.glob("*.pt")))

            existing_paths = {e.path for e in self._checkpoints.values()}
            for ckpt_path in candidates:
                resolved = ckpt_path.resolve()
                if resolved in existing_paths:
                    continue
                meta_path = resolved.parent / "run_metadata.json"
                entry: CheckpointEntry | None = None
                if meta_path.is_file():
                    entry = _entry_from_run_metadata(
                        resolved,
                        meta_path,
                        profile_registry=self.profile_registry,
                        existing=self._checkpoints,
                        source_kind="auto_discovered",
                    )
                if entry is None and not meta_path.is_file():
                    try:
                        entry = _entry_from_pt_header(
                            resolved,
                            profile_registry=self.profile_registry,
                            existing=self._checkpoints,
                            source_kind="auto_discovered",
                        )
                    except Exception as exc:
                        LOGGER.warning("Skipping incompatible checkpoint '%s': %s", resolved, exc)
                        continue
                if entry is not None:
                    self._checkpoints[entry.checkpoint_id] = entry
                    existing_paths.add(resolved)
                    discovered.append(entry)

            self._recompute_defaults()
            return discovered

    def _recompute_defaults(self) -> None:
        """Select lowest ``val_cer`` checkpoint per profile (preferring newer top-tier versions <= 0.020)."""
        by_profile: dict[str, list[CheckpointEntry]] = {}
        for entry in self._checkpoints.values():
            by_profile.setdefault(entry.profile_id, []).append(entry)

        def _version_rank(entry: CheckpointEntry) -> int:
            rn = (entry.run_name or "").lower()
            if "v2_1" in rn:
                return 0
            if "v2" in rn:
                return 1
            return 2

        def _sort_key(entry: CheckpointEntry) -> tuple[int, int, float, str]:
            if entry.best_val_cer is None:
                return (2, _version_rank(entry), float("inf"), entry.checkpoint_id)
            cer = float(entry.best_val_cer)
            if cer <= 0.020:
                return (0, _version_rank(entry), cer, entry.checkpoint_id)
            return (1, 0, cer, entry.checkpoint_id)

        for pid, items in by_profile.items():
            # Preserve an explicit CLI/API preferred checkpoint if it still exists.
            current_pref = self._preferred_by_profile.get(pid)
            if current_pref and current_pref in self._checkpoints:
                continue
            items_sorted = sorted(items, key=_sort_key)
            self._preferred_by_profile[pid] = items_sorted[0].checkpoint_id

    def register_checkpoint(
        self,
        checkpoint_path: str | Path,
        *,
        expected_profile_id: str | None = None,
        set_as_default: bool = True,
        real_data_approved: bool | None = None,
        source_kind: str = "user_registered",
    ) -> CheckpointEntry:
        """Validate and register a local ``.pt`` checkpoint for its exact profile."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise ApiNotFoundError(f"Checkpoint file not found: '{path.name}'.")

        canonical_expected: str | None = None
        if expected_profile_id is not None:
            try:
                canonical_expected, _ = self.profile_registry.resolve_profile_id(
                    expected_profile_id, allow_aliases=True
                )
            except ProfileValidationError as exc:
                raise ApiValidationError(str(exc)) from exc
            spec = self.profile_registry.get(canonical_expected, allow_aliases=False)
            if not spec.eligible_for_general_training:
                raise ApiProfileLockedError(
                    f"Profile '{spec.profile_id}' is locked: {spec.training_block_reason}"
                )

        with self._lock:
            resolved = path.resolve()
            for existing in self._checkpoints.values():
                if existing.path == resolved:
                    if canonical_expected and existing.profile_id != canonical_expected:
                        raise ApiCheckpointMismatchError(
                            f"Checkpoint '{resolved.name}' belongs to profile '{existing.profile_id}', "
                            f"not '{canonical_expected}'."
                        )
                    if set_as_default:
                        self._preferred_by_profile[existing.profile_id] = existing.checkpoint_id
                    return existing

            entry = _entry_from_pt_header(
                resolved,
                profile_registry=self.profile_registry,
                existing=self._checkpoints,
                expected_profile_id=canonical_expected,
                source_kind=source_kind,
                real_data_approved=real_data_approved,
            )
            self._checkpoints[entry.checkpoint_id] = entry
            if set_as_default or entry.profile_id not in self._preferred_by_profile:
                self._preferred_by_profile[entry.profile_id] = entry.checkpoint_id
            return entry

    def get_profile_spec(self, profile_id: str) -> ProfileSpec:
        """Resolve and validate a profile ID (or raise ``ApiValidationError``)."""
        try:
            canonical_id, _ = self.profile_registry.resolve_profile_id(profile_id, allow_aliases=True)
            return self.profile_registry.get(canonical_id, allow_aliases=False)
        except ProfileValidationError as exc:
            raise ApiValidationError(str(exc)) from exc

    def resolve_checkpoint(
        self,
        profile_id: str,
        *,
        checkpoint_id: str | None = None,
    ) -> CheckpointEntry:
        """Resolve the exact checkpoint for ``profile_id`` with zero cross-profile fallback."""
        spec = self.get_profile_spec(profile_id)
        if not spec.eligible_for_general_training:
            raise ApiProfileLockedError(
                f"Profile '{spec.profile_id}' is locked: {spec.training_block_reason}"
            )

        with self._lock:
            if checkpoint_id is not None:
                if checkpoint_id not in self._checkpoints:
                    raise ApiNotFoundError(f"Checkpoint '{checkpoint_id}' is not registered.")
                entry = self._checkpoints[checkpoint_id]
                if entry.profile_id != spec.profile_id:
                    raise ApiCheckpointMismatchError(
                        f"Checkpoint '{checkpoint_id}' belongs to profile '{entry.profile_id}', "
                        f"not '{spec.profile_id}'. Cross-profile fallback is disabled."
                    )
                return entry

            default_id = self._preferred_by_profile.get(spec.profile_id)
            if not default_id or default_id not in self._checkpoints:
                raise ApiCheckpointUnavailableError(
                    f"No CRNN checkpoint is loaded or registered for profile '{spec.profile_id}'. "
                    "Register a profile-matching checkpoint; MIRAS OCR never silently falls back to another profile."
                )
            return self._checkpoints[default_id]

    def get_recognizer(
        self,
        profile_id: str,
        *,
        checkpoint_id: str | None = None,
        preprocessing_recipe: str = "no_preprocessing",
    ) -> tuple[LineRecognizer, CheckpointEntry]:
        """Return a cached or freshly loaded ``LineRecognizer`` strictly bound to ``profile_id``."""
        entry = self.resolve_checkpoint(profile_id, checkpoint_id=checkpoint_id)
        clean_recipe = (preprocessing_recipe or "no_preprocessing").strip() or "no_preprocessing"
        # Validate preprocessing recipe name early.
        try:
            load_preprocessing_recipe(clean_recipe)
        except Exception as exc:
            raise ApiValidationError(f"Invalid preprocessing recipe {clean_recipe!r}: {exc}") from exc

        cache_key = (entry.checkpoint_id, clean_recipe)
        with self._lock:
            if cache_key in self._recognizer_cache:
                self._recognizer_cache.move_to_end(cache_key)
                return self._recognizer_cache[cache_key], entry

            recognizer = LineRecognizer.from_checkpoint(
                entry.path,
                device=self.device,
                expected_profile_id=entry.profile_id,
                preprocessing_recipe=clean_recipe,
                disallow_width_clamping=False,
                registry=self.profile_registry,
            )
            self._recognizer_cache[cache_key] = recognizer
            while len(self._recognizer_cache) > self.max_cached_models:
                _, evicted = self._recognizer_cache.popitem(last=False)
                del evicted
                if self.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return recognizer, entry

    def get_layout_config(
        self,
        profile_id: str,
        *,
        layout_config_name: str | None = None,
    ) -> LayoutConfig:
        """Load a P03 ``LayoutConfig`` matching ``profile_id`` and its reading direction."""
        spec = self.get_profile_spec(profile_id)
        if not spec.eligible_for_general_training:
            raise ApiProfileLockedError(
                f"Profile '{spec.profile_id}' is locked: {spec.training_block_reason}"
            )

        if layout_config_name:
            candidate = (self.layout_dir / f"{layout_config_name}.json").resolve()
        else:
            default_name = (
                "tr_latin_ltr_default"
                if spec.reading_direction == "ltr"
                else "arabic_ottoman_rtl_conservative"
            )
            candidate = (self.layout_dir / f"{default_name}.json").resolve()

        if not candidate.is_file():
            raise ApiNotFoundError(f"Layout configuration '{candidate.stem}' not found.")

        payload = json.loads(candidate.read_text(encoding="utf-8"))
        cfg = LayoutConfig.from_dict(payload)
        if cfg.reading_direction.value != spec.reading_direction:
            raise ApiValidationError(
                f"Layout config '{cfg.config_name}' uses reading_direction={cfg.reading_direction.value!r}, "
                f"which conflicts with profile '{spec.profile_id}' ({spec.reading_direction!r})."
            )
        from dataclasses import replace

        return replace(cfg, profile_id=spec.profile_id)

    def list_preprocessing_recipes(self) -> list[dict[str, Any]]:
        """Return discovered P02 preprocessing recipes."""
        return [dict(item) for item in self._recipes]

    def list_layout_configs(self) -> list[dict[str, Any]]:
        """Return discovered P03 layout configurations."""
        return [dict(item) for item in self._layout_configs]

    def list_profiles_payload(self) -> dict[str, Any]:
        """Return full profile availability matrix, checkpoints, recipes, and layout configs."""
        with self._lock:
            by_profile: dict[str, list[CheckpointEntry]] = {}
            for entry in self._checkpoints.values():
                by_profile.setdefault(entry.profile_id, []).append(entry)

            profiles_out: list[dict[str, Any]] = []
            for spec in self.profile_registry.list_profiles():
                ckpts = sorted(
                    by_profile.get(spec.profile_id, []),
                    key=lambda e: (
                        0 if e.best_val_cer is not None else 1,
                        e.best_val_cer if e.best_val_cer is not None else float("inf"),
                        e.checkpoint_id,
                    ),
                )
                default_id = self._preferred_by_profile.get(spec.profile_id)
                if not spec.eligible_for_general_training:
                    availability = "locked_specialist_future"
                    status_badge = "locked_specialist_future"
                    honesty_note = spec.training_block_reason or "Locked future specialist profile."
                elif ckpts:
                    availability = "ready_for_inference"
                    default_entry = self._checkpoints.get(default_id or ckpts[0].checkpoint_id, ckpts[0])
                    status_badge = default_entry.maturity_badge
                    honesty_note = default_entry.honesty_note
                else:
                    availability = "no_checkpoint_available"
                    status_badge = "no_checkpoint_available"
                    honesty_note = (
                        f"No checkpoint loaded for '{spec.profile_id}'. "
                        "Cross-profile fallback is strictly disabled."
                    )

                row = spec.to_dict()
                row.update(
                    {
                        "availability_status": availability,
                        "status_badge": status_badge,
                        "honesty_note": honesty_note,
                        "default_checkpoint_id": default_id if ckpts else None,
                        "checkpoints": [c.to_public_dict() for c in ckpts],
                    }
                )
                profiles_out.append(row)

            return {
                "schema_version": "p13_profiles_registry_v1",
                "device": self.device,
                "profiles": profiles_out,
                "preprocessing_recipes": self.list_preprocessing_recipes(),
                "layout_configs": self.list_layout_configs(),
            }
