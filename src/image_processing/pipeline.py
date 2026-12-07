"""Configurable preprocessing pipeline, mode-order validation, and derived-output sidecar audit."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from PIL import Image

from src.image_processing.deskew import deskew_image
from src.image_processing.exceptions import (
    InvalidImageError,
    InvalidParameterError,
    InvalidPipelineOrderError,
    OutputOverwriteError,
)
from src.image_processing.filters import gaussian_blur, median_filter
from src.image_processing.grayscale import rgb_to_grayscale
from src.image_processing.histogram import equalize_histogram
from src.image_processing.models import (
    AdaptiveMethod,
    AlphaGrayscalePolicy,
    BinaryPolarity,
    BorderMode,
    ImageMode,
    InterpolationMode,
    PreprocessingImage,
    StructuringElementShape,
    coerce_preprocessing_image,
)
from src.image_processing.morphology import closing, dilate, erode, opening
from src.image_processing.thresholding import adaptive_threshold, threshold_global, threshold_otsu
from src.ingestion.validators import compute_file_sha256, sanitize_filename

if TYPE_CHECKING:
    from src.ingestion.models import IngestedPage


@dataclass(frozen=True)
class _OperationSpec:
    accepted_inputs: frozenset[ImageMode]
    output_mode: Callable[[ImageMode], ImageMode]
    executor: Callable[[PreprocessingImage, dict[str, Any]], tuple[PreprocessingImage, dict[str, Any]]]


def _parse_enum(enum_cls: type[Any], value: Any, name: str) -> Any:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls(value)
        except ValueError as exc:
            valid = [e.value for e in enum_cls]
            raise InvalidParameterError(
                f"Invalid {name}={value!r}; expected one of {valid}."
            ) from exc
    raise InvalidParameterError(
        f"Parameter '{name}' must be {enum_cls.__name__} or str; got {value!r}."
    )


def _normalize_common_params(params: dict[str, Any]) -> dict[str, Any]:
    """Convert JSON-friendly string/list parameters into strict Phase P02 enums and tuples."""
    parsed = dict(params)
    if "border_mode" in parsed and parsed["border_mode"] is not None:
        parsed["border_mode"] = _parse_enum(BorderMode, parsed["border_mode"], "border_mode")
    if "polarity" in parsed and parsed["polarity"] is not None:
        parsed["polarity"] = _parse_enum(BinaryPolarity, parsed["polarity"], "polarity")
    if "alpha_policy" in parsed and parsed["alpha_policy"] is not None:
        parsed["alpha_policy"] = _parse_enum(
            AlphaGrayscalePolicy, parsed["alpha_policy"], "alpha_policy"
        )
    if "method" in parsed and parsed["method"] is not None:
        parsed["method"] = _parse_enum(AdaptiveMethod, parsed["method"], "method")
    if "shape" in parsed and parsed["shape"] is not None:
        parsed["shape"] = _parse_enum(StructuringElementShape, parsed["shape"], "shape")
    if "interpolation" in parsed and parsed["interpolation"] is not None:
        parsed["interpolation"] = _parse_enum(
            InterpolationMode, parsed["interpolation"], "interpolation"
        )
    if "background_rgb" in parsed and isinstance(parsed["background_rgb"], list):
        parsed["background_rgb"] = tuple(parsed["background_rgb"])
    if "fill_value" in parsed and isinstance(parsed["fill_value"], list):
        parsed["fill_value"] = tuple(parsed["fill_value"])
    if "kernel_size" in parsed and isinstance(parsed["kernel_size"], list):
        parsed["kernel_size"] = tuple(parsed["kernel_size"])
    return parsed


def _exec_with_kwargs(
    fn: Callable[..., Any],
    image: PreprocessingImage,
    params: dict[str, Any],
    allowed_keys: frozenset[str],
) -> Any:
    unknown = sorted(set(params) - allowed_keys)
    if unknown:
        raise InvalidParameterError(
            f"Unsupported parameter(s) {unknown} for operation '{fn.__name__}'."
        )
    normalized = _normalize_common_params(params)
    return fn(image, **normalized)


def _exec_rgb_to_grayscale(
    image: PreprocessingImage, params: dict[str, Any]
) -> tuple[PreprocessingImage, dict[str, Any]]:
    out = _exec_with_kwargs(
        rgb_to_grayscale, image, params, frozenset({"alpha_policy", "background_rgb"})
    )
    return out, {}


def _exec_equalize_histogram(
    image: PreprocessingImage, params: dict[str, Any]
) -> tuple[PreprocessingImage, dict[str, Any]]:
    res = _exec_with_kwargs(equalize_histogram, image, params, frozenset())
    return res.image, {
        "was_constant": res.was_constant,
        "dynamic_range_before": res.contrast_before.dynamic_range,
        "dynamic_range_after": res.contrast_after.dynamic_range,
    }


def _exec_median_filter(
    image: PreprocessingImage, params: dict[str, Any]
) -> tuple[PreprocessingImage, dict[str, Any]]:
    out = _exec_with_kwargs(
        median_filter, image, params, frozenset({"kernel_size", "border_mode", "fill_value"})
    )
    return out, {}


def _exec_gaussian_blur(
    image: PreprocessingImage, params: dict[str, Any]
) -> tuple[PreprocessingImage, dict[str, Any]]:
    out = _exec_with_kwargs(
        gaussian_blur,
        image,
        params,
        frozenset({"kernel_size", "sigma", "border_mode", "fill_value"}),
    )
    return out, {}


def _exec_global_threshold(
    image: PreprocessingImage, params: dict[str, Any]
) -> tuple[PreprocessingImage, dict[str, Any]]:
    if "threshold" not in params:
        raise InvalidParameterError("global_threshold requires 'threshold' parameter.")
    out = _exec_with_kwargs(
        threshold_global, image, params, frozenset({"threshold", "polarity"})
    )
    return out, {"threshold": int(params["threshold"])}


def _exec_otsu_threshold(
    image: PreprocessingImage, params: dict[str, Any]
) -> tuple[PreprocessingImage, dict[str, Any]]:
    res = _exec_with_kwargs(threshold_otsu, image, params, frozenset({"polarity"}))
    return res.image, {
        "threshold": res.threshold,
        "tied_threshold_range": list(res.tied_threshold_range),
        "separability": res.separability,
        "was_constant": res.was_constant,
    }


def _exec_adaptive_threshold(
    image: PreprocessingImage, params: dict[str, Any]
) -> tuple[PreprocessingImage, dict[str, Any]]:
    out = _exec_with_kwargs(
        adaptive_threshold,
        image,
        params,
        frozenset(
            {
                "block_size",
                "c_offset",
                "method",
                "sigma",
                "border_mode",
                "fill_value",
                "polarity",
            }
        ),
    )
    return out, {}


def _make_morph_executor(
    fn: Callable[..., PreprocessingImage],
) -> Callable[[PreprocessingImage, dict[str, Any]], tuple[PreprocessingImage, dict[str, Any]]]:
    allowed = frozenset({"shape", "kernel_size", "polarity", "border_mode", "fill_value"})

    def _exec(image: PreprocessingImage, params: dict[str, Any]) -> tuple[PreprocessingImage, dict[str, Any]]:
        out = _exec_with_kwargs(fn, image, params, allowed)
        return out, {}

    return _exec


def _exec_deskew(
    image: PreprocessingImage, params: dict[str, Any]
) -> tuple[PreprocessingImage, dict[str, Any]]:
    allowed = frozenset(
        {
            "min_angle_deg",
            "max_angle_deg",
            "angle_step_deg",
            "polarity",
            "interpolation",
            "border_mode",
            "fill_value",
            "min_correction_deg",
        }
    )
    res = _exec_with_kwargs(deskew_image, image, params, allowed)
    return res.image, {
        "skew_angle_deg": res.estimate.skew_angle_deg,
        "correction_angle_deg": res.estimate.correction_angle_deg,
        "confidence_ratio": res.estimate.confidence_ratio,
        "ink_pixel_count": res.estimate.ink_pixel_count,
        "is_degenerate": res.estimate.is_degenerate,
        "interpolation": res.interpolation.value,
    }


_OPERATION_REGISTRY: dict[str, _OperationSpec] = {
    "rgb_to_grayscale": _OperationSpec(
        accepted_inputs=frozenset({ImageMode.COLOR, ImageMode.GRAY}),
        output_mode=lambda _: ImageMode.GRAY,
        executor=_exec_rgb_to_grayscale,
    ),
    "equalize_histogram": _OperationSpec(
        accepted_inputs=frozenset({ImageMode.GRAY}),
        output_mode=lambda _: ImageMode.GRAY,
        executor=_exec_equalize_histogram,
    ),
    "median_filter": _OperationSpec(
        accepted_inputs=frozenset({ImageMode.GRAY}),
        output_mode=lambda _: ImageMode.GRAY,
        executor=_exec_median_filter,
    ),
    "gaussian_blur": _OperationSpec(
        accepted_inputs=frozenset({ImageMode.GRAY}),
        output_mode=lambda _: ImageMode.GRAY,
        executor=_exec_gaussian_blur,
    ),
    "deskew": _OperationSpec(
        accepted_inputs=frozenset({ImageMode.COLOR, ImageMode.GRAY, ImageMode.BINARY}),
        output_mode=lambda mode: mode,
        executor=_exec_deskew,
    ),
    "global_threshold": _OperationSpec(
        accepted_inputs=frozenset({ImageMode.GRAY}),
        output_mode=lambda _: ImageMode.BINARY,
        executor=_exec_global_threshold,
    ),
    "otsu_threshold": _OperationSpec(
        accepted_inputs=frozenset({ImageMode.GRAY}),
        output_mode=lambda _: ImageMode.BINARY,
        executor=_exec_otsu_threshold,
    ),
    "adaptive_threshold": _OperationSpec(
        accepted_inputs=frozenset({ImageMode.GRAY}),
        output_mode=lambda _: ImageMode.BINARY,
        executor=_exec_adaptive_threshold,
    ),
    "erode": _OperationSpec(
        accepted_inputs=frozenset({ImageMode.BINARY, ImageMode.GRAY}),
        output_mode=lambda mode: mode,
        executor=_make_morph_executor(erode),
    ),
    "dilate": _OperationSpec(
        accepted_inputs=frozenset({ImageMode.BINARY, ImageMode.GRAY}),
        output_mode=lambda mode: mode,
        executor=_make_morph_executor(dilate),
    ),
    "opening": _OperationSpec(
        accepted_inputs=frozenset({ImageMode.BINARY, ImageMode.GRAY}),
        output_mode=lambda mode: mode,
        executor=_make_morph_executor(opening),
    ),
    "closing": _OperationSpec(
        accepted_inputs=frozenset({ImageMode.BINARY, ImageMode.GRAY}),
        output_mode=lambda mode: mode,
        executor=_make_morph_executor(closing),
    ),
}

SUPPORTED_OPERATIONS: tuple[str, ...] = tuple(_OPERATION_REGISTRY.keys())


def _serialize_param_value(val: Any) -> Any:
    if hasattr(val, "value"):
        return val.value
    if isinstance(val, tuple):
        return [_serialize_param_value(x) for x in val]
    return val


@dataclass(frozen=True)
class PipelineStepConfig:
    """Single configurable preprocessing step inside a pipeline recipe."""

    operation: str
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.operation, str) or self.operation not in _OPERATION_REGISTRY:
            raise InvalidPipelineOrderError(
                f"Unknown preprocessing operation {self.operation!r}. "
                f"Supported: {list(SUPPORTED_OPERATIONS)}."
            )
        if not isinstance(self.enabled, bool):
            raise InvalidParameterError(
                f"PipelineStepConfig.enabled must be a bool; got {self.enabled!r}."
            )
        if not isinstance(self.params, dict):
            raise InvalidParameterError(
                f"PipelineStepConfig.params must be a dict; got {type(self.params).__name__}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Convert step config to a JSON-serializable dictionary."""
        return {
            "operation": self.operation,
            "enabled": self.enabled,
            "params": {k: _serialize_param_value(v) for k, v in self.params.items()},
        }


@dataclass(frozen=True)
class PipelineConfig:
    """Reproducible preprocessing recipe with static mathematical order validation."""

    recipe_name: str
    steps: tuple[PipelineStepConfig, ...] = ()
    profile_id: str | None = None
    description: str = ""
    expected_input_mode: ImageMode | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.recipe_name, str) or not self.recipe_name.strip():
            raise InvalidParameterError("PipelineConfig.recipe_name must be a non-empty string.")
        if not isinstance(self.steps, tuple):
            object.__setattr__(self, "steps", tuple(self.steps))
        for step in self.steps:
            if not isinstance(step, PipelineStepConfig):
                raise InvalidParameterError(
                    f"Each step must be a PipelineStepConfig; got {type(step).__name__}."
                )
        if self.expected_input_mode is not None and not isinstance(
            self.expected_input_mode, ImageMode
        ):
            raise InvalidParameterError(
                f"expected_input_mode must be an ImageMode or None; got {self.expected_input_mode!r}."
            )

        # Static mathematical order check: verify at least one valid starting mode can complete.
        candidate_starts = (
            (self.expected_input_mode,)
            if self.expected_input_mode is not None
            else (ImageMode.COLOR, ImageMode.GRAY, ImageMode.BINARY)
        )
        errors: list[str] = []
        any_valid = False
        for start_mode in candidate_starts:
            try:
                self.validate_for_input_mode(start_mode)
                any_valid = True
                break
            except InvalidPipelineOrderError as exc:
                errors.append(f"start={start_mode.value}: {exc}")

        if not any_valid:
            raise InvalidPipelineOrderError(
                f"Pipeline recipe '{self.recipe_name}' has no mathematically valid execution path: "
                + "; ".join(errors)
            )

    def validate_for_input_mode(self, input_mode: ImageMode) -> ImageMode:
        """Simulate ImageMode transitions for enabled steps and return final output mode."""
        if not isinstance(input_mode, ImageMode):
            raise InvalidParameterError(f"input_mode must be ImageMode; got {input_mode!r}.")
        current = input_mode
        for idx, step in enumerate(self.steps):
            if not step.enabled:
                continue
            spec = _OPERATION_REGISTRY[step.operation]
            if current not in spec.accepted_inputs:
                accepted = ", ".join(sorted(m.value for m in spec.accepted_inputs))
                raise InvalidPipelineOrderError(
                    f"Step #{idx} ('{step.operation}') cannot accept ImageMode.{current.value}; "
                    f"accepted input modes are: [{accepted}]."
                )
            current = spec.output_mode(current)
        return current

    def to_dict(self) -> dict[str, Any]:
        """Serialize recipe configuration to JSON-compatible dict."""
        return {
            "recipe_name": self.recipe_name,
            "profile_id": self.profile_id,
            "description": self.description,
            "expected_input_mode": (
                self.expected_input_mode.value if self.expected_input_mode is not None else None
            ),
            "steps": [step.to_dict() for step in self.steps],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PipelineConfig:
        """Construct and validate a ``PipelineConfig`` from a parsed JSON dictionary."""
        if not isinstance(payload, dict):
            raise InvalidParameterError("Pipeline config payload must be a JSON object.")
        raw_steps = payload.get("steps", [])
        if not isinstance(raw_steps, list):
            raise InvalidParameterError("Pipeline config 'steps' must be a list.")
        steps = tuple(
            PipelineStepConfig(
                operation=str(item["operation"]),
                enabled=bool(item.get("enabled", True)),
                params=dict(item.get("params", {})),
            )
            for item in raw_steps
        )
        raw_expected = payload.get("expected_input_mode")
        expected_mode = (
            _parse_enum(ImageMode, raw_expected, "expected_input_mode")
            if raw_expected is not None
            else None
        )
        return cls(
            recipe_name=str(payload.get("recipe_name", "")),
            profile_id=payload.get("profile_id"),
            description=str(payload.get("description", "")),
            expected_input_mode=expected_mode,
            steps=steps,
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> PipelineConfig:
        """Load and validate a ``PipelineConfig`` from a JSON file."""
        resolved = Path(path)
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    def to_json_file(self, path: str | Path) -> Path:
        """Write recipe configuration to a formatted JSON file."""
        resolved = Path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return resolved


@dataclass(frozen=True)
class StepExecutionRecord:
    """Audit record for one step in a preprocessing pipeline execution."""

    index: int
    operation: str
    enabled: bool
    params: dict[str, Any]
    input_mode: ImageMode
    output_mode: ImageMode
    elapsed_ms: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize step execution record to JSON-compatible dict."""
        return {
            "index": self.index,
            "operation": self.operation,
            "enabled": self.enabled,
            "params": {k: _serialize_param_value(v) for k, v in self.params.items()},
            "input_mode": self.input_mode.value,
            "output_mode": self.output_mode.value,
            "elapsed_ms": round(self.elapsed_ms, 4),
            "details": self.details,
        }


@dataclass(frozen=True)
class PipelineResult:
    """Complete immutable output and execution audit of a preprocessing pipeline run."""

    recipe_name: str
    profile_id: str | None
    input_metadata: dict[str, Any]
    output_image: PreprocessingImage
    step_records: tuple[StepExecutionRecord, ...]
    warnings: tuple[str, ...] = ()
    intermediate_images: tuple[tuple[str, PreprocessingImage], ...] = ()

    def to_sidecar_dict(self, *, output_file_name: str, output_sha256: str) -> dict[str, Any]:
        """Build the JSON sidecar processing record saved alongside derived PNG images."""
        return {
            "schema_version": "p02_preprocessing_record_v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "recipe_name": self.recipe_name,
            "profile_id": self.profile_id,
            "source_file_name": self.input_metadata.get("source_file_name"),
            "source_sha256": self.input_metadata.get("source_sha256"),
            "page_index": self.input_metadata.get("page_index"),
            "input_mode": self.input_metadata.get("mode"),
            "input_color_space": self.input_metadata.get("color_space"),
            "input_shape": self.input_metadata.get("array_shape"),
            "output_file_name": output_file_name,
            "output_sha256": output_sha256,
            "output_mode": self.output_image.mode.value,
            "output_color_space": self.output_image.color_space,
            "output_polarity": (
                self.output_image.polarity.value
                if self.output_image.polarity is not None
                else None
            ),
            "output_shape": list(self.output_image.shape),
            "steps": [rec.to_dict() for rec in self.step_records],
            "warnings": list(self.warnings),
        }


class PreprocessingPipeline:
    """Configurable, order-validated, reproducible preprocessing pipeline runner."""

    def __init__(self, config: PipelineConfig) -> None:
        if not isinstance(config, PipelineConfig):
            raise InvalidParameterError(
                f"config must be a PipelineConfig; got {type(config).__name__}."
            )
        self.config = config

    def run(
        self,
        input_data: IngestedPage | PreprocessingImage | np.ndarray,
        *,
        input_mode: ImageMode | None = None,
        keep_intermediates: bool = False,
    ) -> PipelineResult:
        """Execute all enabled preprocessing steps on an immutable copy of ``input_data``."""
        from src.ingestion.models import IngestedPage

        if isinstance(input_data, IngestedPage):
            initial_img = PreprocessingImage.from_ingested_page(input_data)
            raw_array_ref: np.ndarray | None = input_data.image
        elif isinstance(input_data, PreprocessingImage):
            initial_img = input_data
            raw_array_ref = input_data.data
        elif isinstance(input_data, np.ndarray):
            initial_img = coerce_preprocessing_image(input_data, mode=input_mode)
            raw_array_ref = input_data
        else:
            raise InvalidImageError(
                f"Expected IngestedPage, PreprocessingImage, or np.ndarray; "
                f"got {type(input_data).__name__}."
            )

        if self.config.expected_input_mode is not None and initial_img.mode != self.config.expected_input_mode:
            raise InvalidPipelineOrderError(
                f"Recipe '{self.config.recipe_name}' expects input_mode="
                f"{self.config.expected_input_mode.value}; got {initial_img.mode.value}."
            )

        self.config.validate_for_input_mode(initial_img.mode)

        input_buffer_sha = (
            sha256(np.ascontiguousarray(raw_array_ref).tobytes()).hexdigest()
            if raw_array_ref is not None
            else None
        )

        current = initial_img
        records: list[StepExecutionRecord] = []
        intermediates: list[tuple[str, PreprocessingImage]] = []
        if keep_intermediates:
            intermediates.append(("input", initial_img))

        for idx, step in enumerate(self.config.steps):
            in_mode = current.mode
            if not step.enabled:
                records.append(
                    StepExecutionRecord(
                        index=idx,
                        operation=step.operation,
                        enabled=False,
                        params=dict(step.params),
                        input_mode=in_mode,
                        output_mode=in_mode,
                        elapsed_ms=0.0,
                        details={},
                    )
                )
                continue

            spec = _OPERATION_REGISTRY[step.operation]
            t0 = time.perf_counter()
            current, details = spec.executor(current, dict(step.params))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            records.append(
                StepExecutionRecord(
                    index=idx,
                    operation=step.operation,
                    enabled=True,
                    params=dict(step.params),
                    input_mode=in_mode,
                    output_mode=current.mode,
                    elapsed_ms=elapsed_ms,
                    details=details,
                )
            )
            if keep_intermediates:
                intermediates.append((f"{idx:02d}_{step.operation}", current))

        if raw_array_ref is not None and input_buffer_sha is not None:
            after_sha = sha256(np.ascontiguousarray(raw_array_ref).tobytes()).hexdigest()
            if after_sha != input_buffer_sha:  # pragma: no cover
                raise RuntimeError("Input pixel buffer was unexpectedly mutated during pipeline run.")

        return PipelineResult(
            recipe_name=self.config.recipe_name,
            profile_id=self.config.profile_id,
            input_metadata=initial_img.to_metadata_dict(),
            output_image=current,
            step_records=tuple(records),
            warnings=current.warnings,
            intermediate_images=tuple(intermediates),
        )


def _is_inside_raw_data_dir(path: Path) -> bool:
    """Return True if ``path`` resolves inside a ``data/raw`` directory hierarchy."""
    parts = [part.lower() for part in path.resolve().parts]
    for idx in range(len(parts) - 1):
        if parts[idx] == "data" and parts[idx + 1] == "raw":
            return True
    return False


def save_pipeline_result(
    result: PipelineResult,
    output_dir: str | Path,
    *,
    output_stem: str | None = None,
    source_path: str | Path | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Save derived PNG image and JSON sidecar record without touching raw source files."""
    if not isinstance(result, PipelineResult):
        raise InvalidParameterError(
            f"result must be a PipelineResult; got {type(result).__name__}."
        )
    out_dir = Path(output_dir).resolve()
    if _is_inside_raw_data_dir(out_dir):
        raise OutputOverwriteError(
            "Refusing to write derived preprocessing outputs inside 'data/raw/'."
        )

    if output_stem is not None:
        clean_stem = sanitize_filename(output_stem)
    else:
        src_name = result.input_metadata.get("source_file_name") or "page"
        base_stem = Path(str(src_name)).stem
        page_idx = result.input_metadata.get("page_index")
        page_part = f"_p{int(page_idx):04d}" if page_idx is not None else ""
        recipe_part = sanitize_filename(result.recipe_name)
        clean_stem = sanitize_filename(f"{base_stem}{page_part}_{recipe_part}")

    png_path = (out_dir / f"{clean_stem}.png").resolve()
    json_path = (out_dir / f"{clean_stem}.json").resolve()

    if source_path is not None:
        resolved_src = Path(source_path).resolve()
        if png_path == resolved_src or json_path == resolved_src:
            raise OutputOverwriteError(
                f"Refusing to overwrite source input file '{resolved_src.name}'."
            )

    if not overwrite and (png_path.exists() or json_path.exists()):
        raise OutputOverwriteError(
            f"Derived output already exists at '{png_path.name}' or '{json_path.name}'. "
            "Pass overwrite=True or use a distinct output_stem."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_img = result.output_image
    pil_mode = "L" if out_img.mode in (ImageMode.GRAY, ImageMode.BINARY) else out_img.color_space
    pil_image = Image.fromarray(out_img.data, mode=pil_mode)
    pil_image.save(png_path, format="PNG")

    output_sha256 = compute_file_sha256(png_path)
    sidecar = result.to_sidecar_dict(
        output_file_name=png_path.name,
        output_sha256=output_sha256,
    )
    json_path.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return png_path, json_path
