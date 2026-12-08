"""Dataset manifest validation, charset coverage audit, and CTC feasibility checks for P06+."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from PIL import Image

from src.datasets.exceptions import DatasetGovernanceError, DatasetLeakageError
from src.datasets.profiles import ProfileRegistry
from src.datasets.schemas import validate_dataset_split_manifest
from src.datasets.splitter import SPLIT_NAMES, verify_no_split_leakage
from src.ingestion.validators import compute_file_sha256

if TYPE_CHECKING:
    from src.model.charset import CharacterSet
    from src.model.config import CRNNModelConfig

_TURKISH_CRITICAL_CHARS: tuple[str, ...] = tuple("ÇçĞğIıİiÖöŞşÜüÂâÎîÛû")


@dataclass(frozen=True)
class ResolvedLineRecord:
    """Validated split-manifest line entry resolved to an image file and CTC lengths."""

    split_name: Literal["train", "val", "test"]
    entry: dict[str, Any]
    image_source: Literal["crop_file", "page_bbox_slice"]
    resolved_image_path: Path
    bbox: dict[str, int]
    orig_height: int
    orig_width: int
    scaled_width: int
    cnn_time_steps: int
    required_ctc_steps: int


@dataclass(frozen=True)
class DatasetValidationReport:
    """Structured audit report produced before model training or evaluation."""

    manifest_path: str
    dataset_version: str
    manifest_content_sha256: str
    source_registry_sha256: str
    profile_id: str
    language_code: str
    script_code: str
    reading_direction: str
    text_modality: str
    split_granularity: str
    charset_policy_id: str
    charset_version: str
    charset_sha256: str
    model_version: str
    input_height: int
    max_image_width: int | None
    split_stats: dict[str, dict[str, Any]]
    total_lines: int
    total_documents: int
    total_sources: int
    charset_vocab_size: int
    charset_covered_in_corpus: int
    charset_covered_in_train: int
    missing_from_train_chars: tuple[str, ...]
    unseen_in_train_but_in_eval_chars: tuple[str, ...]
    turkish_critical_char_counts: dict[str, dict[str, int]]
    geometry_summary: dict[str, Any]
    excluded_records_count: int
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize validation report to a JSON-compatible dictionary."""
        return {
            "schema_version": "p06_dataset_validation_report_v1",
            "manifest_path": self.manifest_path,
            "dataset_version": self.dataset_version,
            "manifest_content_sha256": self.manifest_content_sha256,
            "source_registry_sha256": self.source_registry_sha256,
            "profile_id": self.profile_id,
            "language_code": self.language_code,
            "script_code": self.script_code,
            "reading_direction": self.reading_direction,
            "text_modality": self.text_modality,
            "split_granularity": self.split_granularity,
            "charset_policy_id": self.charset_policy_id,
            "charset_version": self.charset_version,
            "charset_sha256": self.charset_sha256,
            "model_version": self.model_version,
            "input_height": self.input_height,
            "max_image_width": self.max_image_width,
            "split_stats": self.split_stats,
            "total_lines": self.total_lines,
            "total_documents": self.total_documents,
            "total_sources": self.total_sources,
            "charset_vocab_size": self.charset_vocab_size,
            "charset_covered_in_corpus": self.charset_covered_in_corpus,
            "charset_covered_in_train": self.charset_covered_in_train,
            "missing_from_train_chars": list(self.missing_from_train_chars),
            "unseen_in_train_but_in_eval_chars": list(self.unseen_in_train_but_in_eval_chars),
            "turkish_critical_char_counts": self.turkish_critical_char_counts,
            "geometry_summary": self.geometry_summary,
            "excluded_records_count": self.excluded_records_count,
            "warnings": list(self.warnings),
        }


def _resolve_relative_asset(rel_path: str, *, base_root: Path, manifest_dir: Path) -> Path:
    candidate_paths = [
        (base_root / rel_path).resolve(),
        (base_root / "annotations" / rel_path).resolve(),
        (manifest_dir / rel_path).resolve(),
        (manifest_dir.parent / rel_path).resolve(),
    ]
    for cand in candidate_paths:
        if cand.exists() and cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Referenced dataset image '{rel_path}' could not be found under data_root='{base_root}' "
        f"or manifest directory '{manifest_dir}'."
    )


def _read_image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as img:
        w, h = img.size
    return int(w), int(h)


def validate_split_manifest_for_training(
    manifest_path: str | Path,
    *,
    data_root: str | Path | None = None,
    expected_profile_id: str = "tr_latin_print",
    charset: CharacterSet | None = None,
    model_config: CRNNModelConfig | None = None,
    require_document_split: bool = True,
    verify_sha256: bool = True,
    registry: ProfileRegistry | None = None,
) -> tuple[DatasetValidationReport, dict[str, tuple[ResolvedLineRecord, ...]]]:
    """Validate a P04 split manifest against profile, license, charset, image, and CTC constraints."""
    from src.model.backbone import HORIZONTAL_DOWNSAMPLE_FACTOR
    from src.model.charset import CharacterSet
    from src.model.config import DEFAULT_MODELS_DIR, CRNNModelConfig
    from src.model.ctc import required_ctc_time_steps
    from src.model.exceptions import CTCLengthError, LinePreprocessingError, ProfileMismatchError

    resolved_manifest = Path(manifest_path).resolve()
    if not resolved_manifest.exists():
        raise DatasetGovernanceError(f"Split manifest not found: '{resolved_manifest}'.")

    payload = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    validate_dataset_split_manifest(payload)

    prof_reg = registry or ProfileRegistry.from_yaml_file()
    canonical_profile, _ = prof_reg.resolve_profile_id(expected_profile_id, allow_aliases=False)
    prof_spec = prof_reg.get(canonical_profile, allow_aliases=False)

    if payload["profile_id"] != canonical_profile:
        raise ProfileMismatchError(
            f"Manifest profile_id={payload['profile_id']!r} does not match expected "
            f"profile_id={canonical_profile!r}."
        )

    if require_document_split and payload["split_granularity"] != "document_or_writer":
        raise DatasetGovernanceError(
            f"Manifest split_granularity={payload['split_granularity']!r} does not satisfy "
            "document-level partitioning ('document_or_writer')."
        )

    verify_no_split_leakage(
        payload["splits"],
        split_granularity=payload["split_granularity"],
        text_modality=prof_spec.text_modality,
        near_duplicate_hamming_threshold=int(payload["near_duplicate_hamming_threshold"]),
    )

    active_charset = charset if charset is not None else CharacterSet.for_profile(canonical_profile, registry=prof_reg)
    active_charset.validate_profile(canonical_profile)

    if model_config is None:
        active_model_cfg = CRNNModelConfig.from_template_and_charset(
            DEFAULT_MODELS_DIR / "crnn_base_v1.json",
            active_charset,
            registry=prof_reg,
        )
    else:
        model_config.validate_against_registry(registry=prof_reg)
        model_config.validate_against_charset(active_charset)
        active_model_cfg = model_config

    base_root = Path(data_root).resolve() if data_root is not None else resolved_manifest.parent
    manifest_dir = resolved_manifest.parent

    sha_cache: dict[Path, str] = {}
    size_cache: dict[Path, tuple[int, int]] = {}

    def _checked_sha(path: Path) -> str:
        if path not in sha_cache:
            sha_cache[path] = compute_file_sha256(path)
        return sha_cache[path]

    def _checked_size(path: Path) -> tuple[int, int]:
        if path not in size_cache:
            size_cache[path] = _read_image_size(path)
        return size_cache[path]

    resolved_splits: dict[str, tuple[ResolvedLineRecord, ...]] = {}
    split_stats: dict[str, dict[str, Any]] = {}
    char_counts_by_split: dict[str, Counter[str]] = {s: Counter() for s in SPLIT_NAMES}
    all_docs: set[str] = set()
    all_sources: set[str] = set()
    all_scaled_widths: list[int] = []
    all_orig_heights: list[int] = []
    all_orig_widths: list[int] = []
    all_ctc_ratios: list[float] = []
    warnings_list: list[str] = list(payload.get("warnings", []))

    for split_name in SPLIT_NAMES:
        entries = payload["splits"][split_name]
        split_records: list[ResolvedLineRecord] = []
        split_docs: set[str] = set()
        split_sources: set[str] = set()
        split_pages: set[str] = set()
        total_words = 0

        for entry in entries:
            if entry["profile_id"] != canonical_profile:
                raise ProfileMismatchError(
                    f"Entry '{entry['line_id']}' has profile_id={entry['profile_id']!r}; "
                    f"expected {canonical_profile!r}."
                )
            if (
                entry["language_code"] != prof_spec.language_code
                or entry["script_code"] != prof_spec.script_code
                or entry["reading_direction"] != prof_spec.reading_direction
                or entry["text_modality"] != prof_spec.text_modality
            ):
                raise ProfileMismatchError(
                    f"Entry '{entry['line_id']}' metadata conflicts with profile '{canonical_profile}'."
                )
            if entry["license_status"] != "approved":
                raise DatasetGovernanceError(
                    f"Entry '{entry['line_id']}' has non-approved license_status={entry['license_status']!r}."
                )

            text_raw = entry["text_raw"]
            encoded = active_charset.encode(
                text_raw,
                profile_id=canonical_profile,
                reject_special_tokens=True,
            )

            bbox = dict(entry["bbox"])
            crop_rel = entry.get("crop_rel_path")
            if crop_rel:
                img_path = _resolve_relative_asset(
                    crop_rel, base_root=base_root, manifest_dir=manifest_dir
                )
                if verify_sha256 and entry.get("crop_sha256"):
                    actual_sha = _checked_sha(img_path)
                    if actual_sha != entry["crop_sha256"]:
                        raise DatasetLeakageError(
                            f"Crop SHA-256 mismatch for '{img_path}': expected {entry['crop_sha256']}, got {actual_sha}."
                        )
                orig_w, orig_h = _checked_size(img_path)
                image_source: Literal["crop_file", "page_bbox_slice"] = "crop_file"
            else:
                img_path = _resolve_relative_asset(
                    entry["page_image_rel_path"], base_root=base_root, manifest_dir=manifest_dir
                )
                if verify_sha256:
                    actual_sha = _checked_sha(img_path)
                    if actual_sha != entry["page_image_sha256"]:
                        raise DatasetLeakageError(
                            f"Page SHA-256 mismatch for '{img_path}': expected {entry['page_image_sha256']}, got {actual_sha}."
                        )
                page_w, page_h = _checked_size(img_path)
                if (
                    bbox["x_max"] > page_w
                    or bbox["y_max"] > page_h
                    or bbox["x_max"] <= bbox["x_min"]
                    or bbox["y_max"] <= bbox["y_min"]
                ):
                    raise LinePreprocessingError(
                        f"Line '{entry['line_id']}' bbox {bbox} is out of bounds for {page_w}x{page_h} page."
                    )
                orig_w = int(bbox["x_max"] - bbox["x_min"])
                orig_h = int(bbox["y_max"] - bbox["y_min"])
                image_source = "page_bbox_slice"

            raw_scaled_w = int(round(orig_w * (active_model_cfg.input_height / orig_h)))
            if (
                active_model_cfg.max_image_width is not None
                and raw_scaled_w > active_model_cfg.max_image_width
            ):
                raise LinePreprocessingError(
                    f"Line '{entry['line_id']}' scaled width ({raw_scaled_w} px at H={active_model_cfg.input_height}) "
                    f"exceeds max_image_width={active_model_cfg.max_image_width}; refusing silent width clamping."
                )

            scaled_w = max(active_model_cfg.min_image_width, raw_scaled_w)
            cnn_steps = scaled_w // HORIZONTAL_DOWNSAMPLE_FACTOR
            min_ctc_steps = required_ctc_time_steps(encoded)
            if cnn_steps < min_ctc_steps:
                raise CTCLengthError(
                    f"Line '{entry['line_id']}' has CNN output steps T={cnn_steps} < minimum CTC "
                    f"steps (L+R)={min_ctc_steps} for text_raw={text_raw!r}."
                )

            split_records.append(
                ResolvedLineRecord(
                    split_name=split_name,  # type: ignore[arg-type]
                    entry=dict(entry),
                    image_source=image_source,
                    resolved_image_path=img_path,
                    bbox=bbox,
                    orig_height=orig_h,
                    orig_width=orig_w,
                    scaled_width=scaled_w,
                    cnn_time_steps=cnn_steps,
                    required_ctc_steps=min_ctc_steps,
                )
            )
            split_docs.add(entry["document_id"])
            split_sources.add(entry["source_id"])
            split_pages.add(entry["page_id"])
            all_docs.add(entry["document_id"])
            all_sources.add(entry["source_id"])
            char_counts_by_split[split_name].update(text_raw)
            total_words += len(text_raw.split())
            all_orig_heights.append(orig_h)
            all_orig_widths.append(orig_w)
            all_scaled_widths.append(scaled_w)
            all_ctc_ratios.append(cnn_steps / max(1, min_ctc_steps))

        resolved_splits[split_name] = tuple(split_records)
        split_stats[split_name] = {
            "lines": len(split_records),
            "pages": len(split_pages),
            "documents": len(split_docs),
            "sources": len(split_sources),
            "characters": sum(char_counts_by_split[split_name].values()),
            "words": total_words,
        }

    train_chars = char_counts_by_split["train"]
    eval_chars = char_counts_by_split["val"] + char_counts_by_split["test"]
    corpus_chars = train_chars + eval_chars

    missing_from_train = tuple(
        ch for ch in active_charset.characters if train_chars.get(ch, 0) == 0
    )
    unseen_in_train_but_in_eval = tuple(
        ch for ch in active_charset.characters if train_chars.get(ch, 0) == 0 and eval_chars.get(ch, 0) > 0
    )
    if unseen_in_train_but_in_eval:
        warnings_list.append(
            "Characters present in val/test but unseen in train: "
            + ", ".join(repr(ch) for ch in unseen_in_train_but_in_eval)
        )

    turkish_counts: dict[str, dict[str, int]] = {}
    for ch in _TURKISH_CRITICAL_CHARS:
        turkish_counts[ch] = {
            "train": train_chars.get(ch, 0),
            "val": char_counts_by_split["val"].get(ch, 0),
            "test": char_counts_by_split["test"].get(ch, 0),
            "total": corpus_chars.get(ch, 0),
        }

    geometry_summary = {
        "orig_height_min": min(all_orig_heights) if all_orig_heights else 0,
        "orig_height_max": max(all_orig_heights) if all_orig_heights else 0,
        "orig_width_min": min(all_orig_widths) if all_orig_widths else 0,
        "orig_width_max": max(all_orig_widths) if all_orig_widths else 0,
        "scaled_width_min": min(all_scaled_widths) if all_scaled_widths else 0,
        "scaled_width_max": max(all_scaled_widths) if all_scaled_widths else 0,
        "min_ctc_headroom_ratio": round(min(all_ctc_ratios), 3) if all_ctc_ratios else 0.0,
    }

    report = DatasetValidationReport(
        manifest_path=str(resolved_manifest),
        dataset_version=str(payload["dataset_version"]),
        manifest_content_sha256=str(payload["manifest_content_sha256"]),
        source_registry_sha256=str(payload["source_registry_sha256"]),
        profile_id=canonical_profile,
        language_code=prof_spec.language_code,
        script_code=prof_spec.script_code,
        reading_direction=prof_spec.reading_direction,
        text_modality=prof_spec.text_modality,
        split_granularity=str(payload["split_granularity"]),
        charset_policy_id=active_charset.charset_policy_id,
        charset_version=active_charset.charset_version,
        charset_sha256=active_charset.charset_sha256,
        model_version=active_model_cfg.model_version,
        input_height=active_model_cfg.input_height,
        max_image_width=active_model_cfg.max_image_width,
        split_stats=split_stats,
        total_lines=sum(len(v) for v in resolved_splits.values()),
        total_documents=len(all_docs),
        total_sources=len(all_sources),
        charset_vocab_size=active_charset.vocab_size,
        charset_covered_in_corpus=sum(1 for ch in active_charset.characters if corpus_chars.get(ch, 0) > 0),
        charset_covered_in_train=sum(1 for ch in active_charset.characters if train_chars.get(ch, 0) > 0),
        missing_from_train_chars=missing_from_train,
        unseen_in_train_but_in_eval_chars=unseen_in_train_but_in_eval,
        turkish_critical_char_counts=turkish_counts,
        geometry_summary=geometry_summary,
        excluded_records_count=len(payload.get("excluded_records", [])),
        warnings=tuple(dict.fromkeys(warnings_list)),
    )
    return report, resolved_splits


def render_dataset_validation_markdown(report: DatasetValidationReport) -> str:
    """Render a human-readable Markdown dataset validation report."""
    lines = [
        f"# MIRAS OCR Dataset Validation Report (`{report.profile_id}`)",
        "",
        "## 1. Provenance & Governance",
        f"- **Dataset Version:** `{report.dataset_version}`",
        f"- **Manifest Content SHA-256:** `{report.manifest_content_sha256}`",
        f"- **Source Registry SHA-256:** `{report.source_registry_sha256}`",
        f"- **Profile / Script / Direction / Modality:** `{report.profile_id}` / `{report.script_code}` / `{report.reading_direction}` / `{report.text_modality}`",
        f"- **Split Granularity:** `{report.split_granularity}` (0 cross-split leakage verified)",
        f"- **Excluded Records (unapproved/unreviewed/rejected):** {report.excluded_records_count}",
        f"- **Charset:** `{report.charset_policy_id}` (`{report.charset_version}`, vocab={report.charset_vocab_size}, covered_in_train={report.charset_covered_in_train}/{report.charset_vocab_size}, covered_in_corpus={report.charset_covered_in_corpus}/{report.charset_vocab_size})",
        f"- **Target Model:** `{report.model_version}` (input_height={report.input_height}, max_image_width={report.max_image_width})",
        "",
        "## 2. Partition Summary",
        "",
        "| Split | Sources | Documents | Pages | Lines | Characters | Words |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in SPLIT_NAMES:
        st = report.split_stats[s]
        lines.append(
            f"| `{s}` | {st['sources']} | {st['documents']} | {st['pages']} | "
            f"{st['lines']} | {st['characters']} | {st['words']} |"
        )
    lines.append(
        f"| **TOTAL** | {report.total_sources} | {report.total_documents} | "
        f"{sum(report.split_stats[s]['pages'] for s in SPLIT_NAMES)} | {report.total_lines} | "
        f"{sum(report.split_stats[s]['characters'] for s in SPLIT_NAMES)} | "
        f"{sum(report.split_stats[s]['words'] for s in SPLIT_NAMES)} |"
    )

    lines.extend(
        [
            "",
            "## 3. Turkish-Specific Character Coverage",
            "",
            "| Char | Unicode | Train | Val | Test | Total |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for ch, cnts in report.turkish_critical_char_counts.items():
        lines.append(
            f"| `{ch}` | `U+{ord(ch):04X}` | {cnts['train']} | {cnts['val']} | {cnts['test']} | {cnts['total']} |"
        )

    geom = report.geometry_summary
    lines.extend(
        [
            "",
            "## 4. Geometry & CTC Headroom",
            f"- **Original Height Range:** {geom['orig_height_min']}–{geom['orig_height_max']} px",
            f"- **Original Width Range:** {geom['orig_width_min']}–{geom['orig_width_max']} px",
            f"- **Scaled Width Range (at H={report.input_height}):** {geom['scaled_width_min']}–{geom['scaled_width_max']} px",
            f"- **Minimum `T_i / (L_i + R_i)` Headroom Ratio:** {geom['min_ctc_headroom_ratio']}x",
            "",
            "## 5. Coverage Gaps & Warnings",
            f"- **Characters in `{report.charset_policy_id}` absent from `train`:** "
            + (", ".join(f"`{c}`" for c in report.missing_from_train_chars) or "None"),
            f"- **Characters present in `val`/`test` but unseen in `train`:** "
            + (", ".join(f"`{c}`" for c in report.unseen_in_train_but_in_eval_chars) or "None"),
        ]
    )
    if report.warnings:
        for w in report.warnings:
            lines.append(f"- **Warning:** {w}")
    return "\n".join(lines) + "\n"
