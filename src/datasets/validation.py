"""Dataset manifest validation, charset coverage audit, and CTC feasibility checks for P06+."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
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
    arabic_char_group_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    diacritics_distribution: dict[str, Any] = field(default_factory=dict)
    unicode_combining_audit: dict[str, Any] = field(default_factory=dict)
    historical_metadata_summary: dict[str, Any] = field(default_factory=dict)
    ottoman_metadata_summary: dict[str, Any] = field(default_factory=dict)
    ottoman_htr_metadata_summary: dict[str, Any] = field(default_factory=dict)
    ar_htr_metadata_summary: dict[str, Any] = field(default_factory=dict)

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
            "arabic_char_group_counts": self.arabic_char_group_counts,
            "diacritics_distribution": self.diacritics_distribution,
            "unicode_combining_audit": self.unicode_combining_audit,
            "historical_metadata_summary": self.historical_metadata_summary,
            "ottoman_metadata_summary": self.ottoman_metadata_summary,
            "ottoman_htr_metadata_summary": self.ottoman_htr_metadata_summary,
            "ar_htr_metadata_summary": self.ar_htr_metadata_summary,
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
    document_metadata_path: str | Path | None = None,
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

    enforce_writer_disjoint = payload.get("split_policy") != "document_dhash_cluster_writer_seen_v1"
    verify_no_split_leakage(
        payload["splits"],
        split_granularity=payload["split_granularity"],
        text_modality=prof_spec.text_modality,
        near_duplicate_hamming_threshold=int(payload["near_duplicate_hamming_threshold"]),
        enforce_writer_disjoint=enforce_writer_disjoint,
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
        split_writers: set[str] = set()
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
            if entry.get("writer_id"):
                split_writers.add(str(entry["writer_id"]))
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
            "writers": len(split_writers),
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
    if prof_spec.script_code == "Latn":
        for ch in _TURKISH_CRITICAL_CHARS:
            turkish_counts[ch] = {
                "train": train_chars.get(ch, 0),
                "val": char_counts_by_split["val"].get(ch, 0),
                "test": char_counts_by_split["test"].get(ch, 0),
                "total": corpus_chars.get(ch, 0),
            }

    arabic_group_counts: dict[str, dict[str, int]] = {}
    diacritics_dist: dict[str, Any] = {}
    combining_audit: dict[str, Any] = {}
    if prof_spec.script_code == "Arab":
        from src.unicode_text.arabic_unicode import (
            ARABIC_HAMZA_ALEF_CHARS,
            ARABIC_HARAKAT_MARKS,
            ARABIC_HISTORICAL_ARCHAIC_LETTERS,
            ARABIC_HISTORICAL_RUBRIC_SYMBOLS,
            ARABIC_PUNCTUATION_CHARS,
            ARABIC_TATWEEL,
            EASTERN_ARABIC_DIGITS,
            EXTENDED_ARABIC_INDIC_DIGITS,
            OTTOMAN_HE_IZAFET_FAMILY,
            OTTOMAN_KEF_FAMILY,
            OTTOMAN_PERSIAN_SPECIFIC_LETTERS,
            OTTOMAN_YE_FAMILY,
            WESTERN_DIGITS,
            audit_arabic_combining_sequences,
        )

        arabic_groups: dict[str, frozenset[str]] = {
            "hamza_and_alef_variants": ARABIC_HAMZA_ALEF_CHARS,
            "ta_marbuta_vs_ha": frozenset("ةه"),
            "alif_maqsura_vs_ya": frozenset("ىي"),
            "harakat_diacritics": ARABIC_HARAKAT_MARKS,
            "tatweel": frozenset({ARABIC_TATWEEL}),
            "eastern_arabic_digits": frozenset(EASTERN_ARABIC_DIGITS),
            "western_digits": frozenset(WESTERN_DIGITS),
            "arabic_punctuation": ARABIC_PUNCTUATION_CHARS,
        }
        if canonical_profile == "ar_historical_print":
            arabic_groups["historical_archaic_and_maghrebi_letters"] = (
                ARABIC_HISTORICAL_ARCHAIC_LETTERS
            )
            arabic_groups["superscript_alef"] = frozenset({"\u0670"})
            arabic_groups["historical_rubric_star"] = ARABIC_HISTORICAL_RUBRIC_SYMBOLS
        elif canonical_profile == "ottoman_print":
            arabic_groups["ottoman_persian_specific_letters"] = OTTOMAN_PERSIAN_SPECIFIC_LETTERS
            arabic_groups["ottoman_kef_family"] = OTTOMAN_KEF_FAMILY
            arabic_groups["ottoman_ye_family"] = OTTOMAN_YE_FAMILY
            arabic_groups["ottoman_he_and_izafet_family"] = OTTOMAN_HE_IZAFET_FAMILY
            arabic_groups["extended_arabic_indic_digits"] = frozenset(EXTENDED_ARABIC_INDIC_DIGITS)
            arabic_groups["ottoman_rubric_star"] = ARABIC_HISTORICAL_RUBRIC_SYMBOLS
        elif canonical_profile == "ottoman_handwritten":
            arabic_groups["ottoman_persian_specific_letters"] = OTTOMAN_PERSIAN_SPECIFIC_LETTERS
            arabic_groups["ottoman_kef_family"] = OTTOMAN_KEF_FAMILY
            arabic_groups["ottoman_ye_family"] = OTTOMAN_YE_FAMILY
            arabic_groups["ottoman_he_and_izafet_family"] = OTTOMAN_HE_IZAFET_FAMILY
            arabic_groups["htr_dotless_rasm_letters"] = frozenset("ٮٯں")
            arabic_groups["extended_arabic_indic_digits"] = frozenset(EXTENDED_ARABIC_INDIC_DIGITS)
        elif canonical_profile == "ar_handwritten":
            arabic_groups["historical_archaic_and_maghrebi_letters"] = (
                ARABIC_HISTORICAL_ARCHAIC_LETTERS
            )
            arabic_groups["htr_dotless_rasm_letters"] = frozenset("ٮٯں")
            arabic_groups["heh_doachashmee"] = frozenset({"ھ"})
            arabic_groups["superscript_alef"] = frozenset({"\u0670"})
            arabic_groups["historical_rubric_star"] = ARABIC_HISTORICAL_RUBRIC_SYMBOLS
        for grp_name, grp_chars in arabic_groups.items():
            tr_c = sum(char_counts_by_split["train"].get(c, 0) for c in grp_chars)
            va_c = sum(char_counts_by_split["val"].get(c, 0) for c in grp_chars)
            te_c = sum(char_counts_by_split["test"].get(c, 0) for c in grp_chars)
            arabic_group_counts[grp_name] = {
                "train": tr_c,
                "val": va_c,
                "test": te_c,
                "total": tr_c + va_c + te_c,
            }

        per_split_diac: dict[str, dict[str, Any]] = {}
        mismatch_ids: list[str] = []
        non_nfc_lines = 0
        shadda_before_vowel_lines = 0
        orphaned_mark_lines = 0
        duplicate_vowel_lines = 0
        issue_line_ids: list[str] = []

        for s_name in SPLIT_NAMES:
            declared_counts: Counter[str] = Counter()
            actual_harakat_lines = 0
            actual_unvocalized_lines = 0
            actual_tatweel_lines = 0
            base_total = 0
            mark_total = 0

            for rec in resolved_splits[s_name]:
                lid = str(rec.entry["line_id"])
                txt = str(rec.entry["text_raw"])
                d_stat = str(rec.entry.get("diacritics_status", "not_applicable"))
                declared_counts[d_stat] += 1

                audit = audit_arabic_combining_sequences(txt)
                base_total += audit.base_letter_count
                mark_total += audit.harakat_count
                if audit.has_harakat:
                    actual_harakat_lines += 1
                else:
                    actual_unvocalized_lines += 1
                if audit.has_tatweel:
                    actual_tatweel_lines += 1

                if (d_stat == "absent" and audit.has_harakat) or (
                    d_stat == "present" and not audit.has_harakat
                ):
                    mismatch_ids.append(lid)

                if not audit.is_nfc:
                    non_nfc_lines += 1
                issue_kinds = {iss.kind for iss in audit.issues}
                if "shadda_before_vowel" in issue_kinds:
                    shadda_before_vowel_lines += 1
                if "orphaned_combining_mark" in issue_kinds:
                    orphaned_mark_lines += 1
                if "duplicate_vowel_mark" in issue_kinds:
                    duplicate_vowel_lines += 1
                if audit.issues and len(issue_line_ids) < 20:
                    issue_line_ids.append(lid)

            per_split_diac[s_name] = {
                "declared_status_counts": dict(sorted(declared_counts.items())),
                "actual_harakat_lines": actual_harakat_lines,
                "actual_unvocalized_lines": actual_unvocalized_lines,
                "actual_tatweel_lines": actual_tatweel_lines,
                "harakat_to_base_ratio": round(mark_total / max(1, base_total), 4),
            }

        if mismatch_ids:
            warnings_list.append(
                f"Diacritics metadata mismatch on {len(mismatch_ids)} line(s) "
                f"(e.g. {mismatch_ids[:5]}): diacritics_status disagrees with observed combining marks."
            )
        if non_nfc_lines > 0:
            warnings_list.append(
                f"Found {non_nfc_lines} Arabic line(s) in non-NFC combining order "
                f"(e.g. shadda before fatha); text_raw is kept verbatim, verify ground truth consistency."
            )
        if orphaned_mark_lines > 0 or duplicate_vowel_lines > 0:
            warnings_list.append(
                f"Found Arabic combining-mark anomalies: orphaned={orphaned_mark_lines}, "
                f"duplicate_vowel={duplicate_vowel_lines} (sample lines: {issue_line_ids[:5]})."
            )

        diacritics_dist = {
            "per_split": per_split_diac,
            "metadata_mismatch_count": len(mismatch_ids),
            "metadata_mismatch_line_ids": mismatch_ids[:20],
        }
        combining_audit = {
            "non_nfc_lines": non_nfc_lines,
            "shadda_before_vowel_lines": shadda_before_vowel_lines,
            "orphaned_combining_mark_lines": orphaned_mark_lines,
            "duplicate_vowel_lines": duplicate_vowel_lines,
            "sample_issue_line_ids": issue_line_ids,
        }

    historical_summary: dict[str, Any] = {}
    if canonical_profile == "ar_historical_print" and document_metadata_path is not None:
        from src.datasets.historical_audit import (
            load_and_validate_historical_document_metadata,
            summarize_historical_metadata,
        )

        hist_records = load_and_validate_historical_document_metadata(
            document_metadata_path,
            manifest_document_ids=all_docs,
        )
        historical_summary = summarize_historical_metadata(hist_records)

    ottoman_summary: dict[str, Any] = {}
    if canonical_profile == "ottoman_print" and document_metadata_path is not None:
        from src.datasets.ottoman_audit import (
            load_and_validate_ottoman_document_metadata,
            summarize_ottoman_metadata,
        )

        ota_records = load_and_validate_ottoman_document_metadata(
            document_metadata_path,
            manifest_document_ids=all_docs,
        )
        ottoman_summary = summarize_ottoman_metadata(ota_records)

    ottoman_htr_summary: dict[str, Any] = {}
    if canonical_profile == "ottoman_handwritten" and document_metadata_path is not None:
        from src.datasets.ottoman_htr_audit import (
            load_and_validate_ottoman_htr_document_metadata,
            summarize_ottoman_htr_metadata,
        )

        htr_bundle = load_and_validate_ottoman_htr_document_metadata(
            document_metadata_path,
            manifest_document_ids=all_docs,
        )
        ottoman_htr_summary = summarize_ottoman_htr_metadata(htr_bundle)

    ar_htr_summary: dict[str, Any] = {}
    if canonical_profile == "ar_handwritten" and document_metadata_path is not None:
        from src.datasets.arabic_htr_audit import (
            load_and_validate_arabic_htr_document_metadata,
            summarize_arabic_htr_metadata,
        )

        ar_htr_bundle = load_and_validate_arabic_htr_document_metadata(
            document_metadata_path,
            manifest_document_ids=all_docs,
        )
        ar_htr_summary = summarize_arabic_htr_metadata(ar_htr_bundle, manifest=payload)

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
        arabic_char_group_counts=arabic_group_counts,
        diacritics_distribution=diacritics_dist,
        unicode_combining_audit=combining_audit,
        historical_metadata_summary=historical_summary,
        ottoman_metadata_summary=ottoman_summary,
        ottoman_htr_metadata_summary=ottoman_htr_summary,
        ar_htr_metadata_summary=ar_htr_summary,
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

    if report.script_code == "Arab":
        lines.extend(
            [
                "",
                "## 3. Arabic Character Groups, Diacritic Distribution & Combining-Mark Audit",
                "",
                "| Character Group | Train | Val | Test | Total |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for grp_name, cnts in report.arabic_char_group_counts.items():
            lines.append(
                f"| `{grp_name}` | {cnts['train']} | {cnts['val']} | {cnts['test']} | {cnts['total']} |"
            )

        per_split_diac = report.diacritics_distribution.get("per_split", {})
        if per_split_diac:
            lines.extend(
                [
                    "",
                    "### Diacritics (Harakat) & Tatweel Distribution",
                    "",
                    "| Split | Vocalized Lines | Unvocalized Lines | Tatweel Lines | Harakat/Base Ratio | Declared Statuses |",
                    "|---|---:|---:|---:|---:|---|",
                ]
            )
            for s in SPLIT_NAMES:
                ds = per_split_diac.get(s, {})
                lines.append(
                    f"| `{s}` | {ds.get('actual_harakat_lines', 0)} | {ds.get('actual_unvocalized_lines', 0)} | "
                    f"{ds.get('actual_tatweel_lines', 0)} | {ds.get('harakat_to_base_ratio', 0.0):.4f} | "
                    f"`{ds.get('declared_status_counts', {})}` |"
                )

        ca = report.unicode_combining_audit
        lines.extend(
            [
                "",
                "### Unicode Combining-Mark & NFC Audit",
                f"- **Non-NFC Lines:** {ca.get('non_nfc_lines', 0)}",
                f"- **Shadda-Before-Vowel Lines:** {ca.get('shadda_before_vowel_lines', 0)}",
                f"- **Orphaned Combining-Mark Lines:** {ca.get('orphaned_combining_mark_lines', 0)}",
                f"- **Duplicate Short-Vowel Lines:** {ca.get('duplicate_vowel_lines', 0)}",
                f"- **Diacritics Metadata Mismatches:** {report.diacritics_distribution.get('metadata_mismatch_count', 0)}",
            ]
        )
    else:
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

    if report.historical_metadata_summary:
        hm = report.historical_metadata_summary
        lines.extend(
            [
                "",
                "### Historical Print Provenance & Typography Coverage",
                f"- **Validated Historical Documents:** {hm.get('document_count', 0)}",
                f"- **Printing Periods:** `{hm.get('by_printing_period', {})}`",
                f"- **Printing Regions:** `{hm.get('by_printing_region', {})}`",
                f"- **Typefaces / Print Styles:** `{hm.get('by_typeface_or_print_style', {})}`",
                f"- **Print Technologies:** `{hm.get('by_print_technology', {})}`",
                f"- **Damage Levels:** `{hm.get('by_damage_level', {})}`",
                f"- **Policy Approval Statuses:** `{hm.get('by_policy_approval_status', {})}`",
            ]
        )

    if report.ottoman_metadata_summary:
        om = report.ottoman_metadata_summary
        lines.extend(
            [
                "",
                "### Ottoman Turkish Printed (Matbu) Provenance & Orthography Coverage",
                f"- **Validated Ottoman Documents:** {om.get('document_count', 0)}",
                f"- **Printing Periods:** `{om.get('by_printing_period', {})}`",
                f"- **Publications / Works:** `{om.get('by_publication_or_work', {})}`",
                f"- **Printing Regions:** `{om.get('by_printing_region', {})}`",
                f"- **Typefaces / Print Styles:** `{om.get('by_typeface_or_print_style', {})}`",
                f"- **Print Technologies:** `{om.get('by_print_technology', {})}`",
                f"- **Orthographic Pointing Regimes:** `{om.get('by_orthographic_pointing_regime', {})}`",
                f"- **Damage Levels:** `{om.get('by_damage_level', {})}`",
                f"- **Policy Approval Statuses:** `{om.get('by_policy_approval_status', {})}`",
            ]
        )

    if report.ottoman_htr_metadata_summary:
        hm_htr = report.ottoman_htr_metadata_summary
        ssd = hm_htr.get("style_scope_decision", {})
        lines.extend(
            [
                "",
                "### Ottoman Turkish Handwritten (HTR) Provenance & Style Scope",
                f"- **Experiment Kind:** `{hm_htr.get('experiment_kind', 'unspecified')}`",
                f"- **Target Style / Decision Status:** `{ssd.get('target_style')}` / `{ssd.get('decision_status')}`",
                f"- **Validated HTR Documents:** {hm_htr.get('document_count', 0)} (`distinct_writers={hm_htr.get('distinct_writers', 0)}`, `unknown_writer_docs={hm_htr.get('unknown_writer_documents', 0)}`)",
                f"- **Known Styles:** `{hm_htr.get('by_known_style', {})}`",
                f"- **Document Types:** `{hm_htr.get('by_document_type', {})}`",
                f"- **Periods:** `{hm_htr.get('by_period', {})}`",
                f"- **Regions:** `{hm_htr.get('by_region', {})}`",
                f"- **Writing Qualities:** `{hm_htr.get('by_writing_quality', {})}`",
                f"- **Access Control Policies:** `{hm_htr.get('by_access_control_policy', {})}`",
            ]
        )

    if report.ar_htr_metadata_summary:
        ar_htr = report.ar_htr_metadata_summary
        ssd = ar_htr.get("style_scope_decision", {})
        lines.extend(
            [
                "",
                "### Arabic Handwritten (HTR) Provenance, Tradition & Style Support",
                f"- **Experiment Kind:** `{ar_htr.get('experiment_kind', 'unspecified')}`",
                f"- **Style Policy / Primary Target / Decision Status:** `{ssd.get('style_policy')}` / `{ssd.get('primary_target_style')}` / `{ssd.get('decision_status')}`",
                f"- **Validated Arabic HTR Documents:** {ar_htr.get('document_count', 0)} (`distinct_writers={ar_htr.get('distinct_writers', 0)}`, `unknown_writer_docs={ar_htr.get('unknown_writer_documents', 0)}`)",
                f"- **Known Styles:** `{ar_htr.get('by_known_style', {})}`",
                f"- **Source Traditions:** `{ar_htr.get('by_source_tradition', {})}`",
                f"- **Manuscript Types:** `{ar_htr.get('by_manuscript_type', {})}`",
                f"- **Scan Qualities:** `{ar_htr.get('by_scan_quality', {})}`",
                f"- **Access Control Policies:** `{ar_htr.get('by_access_control_policy', {})}`",
            ]
        )
        sup_mat = ar_htr.get("style_support_matrix", {})
        if sup_mat:
            lines.extend(
                [
                    "",
                    "| Style | Support Label | Status | Writers | Train | Val | Test | Notes |",
                    "|---|---|---|---:|---:|---:|---:|---|",
                ]
            )
            for st_name, st_info in sup_mat.items():
                lc = st_info.get("split_line_counts", {})
                lines.append(
                    f"| `{st_name}` | `{st_info.get('support_label')}` | `{st_info.get('status')}` | "
                    f"{st_info.get('distinct_writers', 0)} | {lc.get('train', 0)} | {lc.get('val', 0)} | {lc.get('test', 0)} | "
                    f"{st_info.get('reason', '')} |"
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
