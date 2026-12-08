"""Historical Arabic printed document metadata validation and script-vs-language audit (P08)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from src.datasets.exceptions import DatasetSchemaValidationError
from src.datasets.schemas import load_dataset_schema
from src.unicode_text.arabic_unicode import (
    ARABIC_HISTORICAL_ARCHAIC_LETTERS,
    ARABIC_HISTORICAL_RUBRIC_SYMBOLS,
    ARABIC_SCRIPT_NON_ARABIC_INDICATOR_CHARS,
)

HISTORICAL_DOC_META_SCHEMA_VERSION = "p08_historical_document_metadata_v1"
HISTORICAL_DOC_META_SCHEMA_FILE = "historical_document_metadata.schema.json"

_VALID_PRINT_TECH = frozenset({"movable_type", "lithograph", "mixed_historical", "unknown"})
_VALID_DAMAGE_LEVELS = frozenset({"low", "moderate", "severe"})
_VALID_DIACRITIC_REGIMES = frozenset({"present", "partial", "absent"})
_VALID_APPROVAL_STATUSES = frozenset(
    {
        "approved_by_domain_reviewer",
        "approved_synthetic_default_pending_real_corpus_review",
    }
)
_VALID_SPLITS = frozenset({"train", "val", "test", "excluded", None})


def _req_non_empty_str(val: Any, ctx: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise DatasetSchemaValidationError(f"{ctx} must be a non-empty string; got {val!r}.")
    return val


@dataclass(frozen=True)
class HistoricalDocumentMetadataRecord:
    """Validated provenance, typography, damage, and policy record for one historical document."""

    document_id: str
    source_id: str
    profile_id: str
    language_code: str
    script_code: str
    language_verification_note: str
    printing_period: str
    printing_region: str
    typeface_or_print_style: str
    font_style: str
    print_technology: str
    source_edition: str
    scan_quality: str
    damage_level: str
    diacritics_regime: str
    editorial_transcription_policy_id: str
    policy_approval_status: str
    has_marginalia_or_handwritten_notes: bool
    marginalia_separation_policy: str
    font_file: str | None = None
    split: str | None = None
    experiment_kind: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "document_id": self.document_id,
            "source_id": self.source_id,
            "profile_id": self.profile_id,
            "language_code": self.language_code,
            "script_code": self.script_code,
            "language_verification_note": self.language_verification_note,
            "printing_period": self.printing_period,
            "printing_region": self.printing_region,
            "typeface_or_print_style": self.typeface_or_print_style,
            "font_style": self.font_style,
            "print_technology": self.print_technology,
            "source_edition": self.source_edition,
            "scan_quality": self.scan_quality,
            "damage_level": self.damage_level,
            "diacritics_regime": self.diacritics_regime,
            "editorial_transcription_policy_id": self.editorial_transcription_policy_id,
            "policy_approval_status": self.policy_approval_status,
            "has_marginalia_or_handwritten_notes": self.has_marginalia_or_handwritten_notes,
            "marginalia_separation_policy": self.marginalia_separation_policy,
        }
        if self.font_file is not None:
            payload["font_file"] = self.font_file
        if self.split is not None:
            payload["split"] = self.split
        if self.experiment_kind is not None:
            payload["experiment_kind"] = self.experiment_kind
        return payload

    @classmethod
    def from_dict(cls, doc_key: str, raw: dict[str, Any]) -> HistoricalDocumentMetadataRecord:
        """Validate and construct a ``HistoricalDocumentMetadataRecord`` against P08 rules."""
        if not isinstance(raw, dict):
            raise DatasetSchemaValidationError(f"documents[{doc_key!r}] must be an object.")
        schema = load_dataset_schema(HISTORICAL_DOC_META_SCHEMA_FILE)
        doc_def = schema["$defs"]["historical_doc_record"]
        required = set(doc_def["required"])
        allowed = set(doc_def["properties"].keys())

        missing = sorted(required - set(raw.keys()))
        if missing:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}] missing required historical metadata field(s): {missing}."
            )
        extra = sorted(set(raw.keys()) - allowed)
        if extra:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}] contains unexpected key(s): {extra}."
            )

        document_id = _req_non_empty_str(raw["document_id"], f"documents[{doc_key!r}].document_id")
        if document_id != doc_key:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].document_id={document_id!r} must match its map key."
            )
        source_id = _req_non_empty_str(raw["source_id"], f"documents[{doc_key!r}].source_id")
        if raw["profile_id"] != "ar_historical_print":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].profile_id must be 'ar_historical_print'; got {raw['profile_id']!r}."
            )
        if raw["language_code"] != "ar":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].language_code must be 'ar' (verified Arabic); got {raw['language_code']!r}."
            )
        if raw["script_code"] != "Arab":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].script_code must be 'Arab'; got {raw['script_code']!r}."
            )

        lang_note = _req_non_empty_str(
            raw["language_verification_note"], f"documents[{doc_key!r}].language_verification_note"
        )
        period = _req_non_empty_str(raw["printing_period"], f"documents[{doc_key!r}].printing_period")
        region = _req_non_empty_str(raw["printing_region"], f"documents[{doc_key!r}].printing_region")
        typeface = _req_non_empty_str(
            raw["typeface_or_print_style"], f"documents[{doc_key!r}].typeface_or_print_style"
        )
        font_style = _req_non_empty_str(raw["font_style"], f"documents[{doc_key!r}].font_style")
        print_tech = raw["print_technology"]
        if print_tech not in _VALID_PRINT_TECH:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].print_technology invalid: {print_tech!r}."
            )
        source_edition = _req_non_empty_str(
            raw["source_edition"], f"documents[{doc_key!r}].source_edition"
        )
        scan_quality = _req_non_empty_str(raw["scan_quality"], f"documents[{doc_key!r}].scan_quality")
        damage_level = raw["damage_level"]
        if damage_level not in _VALID_DAMAGE_LEVELS:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].damage_level invalid: {damage_level!r}."
            )
        diac_regime = raw["diacritics_regime"]
        if diac_regime not in _VALID_DIACRITIC_REGIMES:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].diacritics_regime invalid: {diac_regime!r}."
            )
        if raw["editorial_transcription_policy_id"] != "ar_historical_diplomatic_v1":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].editorial_transcription_policy_id must be "
                f"'ar_historical_diplomatic_v1'; got {raw['editorial_transcription_policy_id']!r}."
            )
        policy_status = raw["policy_approval_status"]
        if policy_status not in _VALID_APPROVAL_STATUSES:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].policy_approval_status invalid: {policy_status!r}."
            )
        has_marg = raw["has_marginalia_or_handwritten_notes"]
        if not isinstance(has_marg, bool):
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].has_marginalia_or_handwritten_notes must be bool."
            )
        marg_policy = _req_non_empty_str(
            raw["marginalia_separation_policy"],
            f"documents[{doc_key!r}].marginalia_separation_policy",
        )

        font_file = raw.get("font_file")
        if font_file is not None and not isinstance(font_file, str):
            raise DatasetSchemaValidationError(f"documents[{doc_key!r}].font_file must be str or null.")
        split_val = raw.get("split")
        if split_val not in _VALID_SPLITS:
            raise DatasetSchemaValidationError(f"documents[{doc_key!r}].split invalid: {split_val!r}.")
        exp_kind = raw.get("experiment_kind")
        if exp_kind is not None and not isinstance(exp_kind, str):
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].experiment_kind must be str or null."
            )

        return cls(
            document_id=document_id,
            source_id=source_id,
            profile_id="ar_historical_print",
            language_code="ar",
            script_code="Arab",
            language_verification_note=lang_note,
            printing_period=period,
            printing_region=region,
            typeface_or_print_style=typeface,
            font_style=font_style,
            print_technology=print_tech,
            source_edition=source_edition,
            scan_quality=scan_quality,
            damage_level=damage_level,
            diacritics_regime=diac_regime,
            editorial_transcription_policy_id="ar_historical_diplomatic_v1",
            policy_approval_status=policy_status,
            has_marginalia_or_handwritten_notes=has_marg,
            marginalia_separation_policy=marg_policy,
            font_file=font_file,
            split=split_val,
            experiment_kind=exp_kind,
        )


def validate_historical_document_metadata(
    payload: dict[str, Any],
    *,
    manifest_document_ids: Iterable[str] | None = None,
) -> dict[str, HistoricalDocumentMetadataRecord]:
    """Validate a ``p08_historical_document_metadata_v1`` payload and verify document coverage."""
    if not isinstance(payload, dict):
        raise DatasetSchemaValidationError("Historical document metadata payload must be a JSON object.")

    schema = load_dataset_schema(HISTORICAL_DOC_META_SCHEMA_FILE)
    required = set(schema["required"])
    allowed = set(schema["properties"].keys())
    missing = sorted(required - set(payload.keys()))
    if missing:
        raise DatasetSchemaValidationError(
            f"Historical document metadata missing required top-level key(s): {missing}."
        )
    extra = sorted(set(payload.keys()) - allowed)
    if extra:
        raise DatasetSchemaValidationError(
            f"Historical document metadata contains unexpected top-level key(s): {extra}."
        )
    if payload["schema_version"] != HISTORICAL_DOC_META_SCHEMA_VERSION:
        raise DatasetSchemaValidationError(
            f"Expected schema_version={HISTORICAL_DOC_META_SCHEMA_VERSION!r}; "
            f"got {payload['schema_version']!r}."
        )
    if payload["profile_id"] != "ar_historical_print":
        raise DatasetSchemaValidationError(
            f"Expected profile_id='ar_historical_print'; got {payload['profile_id']!r}."
        )
    _req_non_empty_str(payload["experiment_kind"], "experiment_kind")
    if not isinstance(payload["warning"], str):
        raise DatasetSchemaValidationError("warning must be a string.")

    raw_docs = payload["documents"]
    if not isinstance(raw_docs, dict) or not raw_docs:
        raise DatasetSchemaValidationError("documents must be a non-empty JSON object.")

    parsed: dict[str, HistoricalDocumentMetadataRecord] = {}
    for doc_key, doc_raw in raw_docs.items():
        parsed[str(doc_key)] = HistoricalDocumentMetadataRecord.from_dict(str(doc_key), doc_raw)

    if manifest_document_ids is not None:
        missing_docs = sorted({str(d) for d in manifest_document_ids} - set(parsed.keys()))
        if missing_docs:
            raise DatasetSchemaValidationError(
                "Manifest document(s) lack recorded historical metadata (period/typeface/damage/policy): "
                f"{missing_docs}."
            )

    return parsed


def load_and_validate_historical_document_metadata(
    path: str | Path,
    *,
    manifest_document_ids: Iterable[str] | None = None,
) -> dict[str, HistoricalDocumentMetadataRecord]:
    """Load a JSON file from disk and validate it as ``p08_historical_document_metadata_v1``."""
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise DatasetSchemaValidationError(f"Historical document metadata file not found: '{resolved}'.")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetSchemaValidationError(
            f"Failed to parse historical document metadata '{resolved}': {exc}"
        ) from exc
    return validate_historical_document_metadata(
        payload, manifest_document_ids=manifest_document_ids
    )


def summarize_historical_metadata(
    records: dict[str, HistoricalDocumentMetadataRecord],
) -> dict[str, Any]:
    """Build distribution counts across printing periods, regions, typefaces, and damage levels."""
    return {
        "schema_version": HISTORICAL_DOC_META_SCHEMA_VERSION,
        "document_count": len(records),
        "by_printing_period": dict(sorted(Counter(r.printing_period for r in records.values()).items())),
        "by_printing_region": dict(sorted(Counter(r.printing_region for r in records.values()).items())),
        "by_typeface_or_print_style": dict(
            sorted(Counter(r.typeface_or_print_style for r in records.values()).items())
        ),
        "by_print_technology": dict(sorted(Counter(r.print_technology for r in records.values()).items())),
        "by_scan_quality": dict(sorted(Counter(r.scan_quality for r in records.values()).items())),
        "by_damage_level": dict(sorted(Counter(r.damage_level for r in records.values()).items())),
        "by_policy_approval_status": dict(
            sorted(Counter(r.policy_approval_status for r in records.values()).items())
        ),
    }


def audit_arabic_script_language_indicators(
    text: str,
    *,
    declared_language_code: str,
) -> dict[str, Any]:
    """Inspect Arabic-script text for Ottoman/Persian/Urdu vs. historical Arabic markers.

    Never infers ``language_code == 'ar'`` from script alone: absence of non-Arabic
    indicator letters only removes one positive signal and still requires metadata proof.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str; got {type(text).__name__}.")
    non_ar = sorted({ch for ch in text if ch in ARABIC_SCRIPT_NON_ARABIC_INDICATOR_CHARS})
    hist_markers = sorted(
        {
            ch
            for ch in text
            if ch in ARABIC_HISTORICAL_ARCHAIC_LETTERS
            or ch in ARABIC_HISTORICAL_RUBRIC_SYMBOLS
            or ch == "\u0670"
        }
    )

    warnings: list[str] = []
    if declared_language_code == "ar" and non_ar:
        warnings.append(
            "Text declared as language_code='ar' contains Ottoman/Persian/Urdu indicator "
            f"character(s) {non_ar}; verify whether the sample belongs to 'ota', 'fa', or 'ur'."
        )
    if not non_ar and declared_language_code == "ar":
        warnings.append(
            "Script-only check cannot prove language_code='ar': Ottoman/Persian lines without "
            "پ/چ/ژ/گ/ڭ still require catalog/edition metadata verification."
        )

    return {
        "declared_language_code": declared_language_code,
        "contains_non_arabic_script_indicators": bool(non_ar),
        "indicator_chars": non_ar,
        "contains_historical_arabic_markers": bool(hist_markers),
        "historical_markers": hist_markers,
        "requires_metadata_verification": True,
        "warnings": warnings,
    }
