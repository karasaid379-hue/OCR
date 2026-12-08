"""Ottoman Turkish printed (matbu) document metadata validation and orthography audit (P09)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any
import unicodedata

from src.datasets.exceptions import DatasetSchemaValidationError
from src.datasets.schemas import load_dataset_schema
from src.unicode_text.arabic_unicode import OTTOMAN_PERSIAN_SPECIFIC_LETTERS

OTTOMAN_DOC_META_SCHEMA_VERSION = "p09_ottoman_print_document_metadata_v1"
OTTOMAN_DOC_META_SCHEMA_FILE = "ottoman_print_document_metadata.schema.json"

_VALID_PRINT_TECH = frozenset({"movable_type", "lithograph", "mixed_historical", "unknown"})
_VALID_DAMAGE_LEVELS = frozenset({"low", "moderate", "severe"})
_VALID_DIACRITIC_REGIMES = frozenset({"present", "partial", "absent"})
_VALID_POINTING_REGIMES = frozenset(
    {
        "classical_unpointed_kef",
        "late_ottoman_explicit_gef_nef",
        "mixed_transitional_matbu",
    }
)
_VALID_APPROVAL_STATUSES = frozenset(
    {
        "approved_by_domain_reviewer",
        "approved_synthetic_default_pending_real_corpus_review",
    }
)
_VALID_SPLITS = frozenset({"train", "val", "test", "excluded", None})
_LATIN_ALPHA_RE = re.compile(r"[A-Za-zÇçĞğİıÖöŞşÜüÂâÎîÛû]")


def _req_non_empty_str(val: Any, ctx: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise DatasetSchemaValidationError(f"{ctx} must be a non-empty string; got {val!r}.")
    return val


@dataclass(frozen=True)
class OttomanPrintDocumentMetadataRecord:
    """Validated bibliographic provenance, typeface, pointing, and policy record for one Ottoman print document."""

    document_id: str
    source_id: str
    profile_id: str
    language_code: str
    script_code: str
    language_verification_note: str
    language_mixture_note: str
    printing_period: str
    publication_or_work: str
    volume_info: str
    page_range: str
    printing_region: str
    typeface_or_print_style: str
    font_style: str
    print_technology: str
    source_edition: str
    scan_quality: str
    damage_level: str
    diacritics_regime: str
    orthographic_pointing_regime: str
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
            "language_mixture_note": self.language_mixture_note,
            "printing_period": self.printing_period,
            "publication_or_work": self.publication_or_work,
            "volume_info": self.volume_info,
            "page_range": self.page_range,
            "printing_region": self.printing_region,
            "typeface_or_print_style": self.typeface_or_print_style,
            "font_style": self.font_style,
            "print_technology": self.print_technology,
            "source_edition": self.source_edition,
            "scan_quality": self.scan_quality,
            "damage_level": self.damage_level,
            "diacritics_regime": self.diacritics_regime,
            "orthographic_pointing_regime": self.orthographic_pointing_regime,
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
    def from_dict(cls, doc_key: str, raw: dict[str, Any]) -> OttomanPrintDocumentMetadataRecord:
        """Validate and construct an ``OttomanPrintDocumentMetadataRecord`` against P09 rules."""
        if not isinstance(raw, dict):
            raise DatasetSchemaValidationError(f"documents[{doc_key!r}] must be an object.")
        schema = load_dataset_schema(OTTOMAN_DOC_META_SCHEMA_FILE)
        doc_def = schema["$defs"]["ottoman_print_doc_record"]
        required = set(doc_def["required"])
        allowed = set(doc_def["properties"].keys())

        missing = sorted(required - set(raw.keys()))
        if missing:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}] missing required Ottoman metadata field(s): {missing}."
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
        if raw["profile_id"] != "ottoman_print":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].profile_id must be 'ottoman_print'; got {raw['profile_id']!r}."
            )
        if raw["language_code"] != "ota":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].language_code must be 'ota' (Ottoman Turkish); got {raw['language_code']!r}."
            )
        if raw["script_code"] != "Arab":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].script_code must be 'Arab'; got {raw['script_code']!r}."
            )

        lang_note = _req_non_empty_str(
            raw["language_verification_note"], f"documents[{doc_key!r}].language_verification_note"
        )
        mixture_note = _req_non_empty_str(
            raw["language_mixture_note"], f"documents[{doc_key!r}].language_mixture_note"
        )
        period = _req_non_empty_str(raw["printing_period"], f"documents[{doc_key!r}].printing_period")
        publication = _req_non_empty_str(
            raw["publication_or_work"], f"documents[{doc_key!r}].publication_or_work"
        )
        volume_info = _req_non_empty_str(raw["volume_info"], f"documents[{doc_key!r}].volume_info")
        page_range = _req_non_empty_str(raw["page_range"], f"documents[{doc_key!r}].page_range")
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
        pointing_regime = raw["orthographic_pointing_regime"]
        if pointing_regime not in _VALID_POINTING_REGIMES:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].orthographic_pointing_regime invalid: {pointing_regime!r}."
            )
        if raw["editorial_transcription_policy_id"] != "ottoman_diplomatic_v1":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].editorial_transcription_policy_id must be "
                f"'ottoman_diplomatic_v1'; got {raw['editorial_transcription_policy_id']!r}."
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
            profile_id="ottoman_print",
            language_code="ota",
            script_code="Arab",
            language_verification_note=lang_note,
            language_mixture_note=mixture_note,
            printing_period=period,
            publication_or_work=publication,
            volume_info=volume_info,
            page_range=page_range,
            printing_region=region,
            typeface_or_print_style=typeface,
            font_style=font_style,
            print_technology=print_tech,
            source_edition=source_edition,
            scan_quality=scan_quality,
            damage_level=damage_level,
            diacritics_regime=diac_regime,
            orthographic_pointing_regime=pointing_regime,
            editorial_transcription_policy_id="ottoman_diplomatic_v1",
            policy_approval_status=policy_status,
            has_marginalia_or_handwritten_notes=has_marg,
            marginalia_separation_policy=marg_policy,
            font_file=font_file,
            split=split_val,
            experiment_kind=exp_kind,
        )


def validate_ottoman_document_metadata(
    payload: dict[str, Any],
    *,
    manifest_document_ids: Iterable[str] | None = None,
) -> dict[str, OttomanPrintDocumentMetadataRecord]:
    """Validate a ``p09_ottoman_print_document_metadata_v1`` payload and verify document coverage."""
    if not isinstance(payload, dict):
        raise DatasetSchemaValidationError("Ottoman document metadata payload must be a JSON object.")

    schema = load_dataset_schema(OTTOMAN_DOC_META_SCHEMA_FILE)
    required = set(schema["required"])
    allowed = set(schema["properties"].keys())
    missing = sorted(required - set(payload.keys()))
    if missing:
        raise DatasetSchemaValidationError(
            f"Ottoman document metadata missing required top-level key(s): {missing}."
        )
    extra = sorted(set(payload.keys()) - allowed)
    if extra:
        raise DatasetSchemaValidationError(
            f"Ottoman document metadata contains unexpected top-level key(s): {extra}."
        )
    if payload["schema_version"] != OTTOMAN_DOC_META_SCHEMA_VERSION:
        raise DatasetSchemaValidationError(
            f"Expected schema_version={OTTOMAN_DOC_META_SCHEMA_VERSION!r}; "
            f"got {payload['schema_version']!r}."
        )
    if payload["profile_id"] != "ottoman_print":
        raise DatasetSchemaValidationError(
            f"Expected profile_id='ottoman_print'; got {payload['profile_id']!r}."
        )
    _req_non_empty_str(payload["experiment_kind"], "experiment_kind")
    if not isinstance(payload["warning"], str):
        raise DatasetSchemaValidationError("warning must be a string.")

    raw_docs = payload["documents"]
    if not isinstance(raw_docs, dict) or not raw_docs:
        raise DatasetSchemaValidationError("documents must be a non-empty JSON object.")

    parsed: dict[str, OttomanPrintDocumentMetadataRecord] = {}
    for doc_key, doc_raw in raw_docs.items():
        parsed[str(doc_key)] = OttomanPrintDocumentMetadataRecord.from_dict(str(doc_key), doc_raw)

    if manifest_document_ids is not None:
        missing_docs = sorted({str(d) for d in manifest_document_ids} - set(parsed.keys()))
        if missing_docs:
            raise DatasetSchemaValidationError(
                "Manifest document(s) lack recorded Ottoman metadata (period/publication/volume/typeface/pointing): "
                f"{missing_docs}."
            )

    return parsed


def load_and_validate_ottoman_document_metadata(
    path: str | Path,
    *,
    manifest_document_ids: Iterable[str] | None = None,
) -> dict[str, OttomanPrintDocumentMetadataRecord]:
    """Load a JSON file from disk and validate it as ``p09_ottoman_print_document_metadata_v1``."""
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise DatasetSchemaValidationError(f"Ottoman document metadata file not found: '{resolved}'.")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetSchemaValidationError(
            f"Failed to parse Ottoman document metadata '{resolved}': {exc}"
        ) from exc
    return validate_ottoman_document_metadata(
        payload, manifest_document_ids=manifest_document_ids
    )


def summarize_ottoman_metadata(
    records: dict[str, OttomanPrintDocumentMetadataRecord],
) -> dict[str, Any]:
    """Build distribution counts across Ottoman printing periods, works, typefaces, pointing regimes, and damage."""
    return {
        "schema_version": OTTOMAN_DOC_META_SCHEMA_VERSION,
        "document_count": len(records),
        "by_printing_period": dict(sorted(Counter(r.printing_period for r in records.values()).items())),
        "by_publication_or_work": dict(sorted(Counter(r.publication_or_work for r in records.values()).items())),
        "by_printing_region": dict(sorted(Counter(r.printing_region for r in records.values()).items())),
        "by_typeface_or_print_style": dict(
            sorted(Counter(r.typeface_or_print_style for r in records.values()).items())
        ),
        "by_print_technology": dict(sorted(Counter(r.print_technology for r in records.values()).items())),
        "by_orthographic_pointing_regime": dict(
            sorted(Counter(r.orthographic_pointing_regime for r in records.values()).items())
        ),
        "by_scan_quality": dict(sorted(Counter(r.scan_quality for r in records.values()).items())),
        "by_damage_level": dict(sorted(Counter(r.damage_level for r in records.values()).items())),
        "by_policy_approval_status": dict(
            sorted(Counter(r.policy_approval_status for r in records.values()).items())
        ),
    }


def audit_ottoman_orthography_and_encoding(
    text: str,
    *,
    declared_language_code: str = "ota",
) -> dict[str, Any]:
    """Audit Ottoman Turkish text for NFC status, encoding traps, variant mixing, and Latin leakage."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str; got {type(text).__name__}.")

    nfc_text = unicodedata.normalize("NFC", text)
    is_nfc = text == nfc_text
    ottoman_markers = sorted({ch for ch in text if ch in OTTOMAN_PERSIAN_SPECIFIC_LETTERS})
    has_heh_goal_hamza_trap = ("\u06c1\u0654" in text) or ("\u06c2" in text) or ("\u06c2" in nfc_text)
    mixed_kef = ("\u0643" in text) and ("\u06a9" in text)
    mixed_ye = ("\u06cc" in text) and ("\u064a" in text)
    mixed_izafet_he = ("\u06c0" in text) and ("\u0647\u0654" in text)
    latin_chars = sorted(set(_LATIN_ALPHA_RE.findall(text)))

    warnings: list[str] = []
    if not is_nfc:
        warnings.append(
            "Text differs from canonical Unicode NFC (for example decomposed alef+hamza or combining order)."
        )
    if has_heh_goal_hamza_trap:
        warnings.append(
            "Detected U+06C1 + U+0654 or U+06C2 (ۂ), which lies outside ottoman_arabic_print_v1; "
            "encode izafet he-hamza as U+06C0 (ۀ) or U+0647 + U+0654 (هٔ)."
        )
    if mixed_kef:
        warnings.append("Line mixes Arabic kaf (ك U+0643) and Keheh (ک U+06A9) code points.")
    if mixed_ye:
        warnings.append("Line mixes Farsi/Ottoman yeh (ی U+06CC) and Arabic yeh (ي U+064A) code points.")
    if mixed_izafet_he:
        warnings.append("Line mixes precomposed ۀ (U+06C0) and هٔ (U+0647+U+0654).")
    if latin_chars:
        warnings.append(
            f"Text contains Latin alphabetic characters {latin_chars}; ottoman_print outputs Ottoman script, not Latin transliteration."
        )
    if declared_language_code == "ota" and not ottoman_markers:
        warnings.append(
            "Line contains no Ottoman-exclusive letters (پ چ ژ گ ڭ ک ی ۀ ہ ھ); language='ota' must still rely on verified document metadata rather than script heuristics."
        )

    return {
        "declared_language_code": declared_language_code,
        "is_nfc": is_nfc,
        "ottoman_specific_letters": ottoman_markers,
        "has_heh_goal_hamza_trap": has_heh_goal_hamza_trap,
        "mixed_kef_variants": mixed_kef,
        "mixed_ye_variants": mixed_ye,
        "mixed_izafet_he_variants": mixed_izafet_he,
        "contains_latin_alphabetic_chars": bool(latin_chars),
        "latin_alphabetic_chars": latin_chars,
        "requires_metadata_verification": True,
        "warnings": warnings,
    }
