"""Ottoman Turkish handwritten (HTR) metadata validation, style-scope gate, and summary (P10)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re
from typing import Any

from src.datasets.exceptions import DatasetGovernanceError, DatasetSchemaValidationError
from src.datasets.schemas import load_dataset_schema

OTTOMAN_HTR_DOC_META_SCHEMA_VERSION = "p10_ottoman_htr_document_metadata_v1"
OTTOMAN_HTR_DOC_META_SCHEMA_FILE = "ottoman_htr_document_metadata.schema.json"
OTTOMAN_HTR_LINE_META_SCHEMA_VERSION = "p10_ottoman_htr_line_metadata_v1"
OTTOMAN_HTR_LINE_META_SCHEMA_FILE = "ottoman_htr_line_metadata.schema.json"

ALLOWED_OTTOMAN_HTR_STYLES: frozenset[str] = frozenset(
    {
        "ottoman_rika",
        "ottoman_nesih",
        "ottoman_talik",
        "ottoman_divani",
        "ottoman_siyakat",
        "unverified_ottoman_style",
    }
)
_ALLOWED_DOC_KNOWN_STYLES = ALLOWED_OTTOMAN_HTR_STYLES | {"unknown"}
_FORBIDDEN_ARABIC_STYLE_ALIASES: frozenset[str] = frozenset(
    {"ar_ruqah", "ruqah", "ruq'ah", "ar_naskh", "ar_maghrebi", "ar_thuluth", "ar_kufic"}
)
_VALID_DECISION_STATUSES = frozenset(
    {
        "pending_reviewer",
        "approved_by_paleographic_reviewer",
        "rejected",
        "not_applicable_synthetic_pipeline_validation",
    }
)
_VALID_WRITER_CONFIDENCE = frozenset({"verified_by_source", "reviewer_attributed", "unknown"})
_VALID_ACCESS_POLICIES = frozenset({"public_open", "local_research_only", "private_access_controlled"})
_VALID_SPLITS = frozenset({"train", "val", "test", "excluded", None})
_VALID_LEGIBILITY = frozenset({"clear", "partly_legible", "difficult"})
_VALID_TRANSCRIPTION_CONFIDENCE = frozenset({"high", "medium", "low"})

_PSEUDONYMOUS_WRITER_RE = re.compile(r"^(writer_[a-z0-9_]+|unknown)$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_GUESSED_PLACEHOLDERS = frozenset(
    {"assumed", "guessed", "guess", "tbd", "n/a", "na", "none", "maybe", "probably", "?", "??", "???"}
)


def _req_non_empty_str(val: Any, ctx: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise DatasetSchemaValidationError(f"{ctx} must be a non-empty string; got {val!r}.")
    return val.strip()


def _reject_guessed_metadata(val: str, ctx: str) -> str:
    clean = _req_non_empty_str(val, ctx)
    lower = clean.lower()
    if lower in _GUESSED_PLACEHOLDERS or "assumed" in lower or "guessed" in lower:
        raise DatasetSchemaValidationError(
            f"{ctx} contains disallowed placeholder/guessed value {val!r}; record reliable provenance or literal 'unknown'."
        )
    return clean


def _reject_arabic_style_name(style: str, ctx: str) -> None:
    lower = style.strip().lower()
    if lower in _FORBIDDEN_ARABIC_STYLE_ALIASES or lower.startswith("ar_"):
        raise DatasetSchemaValidationError(
            f"{ctx}={style!r} is an Arabic handwriting label. Ottoman Rik'a ('ottoman_rika') "
            "and Arabic Ruq'ah ('ar_ruqah') are NOT equivalent and must never be merged."
        )


def _validate_iso_date_or_none(val: Any, ctx: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str) or not _ISO_DATE_RE.match(val):
        raise DatasetSchemaValidationError(f"{ctx} must match YYYY-MM-DD or be null; got {val!r}.")
    try:
        date.fromisoformat(val)
    except ValueError as exc:
        raise DatasetSchemaValidationError(f"{ctx} is not a valid calendar date: {val!r}.") from exc
    return val


@dataclass(frozen=True)
class StyleScopeDecision:
    """Paleographic reviewer decision fixing the single target Ottoman HTR style scope."""

    target_style: str
    terminology_note: str
    decision_status: str
    reviewer_id: str | None
    decision_date: str | None
    evidence_notes: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON dictionary."""
        return {
            "target_style": self.target_style,
            "terminology_note": self.terminology_note,
            "decision_status": self.decision_status,
            "reviewer_id": self.reviewer_id,
            "decision_date": self.decision_date,
            "evidence_notes": self.evidence_notes,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> StyleScopeDecision:
        """Validate and construct a ``StyleScopeDecision``."""
        if not isinstance(raw, dict):
            raise DatasetSchemaValidationError("style_scope_decision must be a JSON object.")
        schema = load_dataset_schema(OTTOMAN_HTR_DOC_META_SCHEMA_FILE)
        sec_def = schema["$defs"]["style_scope_decision"]
        required = set(sec_def["required"])
        allowed = set(sec_def["properties"].keys())
        missing = sorted(required - set(raw.keys()))
        if missing:
            raise DatasetSchemaValidationError(
                f"style_scope_decision missing required key(s): {missing}."
            )
        extra = sorted(set(raw.keys()) - allowed)
        if extra:
            raise DatasetSchemaValidationError(
                f"style_scope_decision contains unexpected key(s): {extra}."
            )

        target_style = _req_non_empty_str(raw["target_style"], "style_scope_decision.target_style")
        _reject_arabic_style_name(target_style, "style_scope_decision.target_style")
        if target_style not in ALLOWED_OTTOMAN_HTR_STYLES:
            raise DatasetSchemaValidationError(
                f"style_scope_decision.target_style={target_style!r} must be one of {sorted(ALLOWED_OTTOMAN_HTR_STYLES)}."
            )
        terminology_note = _req_non_empty_str(
            raw["terminology_note"], "style_scope_decision.terminology_note"
        )
        decision_status = _req_non_empty_str(
            raw["decision_status"], "style_scope_decision.decision_status"
        )
        if decision_status not in _VALID_DECISION_STATUSES:
            raise DatasetSchemaValidationError(
                f"Invalid style_scope_decision.decision_status={decision_status!r}."
            )
        reviewer_id = raw["reviewer_id"]
        if reviewer_id is not None:
            reviewer_id = _req_non_empty_str(reviewer_id, "style_scope_decision.reviewer_id")
        decision_date = _validate_iso_date_or_none(
            raw["decision_date"], "style_scope_decision.decision_date"
        )
        evidence_notes = _req_non_empty_str(
            raw["evidence_notes"], "style_scope_decision.evidence_notes"
        )
        if decision_status == "approved_by_paleographic_reviewer":
            if not reviewer_id or not decision_date:
                raise DatasetSchemaValidationError(
                    "approved_by_paleographic_reviewer requires non-null reviewer_id and decision_date."
                )
            if target_style == "unverified_ottoman_style":
                raise DatasetSchemaValidationError(
                    "Approved paleographic decision cannot use target_style='unverified_ottoman_style'."
                )
        return cls(
            target_style=target_style,
            terminology_note=terminology_note,
            decision_status=decision_status,
            reviewer_id=reviewer_id,
            decision_date=decision_date,
            evidence_notes=evidence_notes,
        )


@dataclass(frozen=True)
class OttomanHTRDocumentMetadataRecord:
    """Validated provenance, writer, style, and privacy record for one Ottoman HTR document."""

    document_id: str
    source_id: str
    profile_id: str
    language_code: str
    script_code: str
    writer_id: str
    writer_identity_confidence: str
    period: str
    region: str
    document_type: str
    pen_ink: str
    writing_quality: str
    known_style: str
    style_verified: bool
    contains_personal_data: bool
    access_control_policy: str
    transcription_policy_id: str
    font_file: str | None = None
    split: str | None = None
    experiment_kind: str | None = None
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to JSON dictionary."""
        payload: dict[str, Any] = {
            "document_id": self.document_id,
            "source_id": self.source_id,
            "profile_id": self.profile_id,
            "language_code": self.language_code,
            "script_code": self.script_code,
            "writer_id": self.writer_id,
            "writer_identity_confidence": self.writer_identity_confidence,
            "period": self.period,
            "region": self.region,
            "document_type": self.document_type,
            "pen_ink": self.pen_ink,
            "writing_quality": self.writing_quality,
            "known_style": self.known_style,
            "style_verified": self.style_verified,
            "contains_personal_data": self.contains_personal_data,
            "access_control_policy": self.access_control_policy,
            "transcription_policy_id": self.transcription_policy_id,
        }
        if self.font_file is not None:
            payload["font_file"] = self.font_file
        if self.split is not None:
            payload["split"] = self.split
        if self.experiment_kind is not None:
            payload["experiment_kind"] = self.experiment_kind
        if self.notes is not None:
            payload["notes"] = self.notes
        return payload

    @classmethod
    def from_dict(cls, doc_key: str, raw: dict[str, Any]) -> OttomanHTRDocumentMetadataRecord:
        """Validate and construct an ``OttomanHTRDocumentMetadataRecord``."""
        if not isinstance(raw, dict):
            raise DatasetSchemaValidationError(f"documents[{doc_key!r}] must be an object.")
        schema = load_dataset_schema(OTTOMAN_HTR_DOC_META_SCHEMA_FILE)
        doc_def = schema["$defs"]["ottoman_htr_doc_record"]
        required = set(doc_def["required"])
        allowed = set(doc_def["properties"].keys())

        missing = sorted(required - set(raw.keys()))
        if missing:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}] missing required Ottoman HTR metadata field(s): {missing}."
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
        if raw["profile_id"] != "ottoman_handwritten":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].profile_id must be 'ottoman_handwritten'; got {raw['profile_id']!r}."
            )
        if raw["language_code"] != "ota":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].language_code must be 'ota'; got {raw['language_code']!r}."
            )
        if raw["script_code"] != "Arab":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].script_code must be 'Arab'; got {raw['script_code']!r}."
            )

        writer_id = _req_non_empty_str(raw["writer_id"], f"documents[{doc_key!r}].writer_id")
        if not _PSEUDONYMOUS_WRITER_RE.match(writer_id):
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].writer_id={writer_id!r} must be pseudonymous "
                "(matching '^writer_[a-z0-9_]+$' or literal 'unknown'); never store real personal names."
            )
        writer_conf = _req_non_empty_str(
            raw["writer_identity_confidence"], f"documents[{doc_key!r}].writer_identity_confidence"
        )
        if writer_conf not in _VALID_WRITER_CONFIDENCE:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].writer_identity_confidence invalid: {writer_conf!r}."
            )
        if writer_id == "unknown" and writer_conf != "unknown":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}] has writer_id='unknown' so writer_identity_confidence must be 'unknown'."
            )

        period = _reject_guessed_metadata(raw["period"], f"documents[{doc_key!r}].period")
        region = _reject_guessed_metadata(raw["region"], f"documents[{doc_key!r}].region")
        doc_type = _reject_guessed_metadata(raw["document_type"], f"documents[{doc_key!r}].document_type")
        pen_ink = _reject_guessed_metadata(raw["pen_ink"], f"documents[{doc_key!r}].pen_ink")
        writing_quality = _reject_guessed_metadata(
            raw["writing_quality"], f"documents[{doc_key!r}].writing_quality"
        )

        known_style = _req_non_empty_str(raw["known_style"], f"documents[{doc_key!r}].known_style")
        _reject_arabic_style_name(known_style, f"documents[{doc_key!r}].known_style")
        if known_style not in _ALLOWED_DOC_KNOWN_STYLES:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].known_style={known_style!r} must be one of {sorted(_ALLOWED_DOC_KNOWN_STYLES)}."
            )

        style_verified = raw["style_verified"]
        if not isinstance(style_verified, bool):
            raise DatasetSchemaValidationError(f"documents[{doc_key!r}].style_verified must be bool.")
        if known_style in ("unknown", "unverified_ottoman_style") and style_verified:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}] has known_style={known_style!r} and cannot set style_verified=true."
            )

        contains_personal = raw["contains_personal_data"]
        if not isinstance(contains_personal, bool):
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].contains_personal_data must be bool."
            )
        acl = _req_non_empty_str(
            raw["access_control_policy"], f"documents[{doc_key!r}].access_control_policy"
        )
        if acl not in _VALID_ACCESS_POLICIES:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].access_control_policy invalid: {acl!r}."
            )
        if contains_personal and acl == "public_open":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}] contains_personal_data=true and cannot use access_control_policy='public_open'."
            )

        if raw["transcription_policy_id"] != "ottoman_htr_diplomatic_v1":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].transcription_policy_id must be 'ottoman_htr_diplomatic_v1'; "
                f"got {raw['transcription_policy_id']!r}."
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
        notes = raw.get("notes")
        if notes is not None and not isinstance(notes, str):
            raise DatasetSchemaValidationError(f"documents[{doc_key!r}].notes must be str or null.")

        return cls(
            document_id=document_id,
            source_id=source_id,
            profile_id="ottoman_handwritten",
            language_code="ota",
            script_code="Arab",
            writer_id=writer_id,
            writer_identity_confidence=writer_conf,
            period=period,
            region=region,
            document_type=doc_type,
            pen_ink=pen_ink,
            writing_quality=writing_quality,
            known_style=known_style,
            style_verified=style_verified,
            contains_personal_data=contains_personal,
            access_control_policy=acl,
            transcription_policy_id="ottoman_htr_diplomatic_v1",
            font_file=font_file,
            split=split_val,
            experiment_kind=exp_kind,
            notes=notes,
        )


@dataclass(frozen=True)
class OttomanHTRLineMetadataRecord:
    """Validated sidecar legibility, confidence, abbreviation, and insertion record for one HTR line."""

    page_id: str
    line_id: str
    document_id: str
    legibility: str
    transcription_confidence: str
    contains_abbreviation: bool
    contains_insertion: bool
    contains_deletion: bool
    ambiguity_notes: str
    reviewer_ambiguity_flag: bool

    @property
    def composite_key(self) -> str:
        """Canonical lookup key ``'{page_id}::{line_id}'``."""
        return f"{self.page_id}::{self.line_id}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize line sidecar record to JSON dictionary."""
        return {
            "page_id": self.page_id,
            "line_id": self.line_id,
            "document_id": self.document_id,
            "legibility": self.legibility,
            "transcription_confidence": self.transcription_confidence,
            "contains_abbreviation": self.contains_abbreviation,
            "contains_insertion": self.contains_insertion,
            "contains_deletion": self.contains_deletion,
            "ambiguity_notes": self.ambiguity_notes,
            "reviewer_ambiguity_flag": self.reviewer_ambiguity_flag,
        }

    @classmethod
    def from_dict(cls, key: str, raw: dict[str, Any]) -> OttomanHTRLineMetadataRecord:
        """Validate and construct an ``OttomanHTRLineMetadataRecord``."""
        if not isinstance(raw, dict):
            raise DatasetSchemaValidationError(f"lines[{key!r}] must be an object.")
        schema = load_dataset_schema(OTTOMAN_HTR_LINE_META_SCHEMA_FILE)
        rec_def = schema["$defs"]["ottoman_htr_line_record"]
        required = set(rec_def["required"])
        allowed = set(rec_def["properties"].keys())

        missing = sorted(required - set(raw.keys()))
        if missing:
            raise DatasetSchemaValidationError(
                f"lines[{key!r}] missing required key(s): {missing}."
            )
        extra = sorted(set(raw.keys()) - allowed)
        if extra:
            raise DatasetSchemaValidationError(
                f"lines[{key!r}] contains unexpected key(s): {extra}."
            )

        page_id = _req_non_empty_str(raw["page_id"], f"lines[{key!r}].page_id")
        line_id = _req_non_empty_str(raw["line_id"], f"lines[{key!r}].line_id")
        document_id = _req_non_empty_str(raw["document_id"], f"lines[{key!r}].document_id")
        expected_key = f"{page_id}::{line_id}"
        if key != expected_key:
            raise DatasetSchemaValidationError(
                f"lines key {key!r} must match '{expected_key}'."
            )
        legibility = _req_non_empty_str(raw["legibility"], f"lines[{key!r}].legibility")
        if legibility not in _VALID_LEGIBILITY:
            raise DatasetSchemaValidationError(f"lines[{key!r}].legibility invalid: {legibility!r}.")
        conf = _req_non_empty_str(
            raw["transcription_confidence"], f"lines[{key!r}].transcription_confidence"
        )
        if conf not in _VALID_TRANSCRIPTION_CONFIDENCE:
            raise DatasetSchemaValidationError(
                f"lines[{key!r}].transcription_confidence invalid: {conf!r}."
            )

        for bfield in (
            "contains_abbreviation",
            "contains_insertion",
            "contains_deletion",
            "reviewer_ambiguity_flag",
        ):
            if not isinstance(raw[bfield], bool):
                raise DatasetSchemaValidationError(f"lines[{key!r}].{bfield} must be bool.")

        if not isinstance(raw["ambiguity_notes"], str):
            raise DatasetSchemaValidationError(f"lines[{key!r}].ambiguity_notes must be str.")

        return cls(
            page_id=page_id,
            line_id=line_id,
            document_id=document_id,
            legibility=legibility,
            transcription_confidence=conf,
            contains_abbreviation=raw["contains_abbreviation"],
            contains_insertion=raw["contains_insertion"],
            contains_deletion=raw["contains_deletion"],
            ambiguity_notes=raw["ambiguity_notes"],
            reviewer_ambiguity_flag=raw["reviewer_ambiguity_flag"],
        )


@dataclass(frozen=True)
class OttomanHTRMetadataBundle:
    """Validated top-level HTR document metadata container."""

    experiment_kind: str
    warning: str
    style_scope_decision: StyleScopeDecision
    documents: dict[str, OttomanHTRDocumentMetadataRecord]


def validate_ottoman_htr_document_metadata(
    payload: dict[str, Any],
    *,
    manifest_document_ids: Iterable[str] | None = None,
) -> OttomanHTRMetadataBundle:
    """Validate a ``p10_ottoman_htr_document_metadata_v1`` payload."""
    if not isinstance(payload, dict):
        raise DatasetSchemaValidationError("Ottoman HTR document metadata payload must be a JSON object.")

    schema = load_dataset_schema(OTTOMAN_HTR_DOC_META_SCHEMA_FILE)
    required = set(schema["required"])
    allowed = set(schema["properties"].keys())
    missing = sorted(required - set(payload.keys()))
    if missing:
        raise DatasetSchemaValidationError(
            f"Ottoman HTR document metadata missing required top-level key(s): {missing}."
        )
    extra = sorted(set(payload.keys()) - allowed)
    if extra:
        raise DatasetSchemaValidationError(
            f"Ottoman HTR document metadata contains unexpected top-level key(s): {extra}."
        )
    if payload["schema_version"] != OTTOMAN_HTR_DOC_META_SCHEMA_VERSION:
        raise DatasetSchemaValidationError(
            f"Expected schema_version={OTTOMAN_HTR_DOC_META_SCHEMA_VERSION!r}; "
            f"got {payload['schema_version']!r}."
        )
    if payload["profile_id"] != "ottoman_handwritten":
        raise DatasetSchemaValidationError(
            f"Expected profile_id='ottoman_handwritten'; got {payload['profile_id']!r}."
        )
    exp_kind = _req_non_empty_str(payload["experiment_kind"], "experiment_kind")
    if not isinstance(payload["warning"], str):
        raise DatasetSchemaValidationError("warning must be a string.")

    decision = StyleScopeDecision.from_dict(payload["style_scope_decision"])
    raw_docs = payload["documents"]
    if not isinstance(raw_docs, dict) or not raw_docs:
        raise DatasetSchemaValidationError("documents must be a non-empty JSON object.")

    parsed: dict[str, OttomanHTRDocumentMetadataRecord] = {}
    for doc_key, doc_raw in raw_docs.items():
        parsed[str(doc_key)] = OttomanHTRDocumentMetadataRecord.from_dict(str(doc_key), doc_raw)

    if manifest_document_ids is not None:
        missing_docs = sorted({str(d) for d in manifest_document_ids} - set(parsed.keys()))
        if missing_docs:
            raise DatasetSchemaValidationError(
                "Manifest document(s) lack recorded Ottoman HTR metadata "
                f"(writer/period/region/type/ink/style): {missing_docs}."
            )

    return OttomanHTRMetadataBundle(
        experiment_kind=exp_kind,
        warning=payload["warning"],
        style_scope_decision=decision,
        documents=parsed,
    )


def load_and_validate_ottoman_htr_document_metadata(
    path: str | Path,
    *,
    manifest_document_ids: Iterable[str] | None = None,
) -> OttomanHTRMetadataBundle:
    """Load and validate ``p10_ottoman_htr_document_metadata_v1`` JSON from disk."""
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise DatasetSchemaValidationError(
            f"Ottoman HTR document metadata file not found: '{resolved}'."
        )
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetSchemaValidationError(
            f"Failed to parse Ottoman HTR document metadata '{resolved}': {exc}"
        ) from exc
    return validate_ottoman_htr_document_metadata(
        payload, manifest_document_ids=manifest_document_ids
    )


def validate_ottoman_htr_line_metadata(
    payload: dict[str, Any],
) -> dict[str, OttomanHTRLineMetadataRecord]:
    """Validate a ``p10_ottoman_htr_line_metadata_v1`` sidecar payload."""
    if not isinstance(payload, dict):
        raise DatasetSchemaValidationError("Ottoman HTR line metadata payload must be a JSON object.")

    schema = load_dataset_schema(OTTOMAN_HTR_LINE_META_SCHEMA_FILE)
    required = set(schema["required"])
    allowed = set(schema["properties"].keys())
    missing = sorted(required - set(payload.keys()))
    if missing:
        raise DatasetSchemaValidationError(
            f"Ottoman HTR line metadata missing required top-level key(s): {missing}."
        )
    extra = sorted(set(payload.keys()) - allowed)
    if extra:
        raise DatasetSchemaValidationError(
            f"Ottoman HTR line metadata contains unexpected top-level key(s): {extra}."
        )
    if payload["schema_version"] != OTTOMAN_HTR_LINE_META_SCHEMA_VERSION:
        raise DatasetSchemaValidationError(
            f"Expected schema_version={OTTOMAN_HTR_LINE_META_SCHEMA_VERSION!r}; "
            f"got {payload['schema_version']!r}."
        )
    if payload["profile_id"] != "ottoman_handwritten":
        raise DatasetSchemaValidationError(
            f"Expected profile_id='ottoman_handwritten'; got {payload['profile_id']!r}."
        )
    if payload["transcription_policy_id"] != "ottoman_htr_diplomatic_v1":
        raise DatasetSchemaValidationError(
            f"Expected transcription_policy_id='ottoman_htr_diplomatic_v1'; "
            f"got {payload['transcription_policy_id']!r}."
        )

    raw_lines = payload["lines"]
    if not isinstance(raw_lines, dict) or not raw_lines:
        raise DatasetSchemaValidationError("lines must be a non-empty JSON object.")

    return {
        str(k): OttomanHTRLineMetadataRecord.from_dict(str(k), v) for k, v in raw_lines.items()
    }


def load_and_validate_ottoman_htr_line_metadata(
    path: str | Path,
) -> dict[str, OttomanHTRLineMetadataRecord]:
    """Load and validate ``p10_ottoman_htr_line_metadata_v1`` JSON from disk."""
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise DatasetSchemaValidationError(f"Ottoman HTR line metadata file not found: '{resolved}'.")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetSchemaValidationError(
            f"Failed to parse Ottoman HTR line metadata '{resolved}': {exc}"
        ) from exc
    return validate_ottoman_htr_line_metadata(payload)


def check_htr_style_scope_gate(
    bundle: OttomanHTRMetadataBundle,
    *,
    included_document_ids: Iterable[str] | None = None,
    allow_synthetic_pipeline_validation: bool = False,
) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
    """Verify paleographic style-scope approval and single-style consistency.

    Returns ``(allowed, blocking_reasons, warnings)``.
    """
    decision = bundle.style_scope_decision
    reasons: list[str] = []
    warnings: list[str] = []

    if included_document_ids is None:
        docs = list(bundle.documents.values())
    else:
        doc_ids = [str(d) for d in included_document_ids]
        missing = sorted(set(doc_ids) - set(bundle.documents.keys()))
        if missing:
            reasons.append(f"missing_htr_document_metadata:{missing}")
        docs = [bundle.documents[d] for d in doc_ids if d in bundle.documents]

    is_synth_kind = bundle.experiment_kind.startswith("synthetic_")

    if decision.decision_status == "not_applicable_synthetic_pipeline_validation":
        if not allow_synthetic_pipeline_validation:
            reasons.append(
                "style_scope_decision is synthetic-only ('not_applicable_synthetic_pipeline_validation') "
                "and cannot pass real-corpus HTR gate without explicit allow_synthetic_pipeline_validation=True."
            )
        elif not is_synth_kind:
            reasons.append(
                "not_applicable_synthetic_pipeline_validation requires experiment_kind starting with 'synthetic_'."
            )
        else:
            warnings.append(
                "SYNTHETIC_PIPELINE_VALIDATION: style_scope_decision bypassed strictly for clearly labeled "
                "synthetic pseudo-handwriting pipeline validation; NOT real Ottoman HTR."
            )
    elif decision.decision_status != "approved_by_paleographic_reviewer":
        reasons.append(
            f"htr_style_scope_not_approved:decision_status={decision.decision_status!r} "
            "(real HTR training requires 'approved_by_paleographic_reviewer')."
        )
    else:
        if decision.target_style == "unverified_ottoman_style":
            reasons.append("approved_target_style_cannot_be_unverified")
        for doc in docs:
            if doc.known_style != decision.target_style:
                reasons.append(
                    f"document_style_mismatch:{doc.document_id} has known_style={doc.known_style!r} "
                    f"!= approved target_style={decision.target_style!r}."
                )
            if not doc.style_verified:
                reasons.append(
                    f"document_style_unverified:{doc.document_id} has style_verified=false."
                )

    distinct_styles = sorted({doc.known_style for doc in docs})
    if len(distinct_styles) > 1:
        reasons.append(
            f"mixed_handwriting_styles_in_single_run:{distinct_styles} (must isolate one verified style per run)."
        )

    return len(reasons) == 0, tuple(reasons), tuple(warnings)


def enforce_htr_style_scope_gate(
    bundle: OttomanHTRMetadataBundle,
    *,
    included_document_ids: Iterable[str] | None = None,
    allow_synthetic_pipeline_validation: bool = False,
) -> tuple[str, ...]:
    """Enforce the HTR style-scope gate, raising ``DatasetGovernanceError`` when blocked."""
    ok, reasons, warnings = check_htr_style_scope_gate(
        bundle,
        included_document_ids=included_document_ids,
        allow_synthetic_pipeline_validation=allow_synthetic_pipeline_validation,
    )
    if not ok:
        raise DatasetGovernanceError(
            "Ottoman HTR style-scope gate blocked training/splitting: " + "; ".join(reasons)
        )
    return warnings


def summarize_ottoman_htr_metadata(
    bundle: OttomanHTRMetadataBundle,
    *,
    line_records: dict[str, OttomanHTRLineMetadataRecord] | None = None,
) -> dict[str, Any]:
    """Summarize validated Ottoman HTR document and optional line-level metadata."""
    docs = bundle.documents.values()
    summary: dict[str, Any] = {
        "schema_version": OTTOMAN_HTR_DOC_META_SCHEMA_VERSION,
        "experiment_kind": bundle.experiment_kind,
        "style_scope_decision": bundle.style_scope_decision.to_dict(),
        "document_count": len(bundle.documents),
        "distinct_writers": len({d.writer_id for d in docs if d.writer_id != "unknown"}),
        "unknown_writer_documents": sum(1 for d in docs if d.writer_id == "unknown"),
        "by_writer": dict(sorted(Counter(d.writer_id for d in docs).items())),
        "by_known_style": dict(sorted(Counter(d.known_style for d in docs).items())),
        "by_document_type": dict(sorted(Counter(d.document_type for d in docs).items())),
        "by_period": dict(sorted(Counter(d.period for d in docs).items())),
        "by_region": dict(sorted(Counter(d.region for d in docs).items())),
        "by_writing_quality": dict(sorted(Counter(d.writing_quality for d in docs).items())),
        "by_pen_ink": dict(sorted(Counter(d.pen_ink for d in docs).items())),
        "by_access_control_policy": dict(
            sorted(Counter(d.access_control_policy for d in docs).items())
        ),
    }
    if line_records is not None:
        recs = list(line_records.values())
        summary["line_metadata_summary"] = {
            "line_count": len(recs),
            "by_legibility": dict(sorted(Counter(r.legibility for r in recs).items())),
            "by_transcription_confidence": dict(
                sorted(Counter(r.transcription_confidence for r in recs).items())
            ),
            "contains_abbreviation_count": sum(1 for r in recs if r.contains_abbreviation),
            "contains_insertion_count": sum(1 for r in recs if r.contains_insertion),
            "contains_deletion_count": sum(1 for r in recs if r.contains_deletion),
            "reviewer_ambiguity_flag_count": sum(1 for r in recs if r.reviewer_ambiguity_flag),
        }
    return summary
