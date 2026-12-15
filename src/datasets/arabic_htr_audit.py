"""Arabic handwritten (HTR) metadata validation, style-scope gate, and support classification (P11)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re
from typing import Any

from src.datasets.exceptions import DatasetGovernanceError, DatasetSchemaValidationError
from src.datasets.schemas import load_dataset_schema
from src.unicode_text.arabic_unicode import (
    ARABIC_HISTORICAL_ARCHAIC_LETTERS,
    ARABIC_SCRIPT_NON_ARABIC_INDICATOR_CHARS,
    audit_arabic_combining_sequences,
)

ARABIC_HTR_DOC_META_SCHEMA_VERSION = "p11_ar_htr_document_metadata_v1"
ARABIC_HTR_DOC_META_SCHEMA_FILE = "ar_htr_document_metadata.schema.json"
ARABIC_HTR_LINE_META_SCHEMA_VERSION = "p11_ar_htr_line_metadata_v1"
ARABIC_HTR_LINE_META_SCHEMA_FILE = "ar_htr_line_metadata.schema.json"

ALLOWED_ARABIC_HTR_STYLES: tuple[str, ...] = (
    "ar_naskh",
    "ar_ruqah",
    "ar_maghrebi",
    "ar_thuluth",
    "ar_kufic",
    "unverified_arabic_style",
)
_ALLOWED_ARABIC_STYLE_SET = frozenset(ALLOWED_ARABIC_HTR_STYLES)
_ALLOWED_DOC_KNOWN_STYLES = _ALLOWED_ARABIC_STYLE_SET | {"unknown"}

_FORBIDDEN_OTTOMAN_STYLE_ALIASES: frozenset[str] = frozenset(
    {
        "ottoman_rika",
        "ottoman_nesih",
        "ottoman_talik",
        "ottoman_divani",
        "ottoman_siyakat",
        "unverified_ottoman_style",
        "rika",
        "rik'a",
        "ota_rika",
    }
)
_VALID_STYLE_POLICIES = frozenset({"single_verified_style", "stratified_multi_style"})
_VALID_DECISION_STATUSES = frozenset(
    {
        "pending_reviewer",
        "approved_by_paleographic_reviewer",
        "rejected",
        "not_applicable_synthetic_pipeline_validation",
    }
)
_VALID_WRITER_CONFIDENCE = frozenset({"verified_by_source", "reviewer_attributed", "unknown"})
_VALID_STYLE_EVIDENCE_SOURCES = frozenset(
    {
        "colophon_or_catalog",
        "multi_folio_paleographic_review",
        "single_sample_ambiguous",
        "synthetic_simulation",
        "unknown",
    }
)
_VALID_ACCESS_POLICIES = frozenset({"public_open", "local_research_only", "private_access_controlled"})
_VALID_SPLITS = frozenset({"train", "val", "test", "excluded", None})
_VALID_LEGIBILITY = frozenset({"clear", "partly_legible", "difficult"})
_VALID_TRANSCRIPTION_CONFIDENCE = frozenset({"high", "medium", "low"})
_VALID_DISPUTE_STATUSES = frozenset({"none", "disputed_pending_adjudication", "adjudicated"})

DEFAULT_STYLE_SUPPORT_THRESHOLDS: dict[str, int] = {
    "min_distinct_writers_for_supported": 3,
    "min_train_lines_for_supported": 300,
    "min_heldout_eval_lines_for_supported": 50,
    "min_samples_for_style_verification": 2,
}

_PSEUDONYMOUS_WRITER_RE = re.compile(r"^(writer_[a-z0-9_]+|unknown)$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_LATIN_ALPHA_RE = re.compile(r"[A-Za-z]")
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


def _reject_ottoman_style_name(style: str, ctx: str) -> None:
    lower = style.strip().lower()
    if lower in _FORBIDDEN_OTTOMAN_STYLE_ALIASES or lower.startswith("ottoman_") or lower.startswith("ota_"):
        raise DatasetSchemaValidationError(
            f"{ctx}={style!r} is an Ottoman handwriting label. Arabic Ruq'ah ('ar_ruqah') "
            "and Ottoman Rik'a ('ottoman_rika') are NOT equivalent and must never be merged."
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


def audit_arabic_htr_text(text_raw: str) -> dict[str, Any]:
    """Audit ``text_raw`` for NFC combining order, non-Arabic indicator letters, and manuscript features."""
    if not isinstance(text_raw, str):
        raise TypeError(f"text_raw must be a str; got {type(text_raw).__name__}.")
    comb = audit_arabic_combining_sequences(text_raw)
    non_arabic_chars = sorted({ch for ch in text_raw if ch in ARABIC_SCRIPT_NON_ARABIC_INDICATOR_CHARS})
    maghrebi_chars = sorted({ch for ch in text_raw if ch in ("ڢ", "ڧ")})
    dotless_rasm_chars = sorted({ch for ch in text_raw if ch in ("ٮ", "ٯ", "ں")})
    archaic_chars = sorted({ch for ch in text_raw if ch in ARABIC_HISTORICAL_ARCHAIC_LETTERS})
    contains_latin_alpha = bool(_LATIN_ALPHA_RE.search(text_raw))
    return {
        "is_nfc": comb.is_nfc,
        "has_harakat": comb.has_harakat,
        "has_tatweel": comb.has_tatweel,
        "combining_issues": [iss.kind for iss in comb.issues],
        "non_arabic_indicator_chars": non_arabic_chars,
        "contains_latin_alphabetic_chars": contains_latin_alpha,
        "maghrebi_pointing_chars": maghrebi_chars,
        "dotless_rasm_chars": dotless_rasm_chars,
        "archaic_chars": archaic_chars,
    }


@dataclass(frozen=True)
class ArabicHTRStyleScopeDecision:
    """Paleographic reviewer decision governing allowed Arabic HTR styles in a dataset/run."""

    style_policy: str
    primary_target_style: str
    included_styles: tuple[str, ...]
    terminology_note: str
    decision_status: str
    reviewer_id: str | None
    decision_date: str | None
    evidence_notes: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON dictionary."""
        return {
            "style_policy": self.style_policy,
            "primary_target_style": self.primary_target_style,
            "included_styles": list(self.included_styles),
            "terminology_note": self.terminology_note,
            "decision_status": self.decision_status,
            "reviewer_id": self.reviewer_id,
            "decision_date": self.decision_date,
            "evidence_notes": self.evidence_notes,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ArabicHTRStyleScopeDecision:
        """Validate and construct an ``ArabicHTRStyleScopeDecision``."""
        if not isinstance(raw, dict):
            raise DatasetSchemaValidationError("style_scope_decision must be a JSON object.")
        schema = load_dataset_schema(ARABIC_HTR_DOC_META_SCHEMA_FILE)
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

        style_policy = _req_non_empty_str(raw["style_policy"], "style_scope_decision.style_policy")
        if style_policy not in _VALID_STYLE_POLICIES:
            raise DatasetSchemaValidationError(
                f"Invalid style_scope_decision.style_policy={style_policy!r}."
            )

        primary = _req_non_empty_str(
            raw["primary_target_style"], "style_scope_decision.primary_target_style"
        )
        _reject_ottoman_style_name(primary, "style_scope_decision.primary_target_style")
        if primary not in _ALLOWED_ARABIC_STYLE_SET:
            raise DatasetSchemaValidationError(
                f"style_scope_decision.primary_target_style={primary!r} must be one of {list(ALLOWED_ARABIC_HTR_STYLES)}."
            )

        inc_raw = raw["included_styles"]
        if not isinstance(inc_raw, list) or not inc_raw:
            raise DatasetSchemaValidationError(
                "style_scope_decision.included_styles must be a non-empty list."
            )
        included_list: list[str] = []
        for idx, item in enumerate(inc_raw):
            st = _req_non_empty_str(item, f"style_scope_decision.included_styles[{idx}]")
            _reject_ottoman_style_name(st, f"style_scope_decision.included_styles[{idx}]")
            if st not in _ALLOWED_ARABIC_STYLE_SET:
                raise DatasetSchemaValidationError(
                    f"style_scope_decision.included_styles[{idx}]={st!r} must be one of {list(ALLOWED_ARABIC_HTR_STYLES)}."
                )
            included_list.append(st)
        included_styles = tuple(dict.fromkeys(included_list))
        if primary not in included_styles:
            raise DatasetSchemaValidationError(
                f"primary_target_style={primary!r} must appear in included_styles={list(included_styles)}."
            )
        if style_policy == "single_verified_style" and len(included_styles) != 1:
            raise DatasetSchemaValidationError(
                "style_policy='single_verified_style' requires exactly 1 entry in included_styles."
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
            if primary == "unverified_arabic_style" or "unverified_arabic_style" in included_styles:
                raise DatasetSchemaValidationError(
                    "Approved paleographic decision cannot target 'unverified_arabic_style'."
                )

        return cls(
            style_policy=style_policy,
            primary_target_style=primary,
            included_styles=included_styles,
            terminology_note=terminology_note,
            decision_status=decision_status,
            reviewer_id=reviewer_id,
            decision_date=decision_date,
            evidence_notes=evidence_notes,
        )


@dataclass(frozen=True)
class ArabicHTRDocumentMetadataRecord:
    """Validated provenance, source-tradition, writer, style, and privacy record for an Arabic HTR document."""

    document_id: str
    source_id: str
    profile_id: str
    language_code: str
    script_code: str
    writer_id: str
    writer_identity_confidence: str
    period: str
    region: str
    source_tradition: str
    manuscript_type: str
    scan_quality: str
    pen_ink: str
    writing_quality: str
    known_style: str
    style_verified: bool
    style_sample_count_inspected: int
    style_evidence_source: str
    language_verification_note: str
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
            "source_tradition": self.source_tradition,
            "manuscript_type": self.manuscript_type,
            "scan_quality": self.scan_quality,
            "pen_ink": self.pen_ink,
            "writing_quality": self.writing_quality,
            "known_style": self.known_style,
            "style_verified": self.style_verified,
            "style_sample_count_inspected": self.style_sample_count_inspected,
            "style_evidence_source": self.style_evidence_source,
            "language_verification_note": self.language_verification_note,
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
    def from_dict(cls, doc_key: str, raw: dict[str, Any]) -> ArabicHTRDocumentMetadataRecord:
        """Validate and construct an ``ArabicHTRDocumentMetadataRecord``."""
        if not isinstance(raw, dict):
            raise DatasetSchemaValidationError(f"documents[{doc_key!r}] must be an object.")
        schema = load_dataset_schema(ARABIC_HTR_DOC_META_SCHEMA_FILE)
        doc_def = schema["$defs"]["ar_htr_doc_record"]
        required = set(doc_def["required"])
        allowed = set(doc_def["properties"].keys())

        missing = sorted(required - set(raw.keys()))
        if missing:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}] missing required Arabic HTR metadata field(s): {missing}."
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
        if raw["profile_id"] != "ar_handwritten":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].profile_id must be 'ar_handwritten'; got {raw['profile_id']!r}."
            )
        if raw["language_code"] != "ar":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].language_code must be 'ar'; got {raw['language_code']!r}."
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
        source_tradition = _reject_guessed_metadata(
            raw["source_tradition"], f"documents[{doc_key!r}].source_tradition"
        )
        manuscript_type = _reject_guessed_metadata(
            raw["manuscript_type"], f"documents[{doc_key!r}].manuscript_type"
        )
        scan_quality = _reject_guessed_metadata(
            raw["scan_quality"], f"documents[{doc_key!r}].scan_quality"
        )
        pen_ink = _reject_guessed_metadata(raw["pen_ink"], f"documents[{doc_key!r}].pen_ink")
        writing_quality = _reject_guessed_metadata(
            raw["writing_quality"], f"documents[{doc_key!r}].writing_quality"
        )
        lang_note = _req_non_empty_str(
            raw["language_verification_note"], f"documents[{doc_key!r}].language_verification_note"
        )

        known_style = _req_non_empty_str(raw["known_style"], f"documents[{doc_key!r}].known_style")
        _reject_ottoman_style_name(known_style, f"documents[{doc_key!r}].known_style")
        if known_style not in _ALLOWED_DOC_KNOWN_STYLES:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].known_style={known_style!r} must be one of {sorted(_ALLOWED_DOC_KNOWN_STYLES)}."
            )

        style_verified = raw["style_verified"]
        if not isinstance(style_verified, bool):
            raise DatasetSchemaValidationError(f"documents[{doc_key!r}].style_verified must be bool.")

        sample_cnt = raw["style_sample_count_inspected"]
        if isinstance(sample_cnt, bool) or not isinstance(sample_cnt, int) or sample_cnt < 0:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].style_sample_count_inspected must be a non-negative integer."
            )
        evidence_src = _req_non_empty_str(
            raw["style_evidence_source"], f"documents[{doc_key!r}].style_evidence_source"
        )
        if evidence_src not in _VALID_STYLE_EVIDENCE_SOURCES:
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].style_evidence_source invalid: {evidence_src!r}."
            )

        if style_verified:
            if known_style in ("unknown", "unverified_arabic_style"):
                raise DatasetSchemaValidationError(
                    f"documents[{doc_key!r}] has known_style={known_style!r} and cannot set style_verified=true."
                )
            if evidence_src in ("single_sample_ambiguous", "synthetic_simulation", "unknown"):
                raise DatasetSchemaValidationError(
                    f"documents[{doc_key!r}] cannot set style_verified=true with "
                    f"style_evidence_source={evidence_src!r}; do not infer style from one ambiguous sample or synthetic fixture."
                )
            min_samples = DEFAULT_STYLE_SUPPORT_THRESHOLDS["min_samples_for_style_verification"]
            if evidence_src == "multi_folio_paleographic_review" and sample_cnt < min_samples:
                raise DatasetSchemaValidationError(
                    f"documents[{doc_key!r}] sets style_verified=true with only "
                    f"style_sample_count_inspected={sample_cnt} (< {min_samples}); "
                    "do not infer a handwriting style from a single sample."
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

        if raw["transcription_policy_id"] != "ar_htr_diplomatic_v1":
            raise DatasetSchemaValidationError(
                f"documents[{doc_key!r}].transcription_policy_id must be 'ar_htr_diplomatic_v1'; "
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
            profile_id="ar_handwritten",
            language_code="ar",
            script_code="Arab",
            writer_id=writer_id,
            writer_identity_confidence=writer_conf,
            period=period,
            region=region,
            source_tradition=source_tradition,
            manuscript_type=manuscript_type,
            scan_quality=scan_quality,
            pen_ink=pen_ink,
            writing_quality=writing_quality,
            known_style=known_style,
            style_verified=style_verified,
            style_sample_count_inspected=sample_cnt,
            style_evidence_source=evidence_src,
            language_verification_note=lang_note,
            contains_personal_data=contains_personal,
            access_control_policy=acl,
            transcription_policy_id="ar_htr_diplomatic_v1",
            font_file=font_file,
            split=split_val,
            experiment_kind=exp_kind,
            notes=notes,
        )


@dataclass(frozen=True)
class ArabicHTRLineMetadataRecord:
    """Validated sidecar legibility, confidence, and disputed ground-truth record for one Arabic HTR line."""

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
    dispute_status: str
    disputed_candidate_readings: tuple[str, ...]
    adjudication_notes: str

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
            "dispute_status": self.dispute_status,
            "disputed_candidate_readings": list(self.disputed_candidate_readings),
            "adjudication_notes": self.adjudication_notes,
        }

    @classmethod
    def from_dict(cls, key: str, raw: dict[str, Any]) -> ArabicHTRLineMetadataRecord:
        """Validate and construct an ``ArabicHTRLineMetadataRecord``."""
        if not isinstance(raw, dict):
            raise DatasetSchemaValidationError(f"lines[{key!r}] must be an object.")
        schema = load_dataset_schema(ARABIC_HTR_LINE_META_SCHEMA_FILE)
        rec_def = schema["$defs"]["ar_htr_line_record"]
        required = set(rec_def["required"])
        allowed = set(rec_def["properties"].keys())

        missing = sorted(required - set(raw.keys()))
        if missing:
            raise DatasetSchemaValidationError(f"lines[{key!r}] missing required key(s): {missing}.")
        extra = sorted(set(raw.keys()) - allowed)
        if extra:
            raise DatasetSchemaValidationError(f"lines[{key!r}] contains unexpected key(s): {extra}.")

        page_id = _req_non_empty_str(raw["page_id"], f"lines[{key!r}].page_id")
        line_id = _req_non_empty_str(raw["line_id"], f"lines[{key!r}].line_id")
        document_id = _req_non_empty_str(raw["document_id"], f"lines[{key!r}].document_id")
        expected_key = f"{page_id}::{line_id}"
        if key != expected_key:
            raise DatasetSchemaValidationError(f"lines key {key!r} must match '{expected_key}'.")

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

        dispute_status = _req_non_empty_str(raw["dispute_status"], f"lines[{key!r}].dispute_status")
        if dispute_status not in _VALID_DISPUTE_STATUSES:
            raise DatasetSchemaValidationError(
                f"lines[{key!r}].dispute_status invalid: {dispute_status!r}."
            )
        cands = raw["disputed_candidate_readings"]
        if not isinstance(cands, list) or not all(isinstance(c, str) for c in cands):
            raise DatasetSchemaValidationError(
                f"lines[{key!r}].disputed_candidate_readings must be a list of strings."
            )
        if dispute_status == "disputed_pending_adjudication" and len(cands) < 2:
            raise DatasetSchemaValidationError(
                f"lines[{key!r}] with dispute_status='disputed_pending_adjudication' must record at least 2 competing candidate readings."
            )
        if not isinstance(raw["adjudication_notes"], str):
            raise DatasetSchemaValidationError(f"lines[{key!r}].adjudication_notes must be str.")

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
            dispute_status=dispute_status,
            disputed_candidate_readings=tuple(cands),
            adjudication_notes=raw["adjudication_notes"],
        )


@dataclass(frozen=True)
class ArabicHTRMetadataBundle:
    """Validated top-level Arabic HTR document metadata container."""

    experiment_kind: str
    warning: str
    style_scope_decision: ArabicHTRStyleScopeDecision
    documents: dict[str, ArabicHTRDocumentMetadataRecord]


def validate_arabic_htr_document_metadata(
    payload: dict[str, Any],
    *,
    manifest_document_ids: Iterable[str] | None = None,
) -> ArabicHTRMetadataBundle:
    """Validate a ``p11_ar_htr_document_metadata_v1`` payload."""
    if not isinstance(payload, dict):
        raise DatasetSchemaValidationError("Arabic HTR document metadata payload must be a JSON object.")

    schema = load_dataset_schema(ARABIC_HTR_DOC_META_SCHEMA_FILE)
    required = set(schema["required"])
    allowed = set(schema["properties"].keys())
    missing = sorted(required - set(payload.keys()))
    if missing:
        raise DatasetSchemaValidationError(
            f"Arabic HTR document metadata missing required top-level key(s): {missing}."
        )
    extra = sorted(set(payload.keys()) - allowed)
    if extra:
        raise DatasetSchemaValidationError(
            f"Arabic HTR document metadata contains unexpected top-level key(s): {extra}."
        )
    if payload["schema_version"] != ARABIC_HTR_DOC_META_SCHEMA_VERSION:
        raise DatasetSchemaValidationError(
            f"Expected schema_version={ARABIC_HTR_DOC_META_SCHEMA_VERSION!r}; "
            f"got {payload['schema_version']!r}."
        )
    if payload["profile_id"] != "ar_handwritten":
        raise DatasetSchemaValidationError(
            f"Expected profile_id='ar_handwritten'; got {payload['profile_id']!r}."
        )
    exp_kind = _req_non_empty_str(payload["experiment_kind"], "experiment_kind")
    if not isinstance(payload["warning"], str):
        raise DatasetSchemaValidationError("warning must be a string.")

    decision = ArabicHTRStyleScopeDecision.from_dict(payload["style_scope_decision"])
    raw_docs = payload["documents"]
    if not isinstance(raw_docs, dict) or not raw_docs:
        raise DatasetSchemaValidationError("documents must be a non-empty JSON object.")

    parsed: dict[str, ArabicHTRDocumentMetadataRecord] = {}
    for doc_key, doc_raw in raw_docs.items():
        parsed[str(doc_key)] = ArabicHTRDocumentMetadataRecord.from_dict(str(doc_key), doc_raw)

    if manifest_document_ids is not None:
        missing_docs = sorted({str(d) for d in manifest_document_ids} - set(parsed.keys()))
        if missing_docs:
            raise DatasetSchemaValidationError(
                "Manifest document(s) lack recorded Arabic HTR metadata "
                f"(writer/style/tradition/period/region/scan_quality): {missing_docs}."
            )

    return ArabicHTRMetadataBundle(
        experiment_kind=exp_kind,
        warning=payload["warning"],
        style_scope_decision=decision,
        documents=parsed,
    )


def load_and_validate_arabic_htr_document_metadata(
    path: str | Path,
    *,
    manifest_document_ids: Iterable[str] | None = None,
) -> ArabicHTRMetadataBundle:
    """Load and validate ``p11_ar_htr_document_metadata_v1`` JSON from disk."""
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise DatasetSchemaValidationError(
            f"Arabic HTR document metadata file not found: '{resolved}'."
        )
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetSchemaValidationError(
            f"Failed to parse Arabic HTR document metadata '{resolved}': {exc}"
        ) from exc
    return validate_arabic_htr_document_metadata(
        payload, manifest_document_ids=manifest_document_ids
    )


def validate_arabic_htr_line_metadata(
    payload: dict[str, Any],
) -> dict[str, ArabicHTRLineMetadataRecord]:
    """Validate a ``p11_ar_htr_line_metadata_v1`` sidecar payload."""
    if not isinstance(payload, dict):
        raise DatasetSchemaValidationError("Arabic HTR line metadata payload must be a JSON object.")

    schema = load_dataset_schema(ARABIC_HTR_LINE_META_SCHEMA_FILE)
    required = set(schema["required"])
    allowed = set(schema["properties"].keys())
    missing = sorted(required - set(payload.keys()))
    if missing:
        raise DatasetSchemaValidationError(
            f"Arabic HTR line metadata missing required top-level key(s): {missing}."
        )
    extra = sorted(set(payload.keys()) - allowed)
    if extra:
        raise DatasetSchemaValidationError(
            f"Arabic HTR line metadata contains unexpected top-level key(s): {extra}."
        )
    if payload["schema_version"] != ARABIC_HTR_LINE_META_SCHEMA_VERSION:
        raise DatasetSchemaValidationError(
            f"Expected schema_version={ARABIC_HTR_LINE_META_SCHEMA_VERSION!r}; "
            f"got {payload['schema_version']!r}."
        )
    if payload["profile_id"] != "ar_handwritten":
        raise DatasetSchemaValidationError(
            f"Expected profile_id='ar_handwritten'; got {payload['profile_id']!r}."
        )
    if payload["transcription_policy_id"] != "ar_htr_diplomatic_v1":
        raise DatasetSchemaValidationError(
            f"Expected transcription_policy_id='ar_htr_diplomatic_v1'; "
            f"got {payload['transcription_policy_id']!r}."
        )

    raw_lines = payload["lines"]
    if not isinstance(raw_lines, dict) or not raw_lines:
        raise DatasetSchemaValidationError("lines must be a non-empty JSON object.")

    return {
        str(k): ArabicHTRLineMetadataRecord.from_dict(str(k), v) for k, v in raw_lines.items()
    }


def load_and_validate_arabic_htr_line_metadata(
    path: str | Path,
) -> dict[str, ArabicHTRLineMetadataRecord]:
    """Load and validate ``p11_ar_htr_line_metadata_v1`` JSON from disk."""
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise DatasetSchemaValidationError(f"Arabic HTR line metadata file not found: '{resolved}'.")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetSchemaValidationError(
            f"Failed to parse Arabic HTR line metadata '{resolved}': {exc}"
        ) from exc
    return validate_arabic_htr_line_metadata(payload)


def check_arabic_htr_style_scope_gate(
    bundle: ArabicHTRMetadataBundle,
    *,
    included_document_ids: Iterable[str] | None = None,
    allow_synthetic_pipeline_validation: bool = False,
) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
    """Verify Arabic HTR paleographic style-scope decision and single/multi-style policy.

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
            reasons.append(f"missing_ar_htr_document_metadata:{missing}")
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
            for doc in docs:
                if doc.style_verified:
                    reasons.append(
                        f"synthetic_document_cannot_claim_style_verified:{doc.document_id}"
                    )
            warnings.append(
                "SYNTHETIC_PIPELINE_VALIDATION: style_scope_decision bypassed strictly for clearly labeled "
                "synthetic pseudo-handwriting pipeline validation; NOT real archival Arabic HTR."
            )
    elif decision.decision_status != "approved_by_paleographic_reviewer":
        reasons.append(
            f"ar_htr_style_scope_not_approved:decision_status={decision.decision_status!r} "
            "(real Arabic HTR training requires 'approved_by_paleographic_reviewer')."
        )
    else:
        allowed_set = set(decision.included_styles)
        for doc in docs:
            if doc.known_style not in allowed_set:
                reasons.append(
                    f"document_style_not_in_approved_scope:{doc.document_id} has known_style={doc.known_style!r} "
                    f"not in {sorted(allowed_set)}."
                )
            if not doc.style_verified:
                reasons.append(
                    f"document_style_unverified:{doc.document_id} has style_verified=false."
                )
        if decision.style_policy == "single_verified_style":
            distinct_styles = sorted({doc.known_style for doc in docs})
            if len(distinct_styles) > 1:
                reasons.append(
                    f"mixed_styles_under_single_verified_style_policy:{distinct_styles}"
                )

    return len(reasons) == 0, tuple(reasons), tuple(warnings)


def enforce_arabic_htr_style_scope_gate(
    bundle: ArabicHTRMetadataBundle,
    *,
    included_document_ids: Iterable[str] | None = None,
    allow_synthetic_pipeline_validation: bool = False,
) -> tuple[str, ...]:
    """Enforce the Arabic HTR style-scope gate, raising ``DatasetGovernanceError`` when blocked."""
    ok, reasons, warnings = check_arabic_htr_style_scope_gate(
        bundle,
        included_document_ids=included_document_ids,
        allow_synthetic_pipeline_validation=allow_synthetic_pipeline_validation,
    )
    if not ok:
        raise DatasetGovernanceError(
            "Arabic HTR style-scope gate blocked training/splitting: " + "; ".join(reasons)
        )
    return warnings


def classify_arabic_htr_style_support(
    bundle: ArabicHTRMetadataBundle,
    *,
    manifest: dict[str, Any] | None = None,
    thresholds: dict[str, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Classify every allowed Arabic HTR style as supported, experimental, or unsupported.

    Any style lacking sufficient verified writers/lines—including all synthetic runs—is
    never marked ``supported_evaluated``.
    """
    thr = dict(DEFAULT_STYLE_SUPPORT_THRESHOLDS)
    if thresholds:
        thr.update(thresholds)

    is_synth = bundle.experiment_kind.startswith("synthetic_")
    is_approved_real = (
        not is_synth
        and bundle.style_scope_decision.decision_status == "approved_by_paleographic_reviewer"
    )

    docs_by_style: dict[str, list[ArabicHTRDocumentMetadataRecord]] = defaultdict(list)
    for doc in bundle.documents.values():
        key = "unverified_arabic_style" if doc.known_style == "unknown" else doc.known_style
        docs_by_style[key].append(doc)

    split_lines: dict[str, Counter[str]] = {s: Counter() for s in ("train", "val", "test")}
    split_writers: dict[str, dict[str, set[str]]] = {
        s: defaultdict(set) for s in ("train", "val", "test")
    }
    if manifest is not None:
        splits = manifest.get("splits", {})
        for s_name in ("train", "val", "test"):
            for entry in splits.get(s_name, []):
                doc_rec = bundle.documents.get(str(entry.get("document_id", "")))
                st = str(entry.get("handwriting_style") or (doc_rec.known_style if doc_rec else "unverified_arabic_style"))
                if st == "unknown":
                    st = "unverified_arabic_style"
                split_lines[s_name][st] += 1
                wid = str(entry.get("writer_id") or (doc_rec.writer_id if doc_rec else "unknown"))
                if wid and wid.lower() != "unknown":
                    split_writers[s_name][st].add(wid)

    matrix: dict[str, dict[str, Any]] = {}
    for style in ALLOWED_ARABIC_HTR_STYLES:
        docs = docs_by_style.get(style, [])
        doc_count = len(docs)
        known_writers = sorted({d.writer_id for d in docs if d.writer_id != "unknown"})
        verified_docs = sum(1 for d in docs if d.style_verified)
        tr_lines = int(split_lines["train"].get(style, 0))
        va_lines = int(split_lines["val"].get(style, 0))
        te_lines = int(split_lines["test"].get(style, 0))
        tot_lines = tr_lines + va_lines + te_lines

        # When no manifest is attached, treat doc_count == 0 as unsupported; if manifest is attached,
        # require tot_lines > 0 to avoid marking an unrepresented style as evaluated.
        has_data = (tot_lines > 0) if manifest is not None else (doc_count > 0)

        if not has_data:
            status = "unsupported"
            support_label = "unsupported"
            cohort_tier = "none"
            reason = f"0 lines/documents present for style '{style}'."
        elif is_synth:
            status = "experimental_synthetic_pipeline_only"
            support_label = "experimental"
            has_all_splits = tr_lines > 0 and va_lines > 0 and te_lines > 0
            if len(known_writers) >= thr["min_distinct_writers_for_supported"] and (
                manifest is None or has_all_splits
            ):
                cohort_tier = "primary_writer_disjoint_cohort"
                reason = (
                    f"Synthetic pipeline-validation cohort ({len(known_writers)} synthetic writers, "
                    f"train={tr_lines}, val={va_lines}, test={te_lines}); NOT real archival accuracy."
                )
            else:
                cohort_tier = "small_experimental_cohort"
                reason = (
                    f"Small synthetic cohort ({len(known_writers)} writer(s), "
                    f"train={tr_lines}, val={va_lines}, test={te_lines}); explicitly experimental."
                )
        else:
            eval_lines = va_lines + te_lines
            meets_writers = len(known_writers) >= thr["min_distinct_writers_for_supported"]
            meets_train = True if manifest is None else tr_lines >= thr["min_train_lines_for_supported"]
            meets_eval = True if manifest is None else eval_lines >= thr["min_heldout_eval_lines_for_supported"]
            all_verified = doc_count > 0 and verified_docs == doc_count and style != "unverified_arabic_style"

            if is_approved_real and all_verified and meets_writers and meets_train and meets_eval:
                status = "supported_evaluated"
                support_label = "supported"
                cohort_tier = "real_corpus_supported"
                reason = (
                    f"Verified style with {len(known_writers)} writers, {tr_lines} train lines, "
                    f"and {eval_lines} held-out lines."
                )
            else:
                status = "experimental_insufficient_data"
                support_label = "experimental"
                cohort_tier = "real_corpus_experimental"
                gaps: list[str] = []
                if not is_approved_real:
                    gaps.append("style_scope_not_approved")
                if not all_verified:
                    gaps.append(f"style_verified_docs={verified_docs}/{doc_count}")
                if not meets_writers:
                    gaps.append(f"writers={len(known_writers)}<{thr['min_distinct_writers_for_supported']}")
                if not meets_train:
                    gaps.append(f"train_lines={tr_lines}<{thr['min_train_lines_for_supported']}")
                if not meets_eval:
                    gaps.append(f"eval_lines={eval_lines}<{thr['min_heldout_eval_lines_for_supported']}")
                reason = "Insufficient verified coverage (" + ", ".join(gaps) + ")."

        matrix[style] = {
            "status": status,
            "support_label": support_label,
            "synthetic_cohort_tier": cohort_tier,
            "document_count": doc_count,
            "verified_style_documents": verified_docs,
            "distinct_writers": len(known_writers),
            "writers_by_split": {
                s_name: sorted(split_writers[s_name].get(style, set()))
                for s_name in ("train", "val", "test")
            },
            "split_line_counts": {
                "train": tr_lines,
                "val": va_lines,
                "test": te_lines,
                "total": tot_lines,
            },
            "reason": reason,
        }
    return matrix


def summarize_arabic_htr_metadata(
    bundle: ArabicHTRMetadataBundle,
    *,
    line_records: dict[str, ArabicHTRLineMetadataRecord] | None = None,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize validated Arabic HTR document, style-support, and optional line-level metadata."""
    docs = list(bundle.documents.values())
    summary: dict[str, Any] = {
        "schema_version": ARABIC_HTR_DOC_META_SCHEMA_VERSION,
        "experiment_kind": bundle.experiment_kind,
        "style_scope_decision": bundle.style_scope_decision.to_dict(),
        "document_count": len(docs),
        "distinct_writers": len({d.writer_id for d in docs if d.writer_id != "unknown"}),
        "unknown_writer_documents": sum(1 for d in docs if d.writer_id == "unknown"),
        "by_writer": dict(sorted(Counter(d.writer_id for d in docs).items())),
        "by_known_style": dict(sorted(Counter(d.known_style for d in docs).items())),
        "by_source_tradition": dict(sorted(Counter(d.source_tradition for d in docs).items())),
        "by_manuscript_type": dict(sorted(Counter(d.manuscript_type for d in docs).items())),
        "by_scan_quality": dict(sorted(Counter(d.scan_quality for d in docs).items())),
        "by_period": dict(sorted(Counter(d.period for d in docs).items())),
        "by_region": dict(sorted(Counter(d.region for d in docs).items())),
        "by_writing_quality": dict(sorted(Counter(d.writing_quality for d in docs).items())),
        "by_pen_ink": dict(sorted(Counter(d.pen_ink for d in docs).items())),
        "by_access_control_policy": dict(
            sorted(Counter(d.access_control_policy for d in docs).items())
        ),
        "style_support_matrix": classify_arabic_htr_style_support(bundle, manifest=manifest),
    }
    if line_records is not None:
        recs = list(line_records.values())
        summary["line_metadata_summary"] = {
            "line_count": len(recs),
            "by_legibility": dict(sorted(Counter(r.legibility for r in recs).items())),
            "by_transcription_confidence": dict(
                sorted(Counter(r.transcription_confidence for r in recs).items())
            ),
            "by_dispute_status": dict(sorted(Counter(r.dispute_status for r in recs).items())),
            "contains_abbreviation_count": sum(1 for r in recs if r.contains_abbreviation),
            "contains_insertion_count": sum(1 for r in recs if r.contains_insertion),
            "contains_deletion_count": sum(1 for r in recs if r.contains_deletion),
            "reviewer_ambiguity_flag_count": sum(1 for r in recs if r.reviewer_ambiguity_flag),
        }
    return summary
