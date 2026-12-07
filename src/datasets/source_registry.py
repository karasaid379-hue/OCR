"""Source registry validation and license/privacy governance gates for MIRAS OCR."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from enum import Enum
from hashlib import sha256
import logging
from pathlib import Path
import re
from typing import Any

from src.datasets.exceptions import LicenseGovernanceError, SourceRegistryValidationError
from src.datasets.profiles import ProfileRegistry

LOGGER = logging.getLogger("miras_ocr.datasets.source_registry")

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_REGISTRY_PATH = _REPO_ROOT / "SOURCE_REGISTRY_TEMPLATE.csv"

EXPECTED_CSV_COLUMNS: tuple[str, ...] = (
    "source_id",
    "profile_id",
    "source_origin",
    "title_or_work",
    "author",
    "publisher_or_archive",
    "date_or_period",
    "language_code",
    "script_code",
    "text_modality",
    "handwriting_or_print_style",
    "style_verified",
    "scan_or_page_identifiers",
    "url_or_collection_ref",
    "access_date",
    "license_status",
    "license_name_or_terms",
    "permitted_uses",
    "contains_personal_or_private_data",
    "access_control_policy",
    "attribution_requirements",
    "reviewer_id",
    "review_date",
    "reviewer_notes",
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_UNVERIFIED_LICENSE_MARKERS = (
    "unknown",
    "unverified",
    "publicly_viewable",
    "tbd",
    "pending",
    "assumed",
)


class LicenseStatus(str, Enum):
    """Explicit legal/permission review status for every source."""

    APPROVED = "approved"
    REVIEW_REQUIRED = "review_required"
    RESTRICTED = "restricted"


class AccessControlPolicy(str, Enum):
    """Privacy and access-control classification for source material."""

    PUBLIC_OPEN = "public_open"
    LOCAL_RESEARCH_ONLY = "local_research_only"
    PRIVATE_ACCESS_CONTROLLED = "private_access_controlled"


class PermittedUse(str, Enum):
    """Controlled vocabulary of permitted actions for a registered source."""

    LOCAL_INSPECTION = "local_inspection"
    ANNOTATION = "annotation"
    NON_COMMERCIAL_RESEARCH_TRAINING = "non_commercial_research_training"
    GENERAL_TRAINING = "general_training"
    EVALUATION_ONLY = "evaluation_only"
    REDISTRIBUTION_ALLOWED = "redistribution_allowed"
    NONE = "none"


def _parse_bool(raw: str, field_name: str, row_num: int) -> bool:
    clean = raw.strip().lower()
    if clean == "true":
        return True
    if clean == "false":
        return False
    raise SourceRegistryValidationError(
        f"Row {row_num} field '{field_name}' must be 'true' or 'false'; got {raw!r}."
    )


def _validate_iso_date(raw: str, field_name: str, row_num: int, *, allow_empty: bool = False) -> str | None:
    clean = raw.strip()
    if not clean:
        if allow_empty:
            return None
        raise SourceRegistryValidationError(f"Row {row_num} missing required ISO date '{field_name}'.")
    if not _ISO_DATE_RE.match(clean):
        raise SourceRegistryValidationError(
            f"Row {row_num} field '{field_name}' must match YYYY-MM-DD; got {clean!r}."
        )
    try:
        date.fromisoformat(clean)
    except ValueError as exc:
        raise SourceRegistryValidationError(
            f"Row {row_num} field '{field_name}' is not a valid calendar date: {clean!r}."
        ) from exc
    return clean


@dataclass(frozen=True)
class EligibilityDecision:
    """Result of checking whether a source may be annotated or included in training."""

    eligible: bool
    reasons: tuple[str, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceRecord:
    """Validated provenance, copyright, and privacy governance record for a data source."""

    source_id: str
    profile_id: str
    source_origin: str
    title_or_work: str
    author: str
    publisher_or_archive: str
    date_or_period: str
    language_code: str
    script_code: str
    text_modality: str
    handwriting_or_print_style: str
    style_verified: bool
    scan_or_page_identifiers: str
    url_or_collection_ref: str
    access_date: str
    license_status: LicenseStatus
    license_name_or_terms: str
    permitted_uses: tuple[PermittedUse, ...]
    contains_personal_or_private_data: bool
    access_control_policy: AccessControlPolicy
    attribution_requirements: str
    reviewer_id: str | None
    review_date: str | None
    reviewer_notes: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record to a ``p04_source_record_v1`` dictionary."""
        return {
            "schema_version": "p04_source_record_v1",
            "source_id": self.source_id,
            "profile_id": self.profile_id,
            "source_origin": self.source_origin,
            "title_or_work": self.title_or_work,
            "author": self.author,
            "publisher_or_archive": self.publisher_or_archive,
            "date_or_period": self.date_or_period,
            "language_code": self.language_code,
            "script_code": self.script_code,
            "text_modality": self.text_modality,
            "handwriting_or_print_style": self.handwriting_or_print_style,
            "style_verified": self.style_verified,
            "scan_or_page_identifiers": self.scan_or_page_identifiers,
            "url_or_collection_ref": self.url_or_collection_ref,
            "access_date": self.access_date,
            "license_status": self.license_status.value,
            "license_name_or_terms": self.license_name_or_terms,
            "permitted_uses": [u.value for u in self.permitted_uses],
            "contains_personal_or_private_data": self.contains_personal_or_private_data,
            "access_control_policy": self.access_control_policy.value,
            "attribution_requirements": self.attribution_requirements,
            "reviewer_id": self.reviewer_id,
            "review_date": self.review_date,
            "reviewer_notes": self.reviewer_notes,
        }


class SourceRegistry:
    """Registry of document sources enforcing license and privacy gates before annotation/training."""

    def __init__(
        self,
        records: tuple[SourceRecord, ...],
        *,
        profile_registry: ProfileRegistry | None = None,
        registry_sha256: str | None = None,
    ) -> None:
        self._profile_registry = profile_registry or ProfileRegistry.from_yaml_file()
        by_id: dict[str, SourceRecord] = {}
        for rec in records:
            if rec.source_id in by_id:
                raise SourceRegistryValidationError(f"Duplicate source_id '{rec.source_id}'.")
            by_id[rec.source_id] = rec
        self._records = by_id
        if registry_sha256 is not None:
            self._registry_sha256 = registry_sha256
        else:
            canonical = "\n".join(
                f"{r.source_id}:{r.profile_id}:{r.license_status.value}" for r in records
            )
            self._registry_sha256 = sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def source_registry_sha256(self) -> str:
        """Return the SHA-256 checksum of the loaded source registry."""
        return self._registry_sha256

    @classmethod
    def from_csv(
        cls,
        path: str | Path = DEFAULT_SOURCE_REGISTRY_PATH,
        *,
        profile_registry: ProfileRegistry | None = None,
    ) -> SourceRegistry:
        """Load, validate, and construct a ``SourceRegistry`` from a UTF-8 CSV file."""
        resolved = Path(path)
        if not resolved.exists():
            raise SourceRegistryValidationError(f"Source registry CSV not found: '{resolved}'.")

        raw_bytes = resolved.read_bytes()
        file_sha = sha256(raw_bytes).hexdigest()
        prof_reg = profile_registry or ProfileRegistry.from_yaml_file()

        with resolved.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise SourceRegistryValidationError("Source registry CSV has no header row.")
            header = tuple(reader.fieldnames)
            if header != EXPECTED_CSV_COLUMNS:
                raise SourceRegistryValidationError(
                    f"Source registry CSV header mismatch.\nExpected: {list(EXPECTED_CSV_COLUMNS)}\nGot:      {list(header)}"
                )

            records: list[SourceRecord] = []
            for row_idx, row in enumerate(reader, start=2):
                if None in row:
                    raise SourceRegistryValidationError(
                        f"Row {row_idx} contains extra unmapped CSV columns."
                    )
                rec = cls._parse_and_validate_row(row, row_idx, prof_reg)
                records.append(rec)

        return cls(tuple(records), profile_registry=prof_reg, registry_sha256=file_sha)

    @staticmethod
    def _parse_and_validate_row(
        row: dict[str, str],
        row_num: int,
        prof_reg: ProfileRegistry,
    ) -> SourceRecord:
        def req_non_empty(col: str) -> str:
            val = (row.get(col) or "").strip()
            if not val:
                raise SourceRegistryValidationError(
                    f"Row {row_num} missing required non-empty field '{col}'."
                )
            return val

        source_id = req_non_empty("source_id")
        raw_profile_id = req_non_empty("profile_id")
        language_code = req_non_empty("language_code")
        script_code = req_non_empty("script_code")
        text_modality = req_non_empty("text_modality")
        style = (row.get("handwriting_or_print_style") or "").strip()
        style_verified = _parse_bool(
            row.get("style_verified") or "",
            "style_verified",
            row_num,
        )

        # Validate profile axes and strict style separation.
        try:
            spec = prof_reg.validate_profile_metadata(
                raw_profile_id,
                language_code=language_code,
                script_code=script_code,
                text_modality=text_modality,
                handwriting_style=style if text_modality == "handwritten" else None,
                allow_aliases=False,
            )
        except Exception as exc:
            raise SourceRegistryValidationError(
                f"Row {row_num} (source_id={source_id!r}) profile validation failed: {exc}"
            ) from exc

        access_date = _validate_iso_date(row.get("access_date") or "", "access_date", row_num)
        assert access_date is not None

        raw_status = req_non_empty("license_status")
        try:
            license_status = LicenseStatus(raw_status)
        except ValueError as exc:
            raise SourceRegistryValidationError(
                f"Row {row_num} (source_id={source_id!r}) invalid license_status {raw_status!r}."
            ) from exc

        license_terms = req_non_empty("license_name_or_terms")
        raw_uses = req_non_empty("permitted_uses")
        parsed_uses: list[PermittedUse] = []
        for token in raw_uses.split(";"):
            clean_tok = token.strip()
            if not clean_tok:
                continue
            try:
                parsed_uses.append(PermittedUse(clean_tok))
            except ValueError as exc:
                raise SourceRegistryValidationError(
                    f"Row {row_num} (source_id={source_id!r}) unknown permitted_uses token {clean_tok!r}."
                ) from exc
        if not parsed_uses:
            raise SourceRegistryValidationError(
                f"Row {row_num} (source_id={source_id!r}) must list at least one permitted_uses token."
            )
        if PermittedUse.NONE in parsed_uses and len(parsed_uses) > 1:
            raise SourceRegistryValidationError(
                f"Row {row_num} (source_id={source_id!r}) cannot combine 'none' with other permitted_uses."
            )

        contains_private = _parse_bool(
            row.get("contains_personal_or_private_data") or "",
            "contains_personal_or_private_data",
            row_num,
        )
        raw_acl = req_non_empty("access_control_policy")
        try:
            acl = AccessControlPolicy(raw_acl)
        except ValueError as exc:
            raise SourceRegistryValidationError(
                f"Row {row_num} (source_id={source_id!r}) invalid access_control_policy {raw_acl!r}."
            ) from exc

        if contains_private and acl == AccessControlPolicy.PUBLIC_OPEN:
            raise SourceRegistryValidationError(
                f"Row {row_num} (source_id={source_id!r}) contains personal/private data and cannot use "
                "access_control_policy='public_open'."
            )

        reviewer_id = (row.get("reviewer_id") or "").strip() or None
        review_date = _validate_iso_date(
            row.get("review_date") or "",
            "review_date",
            row_num,
            allow_empty=True,
        )

        # Enforce strict governance when a row claims license_status='approved'.
        if license_status == LicenseStatus.APPROVED:
            if not reviewer_id or not review_date:
                raise SourceRegistryValidationError(
                    f"Row {row_num} (source_id={source_id!r}) has license_status='approved' but is missing "
                    "reviewer_id or review_date."
                )
            lower_terms = license_terms.lower()
            for marker in _UNVERIFIED_LICENSE_MARKERS:
                if marker in lower_terms:
                    raise SourceRegistryValidationError(
                        f"Row {row_num} (source_id={source_id!r}) cannot mark license_status='approved' "
                        f"while license_name_or_terms contains unverified marker {marker!r} ({license_terms!r})."
                    )
            if set(parsed_uses) == {PermittedUse.NONE}:
                raise SourceRegistryValidationError(
                    f"Row {row_num} (source_id={source_id!r}) has license_status='approved' with permitted_uses='none'."
                )
            if not spec.eligible_for_general_training and PermittedUse.GENERAL_TRAINING in parsed_uses:
                raise SourceRegistryValidationError(
                    f"Row {row_num} (source_id={source_id!r}) cannot grant 'general_training' for locked profile '{spec.profile_id}'."
                )

        return SourceRecord(
            source_id=source_id,
            profile_id=spec.profile_id,
            source_origin=req_non_empty("source_origin"),
            title_or_work=req_non_empty("title_or_work"),
            author=(row.get("author") or "").strip(),
            publisher_or_archive=req_non_empty("publisher_or_archive"),
            date_or_period=(row.get("date_or_period") or "").strip(),
            language_code=language_code,
            script_code=script_code,
            text_modality=text_modality,
            handwriting_or_print_style=style,
            style_verified=style_verified,
            scan_or_page_identifiers=req_non_empty("scan_or_page_identifiers"),
            url_or_collection_ref=req_non_empty("url_or_collection_ref"),
            access_date=access_date,
            license_status=license_status,
            license_name_or_terms=license_terms,
            permitted_uses=tuple(parsed_uses),
            contains_personal_or_private_data=contains_private,
            access_control_policy=acl,
            attribution_requirements=(row.get("attribution_requirements") or "").strip(),
            reviewer_id=reviewer_id,
            review_date=review_date,
            reviewer_notes=(row.get("reviewer_notes") or "").strip(),
        )

    def get(self, source_id: str) -> SourceRecord:
        """Return the ``SourceRecord`` for ``source_id`` or raise ``LicenseGovernanceError``."""
        if source_id not in self._records:
            raise LicenseGovernanceError(
                f"Unregistered source_id {source_id!r}. All sources must be registered in SOURCE_REGISTRY before use."
            )
        return self._records[source_id]

    def list_records(self) -> tuple[SourceRecord, ...]:
        """Return all registered ``SourceRecord`` entries."""
        return tuple(self._records.values())

    def check_annotation_eligibility(self, source_id: str) -> EligibilityDecision:
        """Evaluate whether ``source_id`` may be loaded into the local annotation workspace."""
        if source_id not in self._records:
            return EligibilityDecision(
                eligible=False,
                reasons=(f"unregistered_source:{source_id}",),
            )
        rec = self._records[source_id]
        reasons: list[str] = []
        warnings: list[str] = []

        if rec.license_status == LicenseStatus.RESTRICTED:
            reasons.append("license_status_restricted")
        if PermittedUse.NONE in rec.permitted_uses:
            reasons.append("permitted_uses_none")
        if rec.license_status == LicenseStatus.APPROVED and PermittedUse.ANNOTATION not in rec.permitted_uses:
            reasons.append("annotation_not_in_permitted_uses")
        if rec.license_status == LicenseStatus.REVIEW_REQUIRED:
            if (
                PermittedUse.ANNOTATION not in rec.permitted_uses
                and PermittedUse.LOCAL_INSPECTION not in rec.permitted_uses
            ):
                reasons.append("review_required_without_local_inspection_or_annotation")
            else:
                warnings.append(
                    "license_status is 'review_required': local inspection/drafting allowed, "
                    "but source remains EXCLUDED from training manifests until approved."
                )
        if rec.contains_personal_or_private_data:
            if rec.access_control_policy != AccessControlPolicy.PRIVATE_ACCESS_CONTROLLED:
                reasons.append("private_data_without_access_control")
            else:
                warnings.append(
                    "contains_personal_or_private_data=true: keep local workspace access-controlled and never commit or redistribute."
                )

        return EligibilityDecision(
            eligible=(len(reasons) == 0),
            reasons=tuple(reasons),
            warnings=tuple(warnings),
        )

    def check_training_eligibility(
        self,
        source_id: str,
        *,
        allow_non_commercial_research: bool = True,
        allow_private_controlled: bool = False,
    ) -> EligibilityDecision:
        """Evaluate whether ``source_id`` is strictly eligible for model training manifests."""
        if source_id not in self._records:
            return EligibilityDecision(
                eligible=False,
                reasons=(f"unregistered_source:{source_id}",),
            )
        rec = self._records[source_id]
        reasons: list[str] = []
        warnings: list[str] = []

        if rec.license_status != LicenseStatus.APPROVED:
            reasons.append(f"license_status_not_approved:{rec.license_status.value}")

        allowed_training_uses = {PermittedUse.GENERAL_TRAINING}
        if allow_non_commercial_research:
            allowed_training_uses.add(PermittedUse.NON_COMMERCIAL_RESEARCH_TRAINING)
        if not any(u in allowed_training_uses for u in rec.permitted_uses):
            reasons.append("training_not_in_permitted_uses")

        prof_eligible, block_reason = self._profile_registry.check_general_training_eligibility(
            rec.profile_id, allow_aliases=False
        )
        if not prof_eligible:
            reasons.append(f"profile_not_eligible_for_general_training:{rec.profile_id}")
            if block_reason:
                warnings.append(block_reason)

        if rec.contains_personal_or_private_data:
            if rec.access_control_policy != AccessControlPolicy.PRIVATE_ACCESS_CONTROLLED:
                reasons.append("private_data_missing_private_access_control")
            elif not allow_private_controlled:
                reasons.append("private_or_personal_data_excluded_by_default")
            else:
                warnings.append("private_access_controlled_source_included_under_explicit_opt_in")

        if rec.text_modality == "handwritten" and not rec.style_verified:
            warnings.append(
                f"handwriting_style '{rec.handwriting_or_print_style}' has style_verified=false; verify with paleographic reviewer."
            )

        return EligibilityDecision(
            eligible=(len(reasons) == 0),
            reasons=tuple(reasons),
            warnings=tuple(warnings),
        )
