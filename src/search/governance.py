"""License, profile-lock, and privacy redaction gates for Phase P12 search and export."""

from __future__ import annotations

from dataclasses import dataclass, replace

from src.datasets.exceptions import LicenseGovernanceError, ProfileValidationError
from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import LicenseStatus, PermittedUse, SourceRecord, SourceRegistry
from src.evaluation.htr_analysis import REDACTED_PLACEHOLDER
from src.search.exceptions import SearchGovernanceError
from src.search.models import (
    BundleLineRecord,
    BundlePageRecord,
    DocumentOCRBundle,
    SearchHit,
    SearchResponse,
)

PRIVACY_REDACTION_BANNER: str = (
    "PRIVACY REDACTION ACTIVE: Non-public_open source text and file paths are redacted "
    f"({REDACTED_PLACEHOLDER})."
)


@dataclass(frozen=True)
class IndexingEligibilityDecision:
    """Decision from checking whether a source/profile pair may enter the local search index."""

    eligible: bool
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    governance_mode: str


def is_non_public_record(
    access_control_policy: str,
    contains_personal_or_private_data: bool = False,
) -> bool:
    """Return True when a record is restricted or local-only and requires privacy redaction."""
    return access_control_policy != "public_open" or bool(contains_personal_or_private_data)


def check_indexing_eligibility(
    source_id: str,
    profile_id: str,
    *,
    source_registry: SourceRegistry,
    profile_registry: ProfileRegistry | None = None,
    local_inspection_mode: bool = False,
) -> IndexingEligibilityDecision:
    """Verify source license status, profile eligibility, and local-inspection policy.

    - ``quran_mushaf_future`` (and any profile with ``eligible_for_general_training=False``)
      is always refused.
    - ``review_required`` and ``restricted`` sources are refused by default unless
      ``local_inspection_mode=True`` (and ``permitted_uses`` is not ``none``).
    """
    prof_reg = profile_registry or ProfileRegistry.from_yaml_file()
    reasons: list[str] = []
    warnings: list[str] = []

    try:
        canonical_profile_id, _ = prof_reg.resolve_profile_id(profile_id, allow_aliases=True)
        spec = prof_reg.get(canonical_profile_id, allow_aliases=False)
    except ProfileValidationError as exc:
        return IndexingEligibilityDecision(
            eligible=False,
            reasons=(f"invalid_profile:{exc}",),
            warnings=(),
            governance_mode="local_inspection" if local_inspection_mode else "standard",
        )

    if not spec.eligible_for_general_training:
        reasons.append(
            f"profile_locked_from_general_indexing:{spec.profile_id}:"
            f"{spec.training_block_reason or 'specialist_locked'}"
        )

    try:
        rec: SourceRecord = source_registry.get(source_id)
    except LicenseGovernanceError as exc:
        reasons.append(f"unregistered_source:{exc}")
        return IndexingEligibilityDecision(
            eligible=False,
            reasons=tuple(reasons),
            warnings=tuple(warnings),
            governance_mode="local_inspection" if local_inspection_mode else "standard",
        )

    if rec.profile_id != spec.profile_id:
        reasons.append(
            f"source_profile_mismatch:source={rec.profile_id!r}!=document={spec.profile_id!r}"
        )

    if PermittedUse.NONE in rec.permitted_uses:
        reasons.append("permitted_uses_none")

    if rec.license_status in (LicenseStatus.REVIEW_REQUIRED, LicenseStatus.RESTRICTED):
        if not local_inspection_mode:
            reasons.append(
                f"license_status_{rec.license_status.value}_requires_local_inspection_mode"
            )
        else:
            warnings.append(
                f"LOCAL_INSPECTION_MODE: Indexing source '{rec.source_id}' with "
                f"license_status='{rec.license_status.value}' and "
                f"access_control_policy='{rec.access_control_policy.value}' strictly for local inspection."
            )

    if is_non_public_record(rec.access_control_policy.value, rec.contains_personal_or_private_data):
        warnings.append(
            f"NON_PUBLIC_SOURCE: '{rec.source_id}' uses access_control_policy='{rec.access_control_policy.value}'; "
            "shared/exported outputs will redact sensitive fields by default."
        )

    return IndexingEligibilityDecision(
        eligible=(len(reasons) == 0),
        reasons=tuple(reasons),
        warnings=tuple(warnings),
        governance_mode="local_inspection" if local_inspection_mode else "standard",
    )


def enforce_indexing_eligibility(
    source_id: str,
    profile_id: str,
    *,
    source_registry: SourceRegistry,
    profile_registry: ProfileRegistry | None = None,
    local_inspection_mode: bool = False,
) -> tuple[str, ...]:
    """Enforce Phase P12 indexing governance gate, raising ``SearchGovernanceError`` if blocked."""
    decision = check_indexing_eligibility(
        source_id,
        profile_id,
        source_registry=source_registry,
        profile_registry=profile_registry,
        local_inspection_mode=local_inspection_mode,
    )
    if not decision.eligible:
        raise SearchGovernanceError(
            f"Indexing blocked for source_id={source_id!r}, profile_id={profile_id!r}: "
            + "; ".join(decision.reasons)
        )
    return decision.warnings


def redact_line_record(line: BundleLineRecord) -> BundleLineRecord:
    """Return a privacy-redacted copy of ``BundleLineRecord``."""
    return replace(
        line,
        crop_rel_path=REDACTED_PLACEHOLDER if line.crop_rel_path is not None else None,
        initial_ocr_text_raw=(
            REDACTED_PLACEHOLDER if line.initial_ocr_text_raw is not None else None
        ),
        text_raw=REDACTED_PLACEHOLDER,
        text_normalized=REDACTED_PLACEHOLDER,
        text_search_strict=REDACTED_PLACEHOLDER,
        text_search_broad=REDACTED_PLACEHOLDER,
    )


def redact_document_bundle(bundle: DocumentOCRBundle) -> DocumentOCRBundle:
    """Redact non-``public_open`` text fields and file paths in a ``DocumentOCRBundle``."""
    needs_redaction = is_non_public_record(
        bundle.provenance.access_control_policy,
        bundle.provenance.contains_personal_or_private_data,
    )
    if not needs_redaction:
        return bundle

    redacted_pages: list[BundlePageRecord] = []
    for page in bundle.pages:
        redacted_lines = tuple(redact_line_record(ln) for ln in page.lines)
        redacted_pages.append(
            replace(
                page,
                page_image_path=REDACTED_PLACEHOLDER if page.page_image_path is not None else None,
                lines=redacted_lines,
            )
        )

    banners = list(bundle.banners)
    if PRIVACY_REDACTION_BANNER not in banners:
        banners.append(PRIVACY_REDACTION_BANNER)

    return replace(
        bundle,
        redacted_for_privacy=True,
        banners=tuple(banners),
        pages=tuple(redacted_pages),
    )


def redact_search_hit(hit: SearchHit) -> SearchHit:
    """Redact a single ``SearchHit`` when its source policy is not ``public_open``."""
    if not is_non_public_record(hit.access_control_policy):
        return hit
    return hit.with_redaction(REDACTED_PLACEHOLDER)


def redact_search_response(response: SearchResponse) -> SearchResponse:
    """Redact all non-``public_open`` hits in a ``SearchResponse``."""
    redacted_hits: list[SearchHit] = []
    redacted_count = 0
    for hit in response.hits:
        if is_non_public_record(hit.access_control_policy):
            redacted_hits.append(hit.with_redaction(REDACTED_PLACEHOLDER))
            redacted_count += 1
        else:
            redacted_hits.append(hit)

    banners = list(response.banners)
    if redacted_count > 0 and PRIVACY_REDACTION_BANNER not in banners:
        banners.append(PRIVACY_REDACTION_BANNER)

    return replace(
        response,
        hits=tuple(redacted_hits),
        redacted_hit_count=redacted_count,
        banners=tuple(banners),
    )
