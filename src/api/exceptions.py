"""Typed HTTP-mapped exception hierarchy for the Phase P13 local web API."""

from __future__ import annotations

from http import HTTPStatus


class MirasApiError(Exception):
    """Base exception for MIRAS OCR Phase P13 API and workspace operations."""

    status_code: int = int(HTTPStatus.BAD_REQUEST)
    error_code: str = "api_error"

    def __init__(self, message: str, *, status_code: int | None = None, error_code: str | None = None) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = int(status_code)
        if error_code is not None:
            self.error_code = str(error_code)


class ApiValidationError(MirasApiError):
    """Raised when request payloads, uploaded files, or parameters fail validation."""

    status_code = int(HTTPStatus.BAD_REQUEST)
    error_code = "validation_error"


class ApiSecurityError(MirasApiError):
    """Raised on path-traversal, unsafe filenames, or forbidden host binding attempts."""

    status_code = int(HTTPStatus.BAD_REQUEST)
    error_code = "security_violation"


class ApiGovernanceError(MirasApiError):
    """Raised when source licensing, access control, or profile eligibility blocks an operation."""

    status_code = int(HTTPStatus.FORBIDDEN)
    error_code = "governance_blocked"


class ApiProfileLockedError(ApiGovernanceError):
    """Raised when a locked specialist future profile (e.g., quran_mushaf_future) is requested."""

    status_code = int(HTTPStatus.FORBIDDEN)
    error_code = "profile_locked"


class ApiNotFoundError(MirasApiError):
    """Raised when a requested document, page, line, source, or job does not exist."""

    status_code = int(HTTPStatus.NOT_FOUND)
    error_code = "not_found"


class ApiCheckpointMismatchError(MirasApiError):
    """Raised when a checkpoint's profile or architecture conflicts with the requested profile."""

    status_code = int(HTTPStatus.CONFLICT)
    error_code = "checkpoint_profile_mismatch"


class ApiPayloadTooLargeError(MirasApiError):
    """Raised when an uploaded payload exceeds configured safety limits."""

    status_code = int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
    error_code = "payload_too_large"


class ApiCheckpointUnavailableError(MirasApiError):
    """Raised when a profile has no loaded or registered checkpoint (no cross-profile fallback)."""

    status_code = int(HTTPStatus.UNPROCESSABLE_ENTITY)
    error_code = "checkpoint_unavailable"
