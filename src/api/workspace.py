"""Thread-safe end-to-end application workspace service for MIRAS OCR Phase P13."""

from __future__ import annotations

from collections import OrderedDict
import csv
from dataclasses import replace
from datetime import date, datetime, timezone
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any
import uuid

import numpy as np
from PIL import Image

from src.annotation.policy import AnnotationType, derive_normalized_and_search_text, validate_raw_transcription
from src.annotation.storage import assert_not_in_raw_data, slice_line_crop_png_bytes
from src.datasets.external_importers import extract_digital_pdf_page_lines
from src.api.exceptions import (
    ApiGovernanceError,
    ApiNotFoundError,
    ApiPayloadTooLargeError,
    ApiProfileLockedError,
    ApiSecurityError,
    ApiValidationError,
    MirasApiError,
)
from src.api.jobs import JobManager
from src.api.registry import ModelCheckpointRegistry
from src.datasets.exceptions import LicenseGovernanceError, SourceRegistryValidationError
from src.datasets.line_dataset import load_preprocessing_recipe
from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import (
    DEFAULT_SOURCE_REGISTRY_PATH,
    EXPECTED_CSV_COLUMNS,
    LicenseStatus,
    PermittedUse,
    SourceRecord,
    SourceRegistry,
)
from src.export import (
    export_bundle_to_csv,
    export_bundle_to_html,
    export_bundle_to_json,
    export_bundle_to_jsonl,
    export_bundle_to_txt,
    render_highlighted_html,
)
from src.image_processing.models import ImageMode
from src.ingestion.exceptions import (
    IngestionError,
    ResourceLimitExceededError,
)
from src.ingestion.models import IngestionConfig, IngestionLimits
from src.ingestion.service import inspect_document, iter_document_pages, load_page
from src.ingestion.validators import compute_file_sha256, sanitize_filename
from src.layout_analysis.pipeline import segment_page_layout
from src.search.engine import search_index
from src.search.exceptions import SearchError, SearchGovernanceError
from src.search.governance import check_indexing_eligibility, is_non_public_record
from src.search.index_db import SearchIndexDB, make_line_uid
from src.search.ingestion import build_bundle_from_page_recognition
from src.search.models import SearchFilters
from src.search.normalization import VALID_MATCH_MODES, VALID_SEARCH_TIERS

LOGGER = logging.getLogger("miras_ocr.api.workspace")

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ALLOWED_UPLOAD_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".pdf"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.match(value) or ".." in value:
        raise ApiSecurityError(
            f"Invalid {label}: expected safe identifier matching ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$."
        )
    return value


def _ensure_within(base: Path, target: Path) -> Path:
    resolved_base = base.resolve()
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise ApiSecurityError("Path traversal outside workspace directory is forbidden.")
    return resolved_target


def _array_to_png_bytes(arr: np.ndarray, *, mode_hint: str | None = None) -> bytes:
    if arr.ndim == 2:
        pil_img = Image.fromarray(arr, mode="L")
    elif arr.ndim == 3 and arr.shape[2] == 3:
        pil_img = Image.fromarray(arr, mode="RGB")
    elif arr.ndim == 3 and arr.shape[2] == 4:
        pil_img = Image.fromarray(arr, mode="RGBA")
    else:
        pil_img = Image.fromarray(arr, mode=mode_hint)
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def _extract_native_pdf_text_preview(pdf_path: Path, page_index: int, *, max_chars: int = 2000) -> str | None:
    """Read embedded PDF text layer via PyMuPDF without treating it as OCR."""
    import pymupdf

    try:
        with pymupdf.open(str(pdf_path), filetype="pdf") as doc:
            if page_index < 0 or page_index >= doc.page_count:
                return None
            txt = doc.load_page(page_index).get_text("text").strip()
            if not txt:
                return None
            return txt[:max_chars]
    except Exception:
        return None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class MirasAppService:
    """End-to-end local application service integrating P01–P12 modules safely."""

    def __init__(
        self,
        workspace_dir: str | Path = Path("outputs/p13_web_workspace"),
        *,
        registry_path: str | Path | None = None,
        profile_registry: ProfileRegistry | None = None,
        checkpoint_registry: ModelCheckpointRegistry | None = None,
        device: str = "auto",
        max_upload_bytes: int = 50 * 1024 * 1024,
        max_pdf_pages_per_upload: int = 50,
        upload_retention_hours: int = 168,
        auto_discover_checkpoints: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        try:
            self.workspace_dir = assert_not_in_raw_data(workspace_dir)
        except Exception as exc:
            raise ApiSecurityError(str(exc)) from exc

        self.uploads_dir = (self.workspace_dir / "uploads").resolve()
        self.derived_dir = (self.workspace_dir / "derived").resolve()
        self.registry_dir = (self.workspace_dir / "registry").resolve()
        self.index_dir = (self.workspace_dir / "index").resolve()
        self.state_dir = (self.workspace_dir / "state").resolve()
        self.exports_dir = (self.workspace_dir / "exports").resolve()

        for d in (
            self.workspace_dir,
            self.uploads_dir,
            self.derived_dir,
            self.registry_dir,
            self.index_dir,
            self.state_dir,
            self.exports_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        self.profile_registry = profile_registry or ProfileRegistry.from_yaml_file()
        self.checkpoint_registry = checkpoint_registry or ModelCheckpointRegistry(
            profile_registry=self.profile_registry,
            device=device,
            auto_discover=auto_discover_checkpoints,
        )
        self.jobs = JobManager()

        self.max_upload_bytes = max(1024, int(max_upload_bytes))
        self.max_pdf_pages_per_upload = max(1, int(max_pdf_pages_per_upload))
        self.upload_retention_hours = max(1, int(upload_retention_hours))
        self.ingestion_config = IngestionConfig(
            limits=IngestionLimits(
                max_file_size_bytes=self.max_upload_bytes,
                max_page_count=self.max_pdf_pages_per_upload,
            )
        )

        self.workspace_registry_csv = (self.registry_dir / "workspace_sources.csv").resolve()
        seed_csv = Path(registry_path).resolve() if registry_path is not None else DEFAULT_SOURCE_REGISTRY_PATH
        if not self.workspace_registry_csv.exists():
            if not seed_csv.is_file():
                raise ApiNotFoundError(f"Seed source registry CSV not found: '{seed_csv.name}'.")
            shutil.copyfile(seed_csv, self.workspace_registry_csv)
        self.source_registry = SourceRegistry.from_csv(
            self.workspace_registry_csv,
            profile_registry=self.profile_registry,
        )

        self.index_db_path = (self.index_dir / "miras_search.sqlite3").resolve()
        with SearchIndexDB(self.index_db_path):
            pass

        self.documents_state_path = (self.state_dir / "documents.json").resolve()
        self._documents: dict[str, dict[str, Any]] = {}
        self._page_image_cache: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._max_cached_page_images = 4
        self._load_documents_state()

    def shutdown(self) -> None:
        """Stop background worker threads cleanly."""
        self.jobs.shutdown()

    def _load_documents_state(self) -> None:
        if not self.documents_state_path.exists():
            self._documents = {}
            return
        try:
            raw = json.loads(self.documents_state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ApiValidationError(f"Corrupt workspace state file: {exc}") from exc
        if not isinstance(raw, dict) or not isinstance(raw.get("documents"), dict):
            raise ApiValidationError("Workspace documents state must contain a 'documents' object.")
        self._documents = raw["documents"]

    def _save_documents_state(self) -> None:
        _atomic_write_json(
            self.documents_state_path,
            {"schema_version": "p13_workspace_documents_v1", "documents": self._documents},
        )

    def _get_doc_record(self, document_id: str) -> dict[str, Any]:
        doc_id = _validate_identifier(document_id, "document_id")
        if doc_id not in self._documents:
            raise ApiNotFoundError(f"Document '{doc_id}' not found.")
        return self._documents[doc_id]

    def _get_page_record(self, document_id: str, page_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        doc = self._get_doc_record(document_id)
        pg_id = _validate_identifier(page_id, "page_id")
        for pg in doc["pages"]:
            if pg["page_id"] == pg_id:
                return doc, pg
        raise ApiNotFoundError(f"Page '{pg_id}' not found in document '{doc['document_id']}'.")

    def _page_derived_dir(self, document_id: str, page_id: str) -> Path:
        doc_id = _validate_identifier(document_id, "document_id")
        pg_id = _validate_identifier(page_id, "page_id")
        return _ensure_within(self.derived_dir, self.derived_dir / doc_id / pg_id)

    def _check_source_and_profile_governance(
        self,
        source_id: str,
        profile_id: str,
    ) -> tuple[SourceRecord, bool, list[str]]:
        """Enforce P04/P12 source and profile governance; return ``(source_record, local_inspection_mode, warnings)``."""
        spec = self.checkpoint_registry.get_profile_spec(profile_id)
        if not spec.eligible_for_general_training:
            raise ApiProfileLockedError(
                f"Profile '{spec.profile_id}' is locked: {spec.training_block_reason}"
            )

        try:
            src_rec = self.source_registry.get(source_id)
        except LicenseGovernanceError as exc:
            raise ApiGovernanceError(str(exc)) from exc

        if src_rec.profile_id != spec.profile_id:
            raise ApiValidationError(
                f"Source '{source_id}' is registered for profile '{src_rec.profile_id}', "
                f"which conflicts with selected profile '{spec.profile_id}'."
            )

        if src_rec.license_status == LicenseStatus.RESTRICTED or PermittedUse.NONE in src_rec.permitted_uses:
            raise ApiGovernanceError(
                f"Source '{source_id}' has license_status='{src_rec.license_status.value}' and "
                "cannot be processed in the workspace."
            )

        local_inspection_mode = src_rec.license_status != LicenseStatus.APPROVED
        decision = check_indexing_eligibility(
            source_id,
            spec.profile_id,
            source_registry=self.source_registry,
            profile_registry=self.profile_registry,
            local_inspection_mode=local_inspection_mode,
        )
        if not decision.eligible:
            raise ApiGovernanceError(
                f"Source '{source_id}' failed governance check: {'; '.join(decision.reasons)}"
            )
        return src_rec, local_inspection_mode, list(decision.warnings)

    # ------------------------------------------------------------------
    # Health, Profiles, Checkpoints & Sources
    # ------------------------------------------------------------------

    def get_health(self) -> dict[str, Any]:
        """Return server health, runtime device, and index counts."""
        with self._lock:
            with SearchIndexDB(self.index_db_path) as db:
                summary = db.get_summary()
            return {
                "status": "ok",
                "schema_version": "p13_api_v1",
                "device": self.checkpoint_registry.device,
                "document_count": len(self._documents),
                "index_summary": summary,
                "limits": {
                    "max_upload_bytes": self.max_upload_bytes,
                    "max_pdf_pages_per_upload": self.max_pdf_pages_per_upload,
                    "upload_retention_hours": self.upload_retention_hours,
                },
            }

    def list_profiles(self) -> dict[str, Any]:
        """Return profiles, discovered checkpoints with honest status badges, recipes, and layout configs."""
        return self.checkpoint_registry.list_profiles_payload()

    def register_checkpoint(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and register a user-supplied local ``.pt`` checkpoint."""
        ckpt_path = str(payload.get("checkpoint_path") or "").strip()
        if not ckpt_path:
            raise ApiValidationError("'checkpoint_path' is required.")
        expected_pid = payload.get("expected_profile_id")
        set_default = bool(payload.get("set_as_default", True))
        real_approved = payload.get("real_data_approved")
        if real_approved is not None:
            real_approved = bool(real_approved)
        entry = self.checkpoint_registry.register_checkpoint(
            ckpt_path,
            expected_profile_id=str(expected_pid).strip() if expected_pid else None,
            set_as_default=set_default,
            real_data_approved=real_approved,
            source_kind="user_registered",
        )
        return {"checkpoint": entry.to_public_dict()}

    def list_sources(self) -> dict[str, Any]:
        """List all registered sources with governance & privacy flags."""
        with self._lock:
            items: list[dict[str, Any]] = []
            for rec in self.source_registry.list_records():
                ann_dec = self.source_registry.check_annotation_eligibility(rec.source_id)
                idx_std = check_indexing_eligibility(
                    rec.source_id,
                    rec.profile_id,
                    source_registry=self.source_registry,
                    profile_registry=self.profile_registry,
                    local_inspection_mode=False,
                )
                idx_loc = check_indexing_eligibility(
                    rec.source_id,
                    rec.profile_id,
                    source_registry=self.source_registry,
                    profile_registry=self.profile_registry,
                    local_inspection_mode=True,
                )
                d = rec.to_dict()
                d.update(
                    {
                        "eligible_for_upload": idx_loc.eligible,
                        "requires_local_inspection_mode": (not idx_std.eligible) and idx_loc.eligible,
                        "annotation_eligible": ann_dec.eligible,
                        "is_non_public": is_non_public_record(
                            rec.access_control_policy.value,
                            rec.contains_personal_or_private_data,
                        ),
                        "governance_reasons": list(idx_loc.reasons),
                        "governance_warnings": list(idx_loc.warnings),
                    }
                )
                items.append(d)
            return {
                "schema_version": "p13_sources_list_v1",
                "sources": items,
            }

    def register_source(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Register a new workspace-local source entry with explicit license and privacy metadata."""
        with self._lock:
            raw_source_id = str(payload.get("source_id") or "").strip()
            source_id = _validate_identifier(raw_source_id, "source_id")
            raw_profile_id = str(payload.get("profile_id") or "").strip()
            spec = self.checkpoint_registry.get_profile_spec(raw_profile_id)
            if not spec.eligible_for_general_training:
                raise ApiProfileLockedError(
                    f"Cannot register source under locked profile '{spec.profile_id}'."
                )

            try:
                self.source_registry.get(source_id)
                raise ApiValidationError(f"source_id '{source_id}' already exists in workspace registry.")
            except LicenseGovernanceError:
                pass

            title = str(payload.get("title_or_work") or "").strip()
            if not title:
                raise ApiValidationError("'title_or_work' is required.")
            publisher = str(payload.get("publisher_or_archive") or "Local Inspection Upload").strip()
            author = str(payload.get("author") or "Unknown").strip()
            date_or_period = str(payload.get("date_or_period") or "Unknown").strip()
            style = str(payload.get("handwriting_or_print_style") or "").strip()
            if spec.requires_handwriting_style and not style:
                style = spec.allowed_handwriting_styles[-1]
            if not style:
                style = "printed_unspecified"

            license_status = str(payload.get("license_status") or "review_required").strip()
            license_terms = str(payload.get("license_name_or_terms") or "local_inspection_user_supplied").strip()
            permitted_uses = str(payload.get("permitted_uses") or "local_inspection").strip()
            contains_private = bool(payload.get("contains_personal_or_private_data", False))
            default_acl = "private_access_controlled" if contains_private else "local_research_only"
            acl = str(payload.get("access_control_policy") or default_acl).strip()
            attribution = str(payload.get("attribution_requirements") or "Local inspection only").strip()
            reviewer_id = str(payload.get("reviewer_id") or "").strip()
            review_date = str(payload.get("review_date") or "").strip()
            reviewer_notes = str(payload.get("reviewer_notes") or "Registered via P13 local workspace UI.").strip()
            today_iso = date.today().isoformat()

            row_dict = {
                "source_id": source_id,
                "profile_id": spec.profile_id,
                "source_origin": str(payload.get("source_origin") or "local_user_upload").strip(),
                "title_or_work": title,
                "author": author,
                "publisher_or_archive": publisher,
                "date_or_period": date_or_period,
                "language_code": spec.language_code,
                "script_code": spec.script_code,
                "text_modality": spec.text_modality,
                "handwriting_or_print_style": style,
                "style_verified": "true" if payload.get("style_verified", False) else "false",
                "scan_or_page_identifiers": str(payload.get("scan_or_page_identifiers") or source_id).strip(),
                "url_or_collection_ref": str(payload.get("url_or_collection_ref") or f"local://uploads/{source_id}").strip(),
                "access_date": str(payload.get("access_date") or today_iso).strip(),
                "license_status": license_status,
                "license_name_or_terms": license_terms,
                "permitted_uses": permitted_uses,
                "contains_personal_or_private_data": "true" if contains_private else "false",
                "access_control_policy": acl,
                "attribution_requirements": attribution,
                "reviewer_id": reviewer_id,
                "review_date": review_date,
                "reviewer_notes": reviewer_notes,
            }

            tmp_csv = self.workspace_registry_csv.with_suffix(".csv.tmp")
            shutil.copyfile(self.workspace_registry_csv, tmp_csv)
            with tmp_csv.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(EXPECTED_CSV_COLUMNS), lineterminator="\n")
                writer.writerow(row_dict)

            try:
                new_registry = SourceRegistry.from_csv(tmp_csv, profile_registry=self.profile_registry)
            except SourceRegistryValidationError as exc:
                tmp_csv.unlink(missing_ok=True)
                raise ApiValidationError(f"Invalid source registry metadata: {exc}") from exc

            os.replace(tmp_csv, self.workspace_registry_csv)
            self.source_registry = new_registry
            rec = self.source_registry.get(source_id)
            return {"source": rec.to_dict()}

    # ------------------------------------------------------------------
    # Document Upload, Listing & Deletion
    # ------------------------------------------------------------------

    def upload_document(
        self,
        *,
        filename: str,
        raw_bytes: bytes,
        source_id: str,
        profile_id: str,
        document_id: str | None = None,
        pdf_dpi: int = 300,
        bibliographic: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate source governance, store immutable raw bytes, and ingest pages via Phase P01."""
        if not raw_bytes:
            raise ApiValidationError("Uploaded file is empty.")
        if len(raw_bytes) > self.max_upload_bytes:
            raise ApiPayloadTooLargeError(
                f"Upload exceeds maximum allowed size ({self.max_upload_bytes} bytes)."
            )

        clean_source_id = _validate_identifier(str(source_id or "").strip(), "source_id")
        spec = self.checkpoint_registry.get_profile_spec(str(profile_id or "").strip())
        src_rec, local_inspection_mode, gov_warnings = self._check_source_and_profile_governance(
            clean_source_id, spec.profile_id
        )

        raw_name = Path(filename or "upload.bin").name
        ext = Path(raw_name).suffix.lower()
        if ext not in _ALLOWED_UPLOAD_EXTENSIONS:
            raise ApiValidationError(
                f"Unsupported file extension {ext!r}. Allowed: {sorted(_ALLOWED_UPLOAD_EXTENSIONS)}."
            )

        with self._lock:
            if document_id:
                doc_id = _validate_identifier(document_id.strip(), "document_id")
                if doc_id in self._documents:
                    raise ApiValidationError(f"document_id '{doc_id}' already exists.")
            else:
                stem_part = sanitize_filename(Path(raw_name).stem)[:32] or "doc"
                doc_id = f"{stem_part}_{uuid.uuid4().hex[:8]}"

            doc_upload_dir = _ensure_within(self.uploads_dir, self.uploads_dir / doc_id)
            doc_derived_dir = _ensure_within(self.derived_dir, self.derived_dir / doc_id)
            doc_upload_dir.mkdir(parents=True, exist_ok=True)
            safe_upload_name = f"source_original{ext}"
            upload_path = _ensure_within(doc_upload_dir, doc_upload_dir / safe_upload_name)
            upload_path.write_bytes(raw_bytes)
            file_sha256 = compute_file_sha256(upload_path)

            cfg = IngestionConfig(
                pdf_dpi=int(pdf_dpi),
                limits=self.ingestion_config.limits,
            )

            try:
                doc_meta = inspect_document(upload_path, config=cfg)
                pages_meta: list[dict[str, Any]] = []
                for page in iter_document_pages(upload_path, config=cfg):
                    pg_id = f"{doc_id}_p{page.page_index + 1:02d}"
                    pg_dir = _ensure_within(doc_derived_dir, doc_derived_dir / pg_id)
                    pg_dir.mkdir(parents=True, exist_ok=True)
                    orig_png_path = pg_dir / "original.png"
                    orig_png_bytes = _array_to_png_bytes(page.image, mode_hint=page.channel_order)
                    orig_png_path.write_bytes(orig_png_bytes)
                    pg_sha = compute_file_sha256(orig_png_path)

                    pdf_src_mode = page.dpi_info.pdf_source_mode or "scanned_image"
                    if pdf_src_mode == "empty_or_vector":
                        pdf_src_mode = "scanned_image"
                    native_preview = (
                        _extract_native_pdf_text_preview(upload_path, page.page_index)
                        if doc_meta.source_format.value == "PDF" and pdf_src_mode in ("native_text", "mixed")
                        else None
                    )
                    pages_meta.append(
                        {
                            "page_id": pg_id,
                            "page_index": page.page_index,
                            "width": page.width,
                            "height": page.height,
                            "color_mode": page.color_mode.value,
                            "source_mode": pdf_src_mode,
                            "native_text_preview": native_preview,
                            "page_image_rel_path": orig_png_path.relative_to(self.workspace_dir).as_posix(),
                            "page_image_sha256": pg_sha,
                            "dpi_info": page.dpi_info.to_dict(),
                            "orientation_info": page.orientation_info.to_dict(),
                            "warnings": list(page.warnings),
                            "has_layout": False,
                            "has_recognition": False,
                            "line_count": 0,
                            "requires_manual_review": False,
                            "last_preprocessing_recipe": "no_preprocessing",
                        }
                    )
            except ResourceLimitExceededError as exc:
                shutil.rmtree(doc_upload_dir, ignore_errors=True)
                shutil.rmtree(doc_derived_dir, ignore_errors=True)
                raise ApiPayloadTooLargeError(str(exc)) from exc
            except IngestionError as exc:
                shutil.rmtree(doc_upload_dir, ignore_errors=True)
                shutil.rmtree(doc_derived_dir, ignore_errors=True)
                raise ApiValidationError(str(exc)) from exc

            bib = dict(bibliographic or {})
            if not bib.get("title"):
                bib["title"] = src_rec.title_or_work
            if not bib.get("author") and src_rec.author:
                bib["author"] = src_rec.author
            if not bib.get("date_or_period") and src_rec.date_or_period:
                bib["date_or_period"] = src_rec.date_or_period
            if not bib.get("archive_or_publisher"):
                bib["archive_or_publisher"] = src_rec.publisher_or_archive

            doc_entry = {
                "document_id": doc_id,
                "original_filename": raw_name,
                "upload_rel_path": upload_path.relative_to(self.workspace_dir).as_posix(),
                "source_sha256": file_sha256,
                "source_format": doc_meta.source_format.value,
                "total_page_count": doc_meta.total_page_count,
                "source_id": src_rec.source_id,
                "license_status": src_rec.license_status.value,
                "access_control_policy": src_rec.access_control_policy.value,
                "contains_personal_or_private_data": src_rec.contains_personal_or_private_data,
                "is_non_public": is_non_public_record(
                    src_rec.access_control_policy.value,
                    src_rec.contains_personal_or_private_data,
                ),
                "local_inspection_mode": local_inspection_mode,
                "profile_id": spec.profile_id,
                "language_code": spec.language_code,
                "script_code": spec.script_code,
                "reading_direction": spec.reading_direction,
                "recognition_task": spec.recognition_task,
                "text_modality": spec.text_modality,
                "writing_style": src_rec.handwriting_or_print_style or None,
                "style_verified": src_rec.style_verified,
                "governance_warnings": gov_warnings,
                "bibliographic": bib,
                "created_at_utc": _utc_now_iso(),
                "pages": pages_meta,
            }
            self._documents[doc_id] = doc_entry
            self._save_documents_state()
            return {"document": self._public_doc_view(doc_entry)}

    def _public_doc_view(self, doc_entry: dict[str, Any]) -> dict[str, Any]:
        """Return document view stripped of raw internal host paths."""
        out = {k: v for k, v in doc_entry.items() if k != "upload_rel_path"}
        out["pages"] = [
            {k: v for k, v in pg.items() if k != "page_image_rel_path"}
            for pg in doc_entry.get("pages", [])
        ]
        return out

    def list_documents(self) -> dict[str, Any]:
        """List all uploaded workspace documents ordered newest first."""
        with self._lock:
            docs = sorted(
                self._documents.values(),
                key=lambda d: d.get("created_at_utc", ""),
                reverse=True,
            )
            return {
                "schema_version": "p13_documents_list_v1",
                "documents": [self._public_doc_view(d) for d in docs],
            }

    def get_document(self, document_id: str) -> dict[str, Any]:
        """Return full metadata for a workspace document."""
        with self._lock:
            return {"document": self._public_doc_view(self._get_doc_record(document_id))}

    def delete_document(self, document_id: str) -> dict[str, Any]:
        """Delete a workspace document, its derived files, and its SQLite index entries."""
        with self._lock:
            doc = self._get_doc_record(document_id)
            doc_id = doc["document_id"]
            with SearchIndexDB(self.index_db_path) as db:
                db.delete_document(doc_id)
            shutil.rmtree(self.uploads_dir / doc_id, ignore_errors=True)
            shutil.rmtree(self.derived_dir / doc_id, ignore_errors=True)
            for key in [k for k in self._page_image_cache if k[0] == doc_id]:
                self._page_image_cache.pop(key, None)
            self._documents.pop(doc_id, None)
            self._save_documents_state()
            return {"deleted": True, "document_id": doc_id}

    def cleanup_expired_uploads(self, *, max_age_hours: float | None = None) -> dict[str, Any]:
        """Remove uploaded documents older than ``max_age_hours`` (retention policy helper)."""
        cutoff_hours = float(self.upload_retention_hours if max_age_hours is None else max_age_hours)
        now = datetime.now(timezone.utc)
        removed: list[str] = []
        with self._lock:
            for doc_id, doc in list(self._documents.items()):
                created_raw = doc.get("created_at_utc")
                if not created_raw:
                    continue
                created_dt = datetime.fromisoformat(str(created_raw))
                age_hours = (now - created_dt).total_seconds() / 3600.0
                if age_hours > cutoff_hours:
                    self.delete_document(doc_id)
                    removed.append(doc_id)
        return {"removed_document_ids": removed, "retention_hours": cutoff_hours}

    # ------------------------------------------------------------------
    # Page Image, Crop, P02 Preprocessing & P03 Layout Segmentation
    # ------------------------------------------------------------------

    def render_page_png_bytes(
        self,
        document_id: str,
        page_id: str,
        *,
        recipe_name: str | None = None,
    ) -> bytes:
        """Serve original page PNG or preprocessed PNG bytes."""
        with self._lock:
            _, pg = self._get_page_record(document_id, page_id)
            pg_dir = self._page_derived_dir(document_id, page_id)
            orig_path = _ensure_within(pg_dir, pg_dir / "original.png")
            if not orig_path.is_file():
                raise ApiNotFoundError(f"Page image not found for '{page_id}'.")

            clean_recipe = (recipe_name or "").strip()
            if not clean_recipe or clean_recipe == "no_preprocessing":
                return orig_path.read_bytes()

            safe_recipe = sanitize_filename(clean_recipe)
            cached_path = _ensure_within(pg_dir, pg_dir / f"prep_{safe_recipe}.png")
            if cached_path.is_file():
                return cached_path.read_bytes()

        res = self.run_preprocessing(document_id, page_id, recipe_name=clean_recipe)
        with self._lock:
            pg_dir = self._page_derived_dir(document_id, page_id)
            cached_path = _ensure_within(pg_dir, pg_dir / f"prep_{sanitize_filename(res['recipe_name'])}.png")
            return cached_path.read_bytes()

    def render_crop_png_bytes(
        self,
        document_id: str,
        page_id: str,
        *,
        x_min: int,
        y_min: int,
        x_max: int,
        y_max: int,
    ) -> bytes:
        """Return zoomed PNG bytes for an exact bounding box on the original page."""
        cache_key = (document_id, page_id)
        cached_arr: np.ndarray | None = None
        orig_path: Path | None = None
        with self._lock:
            self._get_page_record(document_id, page_id)
            if cache_key in self._page_image_cache:
                self._page_image_cache.move_to_end(cache_key)
                cached_arr = self._page_image_cache[cache_key]
            else:
                pg_dir = self._page_derived_dir(document_id, page_id)
                orig_path = _ensure_within(pg_dir, pg_dir / "original.png")
                if not orig_path.is_file():
                    raise ApiNotFoundError(f"Page image not found for '{page_id}'.")

        if cached_arr is None:
            assert orig_path is not None
            ingested = load_page(orig_path, page_index=0)
            cached_arr = ingested.image
            with self._lock:
                self._page_image_cache[cache_key] = cached_arr
                self._page_image_cache.move_to_end(cache_key)
                while len(self._page_image_cache) > self._max_cached_page_images:
                    self._page_image_cache.popitem(last=False)

        try:
            return slice_line_crop_png_bytes(cached_arr, x_min, y_min, x_max, y_max)
        except Exception as exc:
            raise ApiValidationError(str(exc)) from exc

    def run_preprocessing(
        self,
        document_id: str,
        page_id: str,
        *,
        recipe_name: str = "no_preprocessing",
    ) -> dict[str, Any]:
        """Run a Phase P02 preprocessing recipe on a page image and cache derived PNG outside ``data/raw/``."""
        clean_recipe = (recipe_name or "no_preprocessing").strip() or "no_preprocessing"
        with self._lock:
            doc, pg = self._get_page_record(document_id, page_id)
            pg_dir = self._page_derived_dir(document_id, page_id)
            orig_path = _ensure_within(pg_dir, pg_dir / "original.png")
            if not orig_path.is_file():
                raise ApiNotFoundError(f"Page image not found for '{page_id}'.")
            ingested = load_page(orig_path, page_index=0)

        try:
            pipeline = load_preprocessing_recipe(clean_recipe)
        except Exception as exc:
            raise ApiValidationError(f"Invalid preprocessing recipe {clean_recipe!r}: {exc}") from exc

        if pipeline is None:
            with self._lock:
                doc, pg = self._get_page_record(document_id, page_id)
                pg["last_preprocessing_recipe"] = "no_preprocessing"
                self._save_documents_state()
            return {
                "schema_version": "p13_preprocessing_preview_v1",
                "document_id": doc["document_id"],
                "page_id": pg["page_id"],
                "recipe_name": "no_preprocessing",
                "output_mode": ingested.color_mode.value,
                "output_dimensions": {"width": ingested.width, "height": ingested.height},
                "steps": [],
                "warnings": list(ingested.warnings),
                "preview_url": f"/api/documents/{doc['document_id']}/pages/{pg['page_id']}/image.png",
            }

        result = pipeline.run(ingested, keep_intermediates=False)
        out_img = result.output_image
        pil_mode = "L" if out_img.mode in (ImageMode.GRAY, ImageMode.BINARY) else out_img.color_space
        png_bytes = _array_to_png_bytes(out_img.data, mode_hint=pil_mode)
        safe_recipe = sanitize_filename(clean_recipe)

        with self._lock:
            doc, pg = self._get_page_record(document_id, page_id)
            pg_dir = self._page_derived_dir(document_id, page_id)
            out_png = _ensure_within(pg_dir, pg_dir / f"prep_{safe_recipe}.png")
            out_png.write_bytes(png_bytes)
            out_sha = compute_file_sha256(out_png)
            sidecar = result.to_sidecar_dict(output_file_name=out_png.name, output_sha256=out_sha)
            _atomic_write_json(_ensure_within(pg_dir, pg_dir / f"prep_{safe_recipe}.json"), sidecar)
            pg["last_preprocessing_recipe"] = clean_recipe
            self._save_documents_state()

            return {
                "schema_version": "p13_preprocessing_preview_v1",
                "document_id": doc["document_id"],
                "page_id": pg["page_id"],
                "recipe_name": clean_recipe,
                "output_mode": out_img.mode.value,
                "output_dimensions": {"width": out_img.width, "height": out_img.height},
                "steps": [rec.to_dict() for rec in result.step_records],
                "warnings": list(result.warnings),
                "preview_url": (
                    f"/api/documents/{doc['document_id']}/pages/{pg['page_id']}/image.png"
                    f"?recipe={safe_recipe}"
                ),
            }

    def run_segmentation(
        self,
        document_id: str,
        page_id: str,
        *,
        layout_config_name: str | None = None,
    ) -> dict[str, Any]:
        """Run Phase P03 layout & line segmentation on the original page image."""
        with self._lock:
            doc, pg = self._get_page_record(document_id, page_id)
            pg_dir = self._page_derived_dir(document_id, page_id)
            orig_path = _ensure_within(pg_dir, pg_dir / "original.png")
            if not orig_path.is_file():
                raise ApiNotFoundError(f"Page image not found for '{page_id}'.")
            cfg = self.checkpoint_registry.get_layout_config(
                doc["profile_id"],
                layout_config_name=layout_config_name,
            )
            ingested = load_page(orig_path, page_index=0)
            page_index = int(pg["page_index"])
            doc_id = doc["document_id"]
            pg_id = pg["page_id"]

        layout_res = segment_page_layout(
            ingested,
            config=cfg,
            document_id=doc_id,
            page_id=pg_id,
            page_index=page_index,
        )
        record = layout_res.to_record_dict()

        with self._lock:
            doc, pg = self._get_page_record(doc_id, pg_id)
            pg_dir = self._page_derived_dir(doc_id, pg_id)
            _atomic_write_json(_ensure_within(pg_dir, pg_dir / "layout.json"), record)
            pg["has_layout"] = True
            pg["line_count"] = len(record.get("lines", []))
            pg["requires_manual_review"] = bool(record.get("requires_manual_review", False))
            pg["last_layout_config_name"] = cfg.config_name
            self._save_documents_state()

        return {"layout": record}

    def get_layout(self, document_id: str, page_id: str) -> dict[str, Any]:
        """Return stored Phase P03 layout JSON for ``page_id``."""
        with self._lock:
            self._get_page_record(document_id, page_id)
            pg_dir = self._page_derived_dir(document_id, page_id)
            layout_path = _ensure_within(pg_dir, pg_dir / "layout.json")
            if not layout_path.is_file():
                raise ApiNotFoundError(
                    f"Layout has not been generated yet for page '{page_id}'. Run segmentation first."
                )
            return {"layout": json.loads(layout_path.read_text(encoding="utf-8"))}

    # ------------------------------------------------------------------
    # Line & Full-Page OCR/HTR Recognition + P12 Indexing
    # ------------------------------------------------------------------

    def recognize_page_sync(
        self,
        document_id: str,
        page_id: str,
        *,
        checkpoint_id: str | None = None,
        preprocessing_recipe: str = "no_preprocessing",
        layout_config_name: str | None = None,
        line_id: str | None = None,
        bbox: list[int] | dict[str, Any] | None = None,
        resegment: bool = False,
        extraction_mode: str = "ocr",
        progress_cb: Any = None,
    ) -> dict[str, Any]:
        """Execute full-page/single-line CRNN OCR or native PDF text extraction and index into FTS5."""
        clean_mode = (extraction_mode or "ocr").strip().lower()
        if clean_mode not in ("ocr", "native_text"):
            raise ApiValidationError(
                f"Unsupported extraction_mode {extraction_mode!r}; expected 'ocr' or 'native_text'."
            )

        if clean_mode == "native_text":
            return self._extract_native_pdf_lines_sync(
                document_id=document_id,
                page_id=page_id,
                progress_cb=progress_cb,
            )

        if progress_cb:
            progress_cb("Loading profile-bound CRNN checkpoint...")

        with self._lock:
            doc, pg = self._get_page_record(document_id, page_id)
            doc_id = doc["document_id"]
            pg_id = pg["page_id"]
            profile_id = doc["profile_id"]
            source_id = doc["source_id"]
            local_inspection_mode = bool(doc.get("local_inspection_mode", False))
            pg_dir = self._page_derived_dir(doc_id, pg_id)
            orig_path = _ensure_within(pg_dir, pg_dir / "original.png")
            if not orig_path.is_file():
                raise ApiNotFoundError(f"Page image not found for '{pg_id}'.")

        # Enforce governance + strict checkpoint resolution (never falls back across profiles).
        self._check_source_and_profile_governance(source_id, profile_id)
        recognizer, ckpt_entry = self.checkpoint_registry.get_recognizer(
            profile_id,
            checkpoint_id=checkpoint_id,
            preprocessing_recipe=preprocessing_recipe,
        )

        # Single-line recognition path
        if line_id is not None or bbox is not None:
            return self._recognize_single_line(
                doc_id=doc_id,
                pg_id=pg_id,
                orig_path=orig_path,
                recognizer=recognizer,
                ckpt_entry=ckpt_entry,
                line_id=line_id,
                bbox=bbox,
                progress_cb=progress_cb,
            )

        # Full-page recognition path: ensure P03 layout exists
        layout_path = _ensure_within(pg_dir, pg_dir / "layout.json")
        if resegment or not layout_path.is_file():
            if progress_cb:
                progress_cb("Segmenting page layout and text lines (Phase P03)...")
            seg_out = self.run_segmentation(doc_id, pg_id, layout_config_name=layout_config_name)
            layout_dict = seg_out["layout"]
        else:
            layout_dict = json.loads(layout_path.read_text(encoding="utf-8"))

        if progress_cb:
            progress_cb(f"Running CRNN recognition ({profile_id})...")

        ingested = load_page(orig_path, page_index=0)
        layout_lines = layout_dict.get("lines", [])

        crops: list[np.ndarray] = []
        line_ids: list[str] = []
        bboxes: list[list[int]] = []
        orders: list[int] = []
        for idx, ln in enumerate(layout_lines):
            bb = ln["original_bbox"]
            x0, y0, x1, y1 = int(bb["x_min"]), int(bb["y_min"]), int(bb["x_max"]), int(bb["y_max"])
            crop_arr = np.ascontiguousarray(ingested.image[y0:y1, x0:x1])
            crops.append(crop_arr)
            line_ids.append(str(ln["line_id"]))
            bboxes.append([x0, y0, x1, y1])
            orders.append(int(ln.get("order_index", idx)))

        try:
            preds = (
                recognizer.predict_batch(
                    crops,
                    document_ids=[doc_id] * len(crops),
                    page_ids=[pg_id] * len(crops),
                    line_ids=line_ids,
                    bboxes=bboxes,
                    reading_orders=orders,
                )
                if crops
                else ()
            )
        except Exception as exc:
            raise ApiValidationError(f"CRNN line recognition failed: {exc}") from exc

        with self._lock:
            doc, pg = self._get_page_record(doc_id, pg_id)
            rec_payload = {
                "schema_version": "p06_page_recognition_v1",
                "source_path": str(orig_path),
                "source_sha256": pg["page_image_sha256"],
                "document_id": doc_id,
                "page_id": pg_id,
                "page_index": int(pg["page_index"]),
                "source_mode": pg.get("source_mode", "scanned_image"),
                "profile_id": profile_id,
                "model_version": recognizer.config.model_version,
                "charset_version": recognizer.charset.charset_version,
                "preprocessing_recipe": recognizer.preprocessing_recipe,
                "layout_config_name": layout_dict.get("config_name"),
                "line_count": len(preds),
                "warnings": list(layout_dict.get("warnings", [])),
                "lines": [rec.to_dict() for rec in preds],
                "full_text_raw": "\n".join(rec.text_raw for rec in preds),
                "full_text_normalized": "\n".join(rec.text_normalized for rec in preds),
            }
            _atomic_write_json(_ensure_within(pg_dir, pg_dir / "recognition.json"), rec_payload)

            if progress_cb:
                progress_cb("Indexing multi-tier text into SQLite FTS5...")

            doc_meta = {
                "known_style": doc.get("writing_style"),
                "style_verified": doc.get("style_verified", False),
            }
            bundle = build_bundle_from_page_recognition(
                rec_payload,
                source_id=source_id,
                source_registry=self.source_registry,
                profile_registry=self.profile_registry,
                layout_payload=layout_dict,
                bibliographic=doc.get("bibliographic"),
                document_metadata=doc_meta,
                local_inspection_mode=local_inspection_mode,
            )
            with SearchIndexDB(self.index_db_path) as db:
                db.index_document_bundle(
                    bundle,
                    source_registry=self.source_registry,
                    profile_registry=self.profile_registry,
                    local_inspection_mode=local_inspection_mode,
                )

            pg["has_recognition"] = True
            pg["line_count"] = len(preds)
            pg["last_checkpoint_id"] = ckpt_entry.checkpoint_id
            pg["last_checkpoint_maturity"] = ckpt_entry.maturity_badge
            pg["last_preprocessing_recipe"] = recognizer.preprocessing_recipe
            pg["last_extraction_method"] = "crnn_ocr"
            self._save_documents_state()

            lines_out = self._query_page_lines_locked(doc_id, pg_id)
            return {
                "schema_version": "p13_recognition_result_v1",
                "document_id": doc_id,
                "page_id": pg_id,
                "profile_id": profile_id,
                "extraction_method": "crnn_ocr",
                "checkpoint": ckpt_entry.to_public_dict(),
                "preprocessing_recipe": recognizer.preprocessing_recipe,
                "layout_config_name": layout_dict.get("config_name"),
                "line_count": len(lines_out),
                "lines": lines_out,
                "warnings": list(layout_dict.get("warnings", [])),
                "confidence_disclaimer": (
                    "Confidence values are uncalibrated mean CTC probabilities and are not accuracy guarantees."
                ),
            }

    def _extract_native_pdf_lines_sync(
        self,
        *,
        document_id: str,
        page_id: str,
        progress_cb: Any = None,
    ) -> dict[str, Any]:
        """Extract embedded digital PDF text lines without treating them as OCR (Master Plan Section 4.2)."""
        if progress_cb:
            progress_cb("Extracting embedded digital PDF text layer (non-OCR)...")

        with self._lock:
            doc, pg = self._get_page_record(document_id, page_id)
            doc_id = doc["document_id"]
            pg_id = pg["page_id"]
            profile_id = doc["profile_id"]
            source_id = doc["source_id"]
            local_inspection_mode = bool(doc.get("local_inspection_mode", False))
            if doc.get("source_format") != "PDF" or pg.get("source_mode") not in ("native_text", "mixed"):
                raise ApiValidationError(
                    f"Page '{pg_id}' has source_mode={pg.get('source_mode')!r} and has no native PDF text layer."
                )
            upload_path = _ensure_within(self.workspace_dir, self.workspace_dir / doc["upload_rel_path"])
            pg_dir = self._page_derived_dir(doc_id, pg_id)
            orig_path = _ensure_within(pg_dir, pg_dir / "original.png")

        self._check_source_and_profile_governance(source_id, profile_id)
        spec = self.checkpoint_registry.get_profile_spec(profile_id)
        extracted = extract_digital_pdf_page_lines(
            upload_path,
            page_index=int(pg["page_index"]),
            image_width=int(pg["width"]),
            image_height=int(pg["height"]),
        )

        rec_lines: list[dict[str, Any]] = []
        for item in extracted:
            raw_txt = str(item["text_raw"])
            norm_txt, search_txt = derive_normalized_and_search_text(
                raw_txt,
                profile_id=spec.profile_id,
                normalization_policy_id=spec.normalization_policy_id,
            )
            rec_lines.append(
                {
                    "document_id": doc_id,
                    "page_id": pg_id,
                    "line_id": str(item["line_id"]),
                    "profile_id": spec.profile_id,
                    "bbox": list(item["bbox"]),  # type: ignore[arg-type]
                    "reading_order": int(item["order_index"]),
                    "text_raw": raw_txt,
                    "text_normalized": norm_txt,
                    "text_search": search_txt,
                    "confidence": None,
                    "model_version": "native_pdf_text_layer",
                    "charset_version": "unicode_native_text",
                    "normalization_profile": spec.normalization_policy_id,
                    "preprocessing_recipe": "none",
                    "review_status": "unreviewed",
                }
            )

        with self._lock:
            doc, pg = self._get_page_record(doc_id, page_id)
            rec_payload = {
                "schema_version": "p06_page_recognition_v1",
                "source_path": str(orig_path),
                "source_sha256": pg["page_image_sha256"],
                "document_id": doc_id,
                "page_id": pg_id,
                "page_index": int(pg["page_index"]),
                "source_mode": pg.get("source_mode", "native_text"),
                "extraction_method": "native_pdf_text",
                "profile_id": spec.profile_id,
                "model_version": "native_pdf_text_layer",
                "charset_version": "unicode_native_text",
                "preprocessing_recipe": "none",
                "layout_config_name": "pymupdf_native_text",
                "line_count": len(rec_lines),
                "warnings": ["native_pdf_text_layer_not_ocr"],
                "lines": rec_lines,
                "full_text_raw": "\n".join(x["text_raw"] for x in rec_lines),
                "full_text_normalized": "\n".join(x["text_normalized"] for x in rec_lines),
            }
            _atomic_write_json(_ensure_within(pg_dir, pg_dir / "recognition.json"), rec_payload)

            bundle = build_bundle_from_page_recognition(
                rec_payload,
                source_id=source_id,
                source_registry=self.source_registry,
                profile_registry=self.profile_registry,
                bibliographic=doc.get("bibliographic"),
                document_metadata={
                    "known_style": doc.get("writing_style"),
                    "style_verified": doc.get("style_verified", False),
                },
                local_inspection_mode=local_inspection_mode,
            )
            with SearchIndexDB(self.index_db_path) as db:
                db.index_document_bundle(
                    bundle,
                    source_registry=self.source_registry,
                    profile_registry=self.profile_registry,
                    local_inspection_mode=local_inspection_mode,
                )

            pg["has_recognition"] = True
            pg["line_count"] = len(rec_lines)
            pg["last_extraction_method"] = "native_pdf_text"
            self._save_documents_state()
            lines_out = self._query_page_lines_locked(doc_id, pg_id)
            return {
                "schema_version": "p13_recognition_result_v1",
                "document_id": doc_id,
                "page_id": pg_id,
                "profile_id": spec.profile_id,
                "extraction_method": "native_pdf_text",
                "honesty_notice": (
                    "Bu metin PDF içindeki gömülü dijital metin katmanından çıkarılmıştır (OCR değildir — Master Plan §4.2)."
                ),
                "line_count": len(lines_out),
                "lines": lines_out,
                "warnings": ["native_pdf_text_layer_not_ocr"],
            }

    def _recognize_single_line(
        self,
        *,
        doc_id: str,
        pg_id: str,
        orig_path: Path,
        recognizer: Any,
        ckpt_entry: Any,
        line_id: str | None,
        bbox: list[int] | dict[str, Any] | None,
        progress_cb: Any,
    ) -> dict[str, Any]:
        if progress_cb:
            progress_cb("Running single-line CRNN recognition...")

        ingested = load_page(orig_path, page_index=0)
        with self._lock:
            doc, pg = self._get_page_record(doc_id, pg_id)
            pg_dir = self._page_derived_dir(doc_id, pg_id)
            layout_path = _ensure_within(pg_dir, pg_dir / "layout.json")
            layout_dict = (
                json.loads(layout_path.read_text(encoding="utf-8")) if layout_path.is_file() else None
            )

        resolved_line_id = _validate_identifier(line_id, "line_id") if line_id else f"line_manual_{uuid.uuid4().hex[:6]}"
        resolved_order = 0
        resolved_stream = "primary"
        resolved_region_id = None
        resolved_region_class = None
        resolved_polygon = None

        if bbox is not None:
            if isinstance(bbox, list) and len(bbox) == 4:
                x0, y0, x1, y1 = [int(v) for v in bbox]
            elif isinstance(bbox, dict):
                x0, y0 = int(bbox["x_min"]), int(bbox["y_min"])
                x1, y1 = int(bbox["x_max"]), int(bbox["y_max"])
            else:
                raise ApiValidationError("bbox must be [x_min, y_min, x_max, y_max] or bbox object.")
        else:
            # Look up bbox from indexed lines or P03 layout
            found_bb = None
            with self._lock:
                with SearchIndexDB(self.index_db_path) as db:
                    row = db.connection.execute(
                        "SELECT * FROM indexed_lines WHERE line_uid = ?",
                        (make_line_uid(doc_id, pg_id, resolved_line_id),),
                    ).fetchone()
                    if row is not None and row["bbox_x_min"] is not None:
                        found_bb = [
                            int(row["bbox_x_min"]),
                            int(row["bbox_y_min"]),
                            int(row["bbox_x_max"]),
                            int(row["bbox_y_max"]),
                        ]
                        resolved_order = int(row["reading_order"])
                        resolved_stream = str(row["stream"])
                        resolved_region_id = row["region_id"]
                        resolved_region_class = row["region_class"]
                        resolved_polygon = json.loads(row["polygon_json"]) if row["polygon_json"] else None
            if found_bb is None and layout_dict is not None:
                for ln in layout_dict.get("lines", []):
                    if ln.get("line_id") == resolved_line_id:
                        bb = ln["original_bbox"]
                        found_bb = [int(bb["x_min"]), int(bb["y_min"]), int(bb["x_max"]), int(bb["y_max"])]
                        resolved_order = int(ln.get("order_index", 0))
                        resolved_stream = str(ln.get("stream", "primary"))
                        resolved_region_id = ln.get("region_id")
                        resolved_polygon = ln.get("original_polygon")
                        break
            if found_bb is None:
                raise ApiNotFoundError(
                    f"Line '{resolved_line_id}' has no bounding box on page '{pg_id}'."
                )
            x0, y0, x1, y1 = found_bb

        if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0 or x1 > ingested.width or y1 > ingested.height:
            raise ApiValidationError(
                f"Line bbox [{x0}, {y0}, {x1}, {y1}] is out of bounds for {ingested.width}x{ingested.height} page."
            )

        crop_arr = np.ascontiguousarray(ingested.image[y0:y1, x0:x1])
        try:
            pred = recognizer.predict_image_array(
                crop_arr,
                document_id=doc_id,
                page_id=pg_id,
                line_id=resolved_line_id,
                bbox=[x0, y0, x1, y1],
                reading_order=resolved_order,
            )
        except Exception as exc:
            raise ApiValidationError(f"Single-line CRNN recognition failed: {exc}") from exc

        with self._lock:
            doc, pg = self._get_page_record(doc_id, pg_id)
            rec_path = _ensure_within(pg_dir, pg_dir / "recognition.json")
            if rec_path.is_file():
                rec_payload = json.loads(rec_path.read_text(encoding="utf-8"))
            else:
                rec_payload = {
                    "schema_version": "p06_page_recognition_v1",
                    "source_path": str(orig_path),
                    "source_sha256": pg["page_image_sha256"],
                    "document_id": doc_id,
                    "page_id": pg_id,
                    "page_index": int(pg["page_index"]),
                    "source_mode": pg.get("source_mode", "scanned_image"),
                    "profile_id": doc["profile_id"],
                    "model_version": recognizer.config.model_version,
                    "charset_version": recognizer.charset.charset_version,
                    "preprocessing_recipe": recognizer.preprocessing_recipe,
                    "layout_config_name": layout_dict.get("config_name") if layout_dict else None,
                    "line_count": 0,
                    "warnings": [],
                    "lines": [],
                    "full_text_raw": "",
                    "full_text_normalized": "",
                }

            new_line_dict = pred.to_dict()
            new_line_dict["stream"] = resolved_stream
            if resolved_region_id:
                new_line_dict["region_id"] = resolved_region_id
            if resolved_region_class:
                new_line_dict["region_class"] = resolved_region_class
            if resolved_polygon:
                new_line_dict["polygon"] = resolved_polygon

            existing_lines = list(rec_payload.get("lines", []))
            # Preserve any existing human-edited lines from SQLite before re-indexing page
            with SearchIndexDB(self.index_db_path) as db:
                existing_rows = db.connection.execute(
                    "SELECT * FROM indexed_lines WHERE document_id = ? AND page_id = ?",
                    (doc_id, pg_id),
                ).fetchall()
                by_lid_db = {str(r["line_id"]): dict(r) for r in existing_rows}

            merged_lines: list[dict[str, Any]] = []
            replaced = False
            for item in existing_lines:
                lid = str(item["line_id"])
                if lid == resolved_line_id:
                    merged_lines.append(new_line_dict)
                    replaced = True
                else:
                    if lid in by_lid_db:
                        db_row = by_lid_db[lid]
                        item = dict(item)
                        item["text_raw"] = db_row["text_raw"]
                        item["initial_ocr_text_raw"] = db_row["initial_ocr_text_raw"]
                        item["review_status"] = db_row["review_status"]
                    merged_lines.append(item)
            if not replaced:
                merged_lines.append(new_line_dict)

            rec_payload["lines"] = merged_lines
            rec_payload["line_count"] = len(merged_lines)
            rec_payload["full_text_raw"] = "\n".join(str(x["text_raw"]) for x in merged_lines)
            rec_payload["full_text_normalized"] = "\n".join(str(x["text_normalized"]) for x in merged_lines)
            _atomic_write_json(rec_path, rec_payload)

            bundle = build_bundle_from_page_recognition(
                rec_payload,
                source_id=doc["source_id"],
                source_registry=self.source_registry,
                profile_registry=self.profile_registry,
                layout_payload=layout_dict,
                bibliographic=doc.get("bibliographic"),
                document_metadata={
                    "known_style": doc.get("writing_style"),
                    "style_verified": doc.get("style_verified", False),
                },
                local_inspection_mode=bool(doc.get("local_inspection_mode", False)),
            )
            with SearchIndexDB(self.index_db_path) as db:
                db.index_document_bundle(
                    bundle,
                    source_registry=self.source_registry,
                    profile_registry=self.profile_registry,
                    local_inspection_mode=bool(doc.get("local_inspection_mode", False)),
                )

            pg["has_recognition"] = True
            pg["line_count"] = len(merged_lines)
            pg["last_checkpoint_id"] = ckpt_entry.checkpoint_id
            pg["last_checkpoint_maturity"] = ckpt_entry.maturity_badge
            self._save_documents_state()

            lines_out = self._query_page_lines_locked(doc_id, pg_id)
            target_line = next((ln for ln in lines_out if ln["line_id"] == resolved_line_id), None)
            return {
                "schema_version": "p13_recognition_result_v1",
                "document_id": doc_id,
                "page_id": pg_id,
                "profile_id": doc["profile_id"],
                "checkpoint": ckpt_entry.to_public_dict(),
                "preprocessing_recipe": recognizer.preprocessing_recipe,
                "line_count": len(lines_out),
                "recognized_line": target_line,
                "lines": lines_out,
                "confidence_disclaimer": (
                    "Confidence values are uncalibrated mean CTC probabilities and are not accuracy guarantees."
                ),
            }

    def submit_recognition_job(
        self,
        document_id: str,
        page_id: str,
        payload: dict[str, Any],
        *,
        sync: bool = False,
    ) -> dict[str, Any]:
        """Validate inputs upfront and submit page/line CRNN recognition to the background worker."""
        with self._lock:
            doc, pg = self._get_page_record(document_id, page_id)
            doc_id = doc["document_id"]
            pg_id = pg["page_id"]
            profile_id = doc["profile_id"]
            source_id = doc["source_id"]

        checkpoint_id = payload.get("checkpoint_id")
        if checkpoint_id is not None:
            checkpoint_id = str(checkpoint_id).strip() or None
        preprocessing_recipe = str(payload.get("preprocessing_recipe") or "no_preprocessing").strip()
        layout_config_name = payload.get("layout_config_name")
        if layout_config_name is not None:
            layout_config_name = str(layout_config_name).strip() or None
        line_id = payload.get("line_id")
        if line_id is not None:
            line_id = str(line_id).strip() or None
        bbox = payload.get("bbox")
        resegment = bool(payload.get("resegment", False))
        extraction_mode = str(payload.get("extraction_mode") or "ocr").strip().lower()
        if extraction_mode not in ("ocr", "native_text"):
            raise ApiValidationError(
                f"Unsupported extraction_mode {extraction_mode!r}; expected 'ocr' or 'native_text'."
            )

        # Fail fast synchronously on governance, locked profile, missing/mismatched checkpoint, or bad recipe.
        self._check_source_and_profile_governance(source_id, profile_id)
        if extraction_mode == "ocr":
            self.checkpoint_registry.resolve_checkpoint(profile_id, checkpoint_id=checkpoint_id)
            try:
                load_preprocessing_recipe(preprocessing_recipe)
            except Exception as exc:
                raise ApiValidationError(f"Invalid preprocessing recipe {preprocessing_recipe!r}: {exc}") from exc
        else:
            if doc.get("source_format") != "PDF" or pg.get("source_mode") not in ("native_text", "mixed"):
                raise ApiValidationError(
                    f"Page '{pg_id}' has no embedded PDF text layer (source_mode={pg.get('source_mode')!r})."
                )

        job = self.jobs.submit(
            job_type="extract_native_text" if extraction_mode == "native_text" else ("recognize_line" if (line_id or bbox) else "recognize_page"),
            document_id=doc_id,
            page_id=pg_id,
            profile_id=profile_id,
            fn=lambda progress_cb: self.recognize_page_sync(
                doc_id,
                pg_id,
                checkpoint_id=checkpoint_id,
                preprocessing_recipe=preprocessing_recipe,
                layout_config_name=layout_config_name,
                line_id=line_id,
                bbox=bbox,
                resegment=resegment,
                extraction_mode=extraction_mode,
                progress_cb=progress_cb,
            ),
        )
        if sync:
            return self.jobs.wait_for(job.job_id)
        return job.to_dict()

    # ------------------------------------------------------------------
    # Lines Listing, Diplomatic Correction & Audit Trail
    # ------------------------------------------------------------------

    def _query_page_lines_locked(self, document_id: str, page_id: str) -> list[dict[str, Any]]:
        with SearchIndexDB(self.index_db_path) as db:
            rows = db.connection.execute(
                """
                SELECT * FROM indexed_lines
                WHERE document_id = ? AND page_id = ?
                ORDER BY
                    CASE stream
                        WHEN 'primary' THEN 0
                        WHEN 'footnote' THEN 1
                        WHEN 'marginalia' THEN 2
                        ELSE 3
                    END,
                    reading_order ASC,
                    line_id ASC
                """,
                (document_id, page_id),
            ).fetchall()

        out: list[dict[str, Any]] = []
        for r in rows:
            bbox = (
                {
                    "x_min": int(r["bbox_x_min"]),
                    "y_min": int(r["bbox_y_min"]),
                    "x_max": int(r["bbox_x_max"]),
                    "y_max": int(r["bbox_y_max"]),
                    "coordinate_frame": str(r["bbox_frame"] or "original_page"),
                }
                if r["bbox_x_min"] is not None
                else None
            )
            out.append(
                {
                    "line_uid": str(r["line_uid"]),
                    "document_id": str(r["document_id"]),
                    "page_id": str(r["page_id"]),
                    "page_index": int(r["page_index"]),
                    "line_id": str(r["line_id"]),
                    "profile_id": str(r["profile_id"]),
                    "language_code": str(r["language_code"]),
                    "script_code": str(r["script_code"]),
                    "reading_direction": str(r["reading_direction"]),
                    "stream": str(r["stream"]),
                    "region_id": r["region_id"],
                    "region_class": r["region_class"],
                    "anchor_line_id": r["anchor_line_id"],
                    "reading_order": int(r["reading_order"]),
                    "bbox": bbox,
                    "polygon": json.loads(r["polygon_json"]) if r["polygon_json"] else None,
                    "confidence": float(r["confidence"]) if r["confidence"] is not None else None,
                    "review_status": str(r["review_status"]),
                    "has_uncertainty": bool(r["has_uncertainty"]),
                    "special_tokens_used": json.loads(r["special_tokens_json"]),
                    "initial_ocr_text_raw": r["initial_ocr_text_raw"],
                    "text_raw": str(r["text_raw"]),
                    "text_normalized": str(r["text_normalized"]),
                    "text_search_strict": str(r["text_search_strict"]),
                    "text_search_broad": str(r["text_search_broad"]),
                }
            )
        return out

    def list_page_lines(self, document_id: str, page_id: str) -> dict[str, Any]:
        """Return indexed/recognized lines for a page in logical reading order."""
        with self._lock:
            doc, pg = self._get_page_record(document_id, page_id)
            lines = self._query_page_lines_locked(doc["document_id"], pg["page_id"])
            return {
                "schema_version": "p13_page_lines_v1",
                "document_id": doc["document_id"],
                "page_id": pg["page_id"],
                "profile_id": doc["profile_id"],
                "reading_direction": doc["reading_direction"],
                "extraction_method": pg.get("last_extraction_method", "crnn_ocr"),
                "lines": lines,
            }

    def update_line_transcription(
        self,
        document_id: str,
        page_id: str,
        line_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Save inline diplomatic edit via P12 ``update_line_transcription`` while preserving ``initial_ocr_text_raw``."""
        new_text_raw = payload.get("text_raw")
        if not isinstance(new_text_raw, str):
            raise ApiValidationError("'text_raw' must be a string.")
        raw_ann_type = str(payload.get("annotation_type") or "text_line").strip()
        try:
            ann_type = AnnotationType(raw_ann_type)
        except ValueError as exc:
            raise ApiValidationError(f"Invalid annotation_type {raw_ann_type!r}.") from exc

        try:
            special_tokens, _ = validate_raw_transcription(new_text_raw, ann_type)
        except Exception as exc:
            raise ApiValidationError(str(exc)) from exc

        review_status = str(payload.get("review_status") or "corrected").strip()
        actor_id = str(payload.get("actor_id") or "reviewer_ui").strip() or "reviewer_ui"
        note = str(payload.get("note") or "").strip()

        with self._lock:
            doc, pg = self._get_page_record(document_id, page_id)
            clean_lid = _validate_identifier(line_id, "line_id")
            l_uid = make_line_uid(doc["document_id"], pg["page_id"], clean_lid)

            with SearchIndexDB(self.index_db_path) as db:
                try:
                    update_res = db.update_line_transcription(
                        l_uid,
                        new_text_raw,
                        review_status=review_status,
                        actor_id=actor_id,
                        note=note,
                        profile_registry=self.profile_registry,
                    )
                except SearchError as exc:
                    raise ApiNotFoundError(str(exc)) from exc

                with db.connection:
                    db.connection.execute(
                        "UPDATE indexed_lines SET special_tokens_json = ? WHERE line_uid = ?",
                        (json.dumps(list(special_tokens), ensure_ascii=False), l_uid),
                    )
                history = db.get_line_correction_history(l_uid)

            lines = self._query_page_lines_locked(doc["document_id"], pg["page_id"])
            updated_line = next((ln for ln in lines if ln["line_id"] == clean_lid), None)
            return {
                "schema_version": "p13_line_correction_v1",
                "update": update_res,
                "line": updated_line,
                "history": history,
            }

    def get_line_history(self, document_id: str, page_id: str, line_id: str) -> dict[str, Any]:
        """Return chronological correction audit trail for a line."""
        with self._lock:
            doc, pg = self._get_page_record(document_id, page_id)
            clean_lid = _validate_identifier(line_id, "line_id")
            l_uid = make_line_uid(doc["document_id"], pg["page_id"], clean_lid)
            with SearchIndexDB(self.index_db_path) as db:
                exists = db.connection.execute(
                    "SELECT 1 FROM indexed_lines WHERE line_uid = ?",
                    (l_uid,),
                ).fetchone()
                if exists is None:
                    raise ApiNotFoundError(f"Line '{clean_lid}' not found on page '{pg['page_id']}'.")
                history = db.get_line_correction_history(l_uid)
            return {
                "line_uid": l_uid,
                "document_id": doc["document_id"],
                "page_id": pg["page_id"],
                "line_id": clean_lid,
                "history": history,
            }

    # ------------------------------------------------------------------
    # Multi-Script Search & Structured Export (Phase P12)
    # ------------------------------------------------------------------

    def search(
        self,
        *,
        query: str,
        tier: str = "strict",
        match_mode: str = "substring",
        profile_ids: tuple[str, ...] = (),
        language_codes: tuple[str, ...] = (),
        script_codes: tuple[str, ...] = (),
        document_ids: tuple[str, ...] = (),
        include_streams: tuple[str, ...] = (),
        min_confidence: float | None = None,
        limit: int = 100,
        redact_non_public: bool = True,
    ) -> dict[str, Any]:
        """Run Phase P12 multi-script search with HarfBuzz-safe HTML highlights."""
        if not isinstance(query, str) or not query.strip():
            raise ApiValidationError("Search query must be a non-empty string.")
        if tier not in VALID_SEARCH_TIERS:
            raise ApiValidationError(f"Invalid search tier {tier!r}; expected {sorted(VALID_SEARCH_TIERS)}.")
        if match_mode not in VALID_MATCH_MODES:
            raise ApiValidationError(
                f"Invalid match_mode {match_mode!r}; expected {sorted(VALID_MATCH_MODES)}."
            )

        filters = SearchFilters(
            profile_ids=tuple(p for p in profile_ids if p),
            language_codes=tuple(l for l in language_codes if l),
            script_codes=tuple(s for s in script_codes if s),
            document_ids=tuple(d for d in document_ids if d),
            include_streams=tuple(st for st in include_streams if st),
            min_confidence=min_confidence,
        )

        with self._lock:
            with SearchIndexDB(self.index_db_path) as db:
                try:
                    resp = search_index(
                        db,
                        query,
                        tier=tier,  # type: ignore[arg-type]
                        match_mode=match_mode,  # type: ignore[arg-type]
                        filters=filters,
                        limit=max(1, min(500, int(limit))),
                        redact_non_public=redact_non_public,
                        profile_registry=self.profile_registry,
                    )
                except SearchGovernanceError as exc:
                    raise ApiGovernanceError(str(exc)) from exc
                except SearchError as exc:
                    raise ApiValidationError(str(exc)) from exc

        import html

        payload = resp.to_dict()
        for hit_obj, hit_dict in zip(resp.hits, payload["hits"]):
            hit_dict["highlighted_html"] = (
                html.escape(hit_obj.text_raw, quote=False)
                if hit_obj.redacted_for_privacy
                else render_highlighted_html(hit_obj.text_raw, hit_obj.match_spans_raw)
            )
        return payload

    def export_document(
        self,
        document_id: str,
        *,
        fmt: str = "json",
        text_tier: str = "diplomatic",
        redact_non_public: bool = True,
    ) -> tuple[bytes, str, str]:
        """Export an indexed document in ``json``, ``txt``, ``csv``, ``jsonl``, or ``html`` format."""
        clean_fmt = (fmt or "json").strip().lower()
        clean_tier = (text_tier or "diplomatic").strip().lower()
        if clean_fmt not in ("json", "txt", "csv", "jsonl", "html"):
            raise ApiValidationError(
                f"Unsupported export format {fmt!r}; expected one of json, txt, csv, jsonl, html."
            )
        if clean_tier not in ("diplomatic", "normalized"):
            raise ApiValidationError(
                f"Unsupported text_tier {text_tier!r}; expected 'diplomatic' or 'normalized'."
            )

        with self._lock:
            doc = self._get_doc_record(document_id)
            doc_id = doc["document_id"]
            with SearchIndexDB(self.index_db_path) as db:
                try:
                    bundle = db.export_document_bundle(doc_id, redact_non_public=redact_non_public)
                except SearchError as exc:
                    raise ApiValidationError(
                        f"Document '{doc_id}' has no indexed OCR results yet. Run recognition first."
                    ) from exc

        if clean_fmt == "json":
            rendered = export_bundle_to_json(bundle, redact_non_public=redact_non_public)
            return rendered.encode("utf-8"), "application/json; charset=utf-8", f"{doc_id}_bundle.json"
        if clean_fmt == "txt":
            rendered = export_bundle_to_txt(
                bundle,
                text_tier=clean_tier,  # type: ignore[arg-type]
                redact_non_public=redact_non_public,
            )
            return rendered.encode("utf-8"), "text/plain; charset=utf-8", f"{doc_id}_{clean_tier}.txt"
        if clean_fmt == "csv":
            rendered = export_bundle_to_csv(bundle, redact_non_public=redact_non_public)
            return rendered.encode("utf-8"), "text/csv; charset=utf-8", f"{doc_id}_lines.csv"
        if clean_fmt == "jsonl":
            rendered = export_bundle_to_jsonl(bundle, redact_non_public=redact_non_public)
            return rendered.encode("utf-8"), "application/x-ndjson; charset=utf-8", f"{doc_id}_lines.jsonl"

        rendered = export_bundle_to_html(bundle, redact_non_public=redact_non_public)
        return rendered.encode("utf-8"), "text/html; charset=utf-8", f"{doc_id}_reader.html"
