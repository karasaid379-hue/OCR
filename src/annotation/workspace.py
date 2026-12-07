"""Thread-safe local annotation workspace service coordinating P01 ingestion, P03 seeding, and P04 persistence."""

from __future__ import annotations

from dataclasses import replace
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any

from PIL import Image

from src.annotation.exceptions import (
    AnnotationStorageError,
    AnnotationValidationError,
    ReviewWorkflowError,
    SourceAccessBlockedError,
)
from src.annotation.models import (
    ActorRole,
    AuditAction,
    AuditEvent,
    LineAnnotationRecord,
    PageAnnotationDocument,
    build_derived_texts_for_line,
    new_event_id,
    utc_now_iso,
)
from src.annotation.policy import (
    SPECIAL_TOKENS_V1,
    AnnotationType,
    DiacriticsStatus,
    ReviewStatus,
)
from src.annotation.storage import (
    assert_not_in_raw_data,
    load_page_annotations,
    save_page_annotations,
    slice_line_crop_png_bytes,
)
from src.datasets.profiles import ProfileRegistry, ProfileSpec
from src.datasets.source_registry import DEFAULT_SOURCE_REGISTRY_PATH, SourceRegistry
from src.ingestion.service import load_page
from src.ingestion.validators import sanitize_filename
from src.layout_analysis.models import (
    BoundingBox,
    CoordinateFrame,
    LayoutConfig,
    ReadingDirection,
    StreamKind,
)
from src.layout_analysis.pipeline import segment_page_layout

LOGGER = logging.getLogger("miras_ocr.annotation.workspace")


class AnnotationWorkspaceService:
    """Local workspace backend managing page registration, crops, saving, reloading, and second review."""

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        source_registry: SourceRegistry | None = None,
        registry_path: str | Path | None = None,
        profile_registry: ProfileRegistry | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.workspace_dir = assert_not_in_raw_data(workspace_dir)
        self.annotations_dir = (self.workspace_dir / "annotations").resolve()
        self.crops_dir = (self.workspace_dir / "crops").resolve()
        self.index_path = (self.workspace_dir / "workspace_pages.json").resolve()

        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.annotations_dir.mkdir(parents=True, exist_ok=True)
        self.crops_dir.mkdir(parents=True, exist_ok=True)

        self.profile_registry = profile_registry or ProfileRegistry.from_yaml_file()
        if source_registry is not None:
            self.source_registry = source_registry
        else:
            reg_path = Path(registry_path) if registry_path is not None else DEFAULT_SOURCE_REGISTRY_PATH
            self.source_registry = SourceRegistry.from_csv(
                reg_path,
                profile_registry=self.profile_registry,
            )

        self._pages: dict[str, dict[str, Any]] = {}
        self._seed_boxes: dict[str, list[dict[str, Any]]] = {}
        self._load_index()

    def _load_index(self) -> None:
        if not self.index_path.exists():
            self._pages = {}
            return
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AnnotationStorageError(f"Failed to load workspace index '{self.index_path}': {exc}") from exc
        if not isinstance(raw, dict) or not isinstance(raw.get("pages"), dict):
            raise AnnotationStorageError("Workspace index must be a JSON object with a 'pages' mapping.")
        self._pages = raw["pages"]

    def _save_index(self) -> None:
        payload = {"schema_version": "p04_workspace_index_v1", "pages": self._pages}
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.index_path)

    def _annotation_file_for_page(self, page_id: str) -> Path:
        safe_id = sanitize_filename(page_id)
        return (self.annotations_dir / f"{safe_id}.annotations.json").resolve()

    def _get_registered_entry(self, page_id: str) -> dict[str, Any]:
        if page_id not in self._pages:
            raise AnnotationValidationError(f"Page '{page_id}' is not registered in this workspace.")
        return self._pages[page_id]

    def _empty_page_document(self, entry: dict[str, Any]) -> PageAnnotationDocument:
        spec = self.profile_registry.get(entry["profile_id"], allow_aliases=False)
        return PageAnnotationDocument(
            schema_version="p04_page_annotations_v1",
            saved_at_utc=utc_now_iso(),
            source_id=entry["source_id"],
            document_id=entry["document_id"],
            page_id=entry["page_id"],
            page_index=int(entry["page_index"]),
            page_image_rel_path=entry["page_image_rel_path"],
            page_image_sha256=entry["page_image_sha256"],
            page_width=int(entry["page_width"]),
            page_height=int(entry["page_height"]),
            profile_id=spec.profile_id,
            language_code=spec.language_code,
            script_code=spec.script_code,
            reading_direction=spec.reading_direction,
            text_modality=spec.text_modality,
            handwriting_style=entry.get("handwriting_style"),
            writer_id=entry.get("writer_id"),
            normalization_policy_id=spec.normalization_policy_id,
            lines=(),
        )

    def _load_or_init_document(self, entry: dict[str, Any]) -> PageAnnotationDocument:
        ann_path = self._annotation_file_for_page(entry["page_id"])
        if ann_path.exists():
            return load_page_annotations(ann_path, verify_image_path=entry["image_path"])
        return self._empty_page_document(entry)

    def register_page(
        self,
        *,
        source_id: str,
        document_id: str,
        page_id: str,
        image_path: str | Path,
        page_index: int = 0,
        profile_id: str | None = None,
        handwriting_style: str | None = None,
        writer_id: str | None = None,
        seed_from_p03: bool = False,
    ) -> dict[str, Any]:
        """Register an immutable scan/PDF page in the workspace after enforcing license & privacy rules."""
        with self._lock:
            eligibility = self.source_registry.check_annotation_eligibility(source_id)
            if not eligibility.eligible:
                raise SourceAccessBlockedError(
                    f"Source '{source_id}' is blocked from annotation: {', '.join(eligibility.reasons)}."
                )
            src_rec = self.source_registry.get(source_id)
            resolved_profile = profile_id or src_rec.profile_id
            canonical_profile, _ = self.profile_registry.resolve_profile_id(
                resolved_profile, allow_aliases=True
            )
            if canonical_profile != src_rec.profile_id:
                raise AnnotationValidationError(
                    f"Requested profile '{canonical_profile}' does not match source '{source_id}' "
                    f"profile '{src_rec.profile_id}'."
                )

            resolved_style = handwriting_style
            if src_rec.text_modality == "handwritten" and not resolved_style:
                resolved_style = src_rec.handwriting_or_print_style or None

            spec = self.profile_registry.validate_profile_metadata(
                canonical_profile,
                handwriting_style=resolved_style if src_rec.text_modality == "handwritten" else None,
                allow_aliases=False,
            )

            clean_writer_id: str | None = writer_id.strip() if isinstance(writer_id, str) and writer_id.strip() else None
            if clean_writer_id is not None and spec.text_modality != "handwritten":
                raise AnnotationValidationError(
                    f"writer_id should only be recorded for handwritten profiles, not '{spec.profile_id}'."
                )

            img_path = Path(image_path).resolve()
            ingested = load_page(img_path, page_index=page_index)
            try:
                rel_img = img_path.relative_to(self.workspace_dir).as_posix()
            except ValueError:
                rel_img = img_path.name

            entry = {
                "source_id": source_id,
                "document_id": document_id,
                "page_id": page_id,
                "page_index": int(page_index),
                "image_path": str(img_path),
                "page_image_rel_path": rel_img,
                "page_image_sha256": ingested.source_sha256,
                "page_width": int(ingested.width),
                "page_height": int(ingested.height),
                "profile_id": spec.profile_id,
                "handwriting_style": resolved_style if spec.text_modality == "handwritten" else None,
                "writer_id": clean_writer_id,
                "license_status": src_rec.license_status.value,
                "license_warnings": list(eligibility.warnings),
            }
            self._pages[page_id] = entry
            self._save_index()

            if seed_from_p03:
                self.seed_p03_boxes(page_id)

            LOGGER.info(
                "Registered page '%s' (source='%s', profile='%s', %dx%d).",
                page_id,
                source_id,
                spec.profile_id,
                ingested.width,
                ingested.height,
            )
            return self.get_page_bundle(page_id)

    def seed_p03_boxes(self, page_id: str) -> list[dict[str, Any]]:
        """Run Phase P03 layout segmentation to generate untranscribed candidate line boxes."""
        with self._lock:
            entry = self._get_registered_entry(page_id)
            spec = self.profile_registry.get(entry["profile_id"], allow_aliases=False)
            ingested = load_page(entry["image_path"], page_index=int(entry["page_index"]))
            cfg = LayoutConfig(
                config_name=f"p04_seed_{spec.profile_id}",
                profile_id=spec.profile_id,
                reading_direction=ReadingDirection(spec.reading_direction),
            )
            layout_res = segment_page_layout(
                ingested,
                config=cfg,
                document_id=entry["document_id"],
                page_id=page_id,
                page_index=int(entry["page_index"]),
            )
            seeds: list[dict[str, Any]] = []
            for ln in layout_res.lines:
                seeds.append(
                    {
                        "line_id": ln.line_id,
                        "order_index": ln.order_index,
                        "stream": ln.stream.value,
                        "region_id": ln.region_id,
                        "bbox": ln.original_bbox.to_dict(),
                    }
                )
            self._seed_boxes[page_id] = seeds
            return list(seeds)

    def list_pages(self) -> list[dict[str, Any]]:
        """Return lightweight summaries of all pages registered in this workspace."""
        with self._lock:
            items: list[dict[str, Any]] = []
            for page_id in sorted(self._pages):
                entry = self._pages[page_id]
                ann_path = self._annotation_file_for_page(page_id)
                line_count = 0
                if ann_path.exists():
                    doc = self._load_or_init_document(entry)
                    line_count = len(doc.lines)
                items.append(
                    {
                        "page_id": entry["page_id"],
                        "document_id": entry["document_id"],
                        "source_id": entry["source_id"],
                        "profile_id": entry["profile_id"],
                        "handwriting_style": entry.get("handwriting_style"),
                        "license_status": entry["license_status"],
                        "page_width": entry["page_width"],
                        "page_height": entry["page_height"],
                        "line_count": line_count,
                    }
                )
            return items

    def list_profiles(self) -> dict[str, Any]:
        """Return all registered profiles and documented special tokens."""
        return {
            "profiles": [p.to_dict() for p in self.profile_registry.list_profiles()],
            "special_tokens": dict(SPECIAL_TOKENS_V1),
        }

    def get_page_bundle(self, page_id: str) -> dict[str, Any]:
        """Return page metadata, governance status, saved annotation JSON, and P03 seed boxes."""
        with self._lock:
            entry = self._get_registered_entry(page_id)
            src_rec = self.source_registry.get(entry["source_id"])
            eligibility = self.source_registry.check_annotation_eligibility(entry["source_id"])
            train_elig = self.source_registry.check_training_eligibility(entry["source_id"])
            spec: ProfileSpec = self.profile_registry.get(entry["profile_id"], allow_aliases=False)
            doc = self._load_or_init_document(entry)
            ann_path = self._annotation_file_for_page(page_id)
            return {
                "page_id": page_id,
                "annotation_file": str(ann_path),
                "annotation_exists_on_disk": ann_path.exists(),
                "profile": spec.to_dict(),
                "source_governance": {
                    "source_id": src_rec.source_id,
                    "title_or_work": src_rec.title_or_work,
                    "license_status": src_rec.license_status.value,
                    "license_name_or_terms": src_rec.license_name_or_terms,
                    "permitted_uses": [u.value for u in src_rec.permitted_uses],
                    "contains_personal_or_private_data": src_rec.contains_personal_or_private_data,
                    "access_control_policy": src_rec.access_control_policy.value,
                    "training_eligible": train_elig.eligible,
                    "training_block_reasons": list(train_elig.reasons),
                    "warnings": list(eligibility.warnings),
                },
                "document": doc.to_dict(),
                "seed_boxes": list(self._seed_boxes.get(page_id, [])),
            }

    def reload_page(self, page_id: str) -> dict[str, Any]:
        """Re-read and verify saved annotation JSON from disk for ``page_id``."""
        with self._lock:
            entry = self._get_registered_entry(page_id)
            ann_path = self._annotation_file_for_page(page_id)
            if not ann_path.exists():
                raise AnnotationStorageError(f"No saved annotation file exists yet for page '{page_id}'.")
            load_page_annotations(ann_path, verify_image_path=entry["image_path"])
            return self.get_page_bundle(page_id)

    def render_page_png_bytes(self, page_id: str) -> bytes:
        """Encode the immutable registered page image as lossless PNG bytes."""
        with self._lock:
            entry = self._get_registered_entry(page_id)
            ingested = load_page(entry["image_path"], page_index=int(entry["page_index"]))
            pil_img = Image.fromarray(ingested.image)
            buf = BytesIO()
            pil_img.save(buf, format="PNG")
            return buf.getvalue()

    def render_crop_png_bytes(
        self, page_id: str, x_min: int, y_min: int, x_max: int, y_max: int
    ) -> bytes:
        """Slice and encode a line crop preview PNG directly from the immutable page."""
        with self._lock:
            entry = self._get_registered_entry(page_id)
            ingested = load_page(entry["image_path"], page_index=int(entry["page_index"]))
            return slice_line_crop_png_bytes(ingested.image, x_min, y_min, x_max, y_max)

    def upsert_line(self, page_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Create or update a line bounding box and transcription, persisting JSON and PNG crop."""
        with self._lock:
            entry = self._get_registered_entry(page_id)
            doc = self._load_or_init_document(entry)

            line_id = str(payload.get("line_id") or "").strip()
            if not line_id:
                existing_nums = [
                    int(ln.line_id.split("_")[-1])
                    for ln in doc.lines
                    if ln.line_id.startswith("line_") and ln.line_id.split("_")[-1].isdigit()
                ]
                next_num = (max(existing_nums) + 1) if existing_nums else (len(doc.lines) + 1)
                line_id = f"line_{next_num:04d}"

            bbox_raw = payload.get("bbox")
            if not isinstance(bbox_raw, dict):
                raise AnnotationValidationError("Payload must include 'bbox' object.")
            new_bbox = BoundingBox(
                x_min=int(bbox_raw["x_min"]),
                y_min=int(bbox_raw["y_min"]),
                x_max=int(bbox_raw["x_max"]),
                y_max=int(bbox_raw["y_max"]),
                coordinate_frame=CoordinateFrame.ORIGINAL_PAGE,
            )

            annotation_type = AnnotationType(str(payload.get("annotation_type", "text_line")))
            stream = StreamKind(str(payload.get("stream", "primary")))
            diacritics_status = DiacriticsStatus(str(payload.get("diacritics_status", "absent")))
            # Preserve text_raw verbatim (do NOT strip or normalize).
            raw_val = payload.get("text_raw")
            if not isinstance(raw_val, str):
                raise AnnotationValidationError("text_raw must be provided as a string.")
            text_raw = raw_val

            annotator_id = str(payload.get("annotator_id") or "").strip()
            if not annotator_id:
                raise AnnotationValidationError("annotator_id must be a non-empty string.")

            uncertainty_notes = str(payload.get("uncertainty_notes") or "")
            order_index_raw = payload.get("order_index")
            region_id = payload.get("region_id")
            now_ts = utc_now_iso()

            norm_text, search_text, tokens_used, has_unc_tok = build_derived_texts_for_line(
                text_raw,
                profile_id=doc.profile_id,
                normalization_policy_id=doc.normalization_policy_id,
                annotation_type=annotation_type,
            )
            has_uncertainty = bool(payload.get("has_uncertainty", False)) or has_unc_tok or bool(uncertainty_notes.strip())

            existing_idx = next((i for i, ln in enumerate(doc.lines) if ln.line_id == line_id), None)
            lines_list = list(doc.lines)

            if existing_idx is None:
                order_index = int(order_index_raw) if order_index_raw is not None else len(lines_list)
                event = AuditEvent(
                    event_id=new_event_id(),
                    timestamp_utc=now_ts,
                    actor_id=annotator_id,
                    actor_role=ActorRole.ANNOTATOR,
                    action=AuditAction.CREATED,
                    previous_text_raw=None,
                    new_text_raw=text_raw,
                    previous_bbox=None,
                    new_bbox=new_bbox,
                    previous_review_status=None,
                    new_review_status=ReviewStatus.PENDING_REVIEW,
                    comment=str(payload.get("comment") or ""),
                )
                new_rec = LineAnnotationRecord(
                    line_id=line_id,
                    order_index=order_index,
                    stream=stream,
                    region_id=region_id,
                    annotation_type=annotation_type,
                    bbox=new_bbox,
                    polygon=None,
                    crop_rel_path=None,
                    crop_sha256=None,
                    text_raw=text_raw,
                    text_normalized=norm_text,
                    text_search=search_text,
                    diacritics_status=diacritics_status,
                    special_tokens_used=tokens_used,
                    has_uncertainty=has_uncertainty,
                    uncertainty_notes=uncertainty_notes,
                    annotator_id=annotator_id,
                    annotated_at_utc=now_ts,
                    review_status=ReviewStatus.PENDING_REVIEW,
                    reviewer_id=None,
                    reviewed_at_utc=None,
                    audit_trail=(event,),
                )
                lines_list.append(new_rec)
            else:
                prev = lines_list[existing_idx]
                order_index = int(order_index_raw) if order_index_raw is not None else prev.order_index
                action = AuditAction.BOX_ADJUSTED if (prev.bbox != new_bbox and prev.text_raw == text_raw) else AuditAction.UPDATED
                event = AuditEvent(
                    event_id=new_event_id(),
                    timestamp_utc=now_ts,
                    actor_id=annotator_id,
                    actor_role=ActorRole.ANNOTATOR,
                    action=action,
                    previous_text_raw=prev.text_raw,
                    new_text_raw=text_raw,
                    previous_bbox=prev.bbox,
                    new_bbox=new_bbox,
                    previous_review_status=prev.review_status,
                    new_review_status=ReviewStatus.PENDING_REVIEW,
                    comment=str(payload.get("comment") or ""),
                )
                updated_rec = LineAnnotationRecord(
                    line_id=line_id,
                    order_index=order_index,
                    stream=stream,
                    region_id=region_id,
                    annotation_type=annotation_type,
                    bbox=new_bbox,
                    polygon=prev.polygon,
                    crop_rel_path=prev.crop_rel_path,
                    crop_sha256=prev.crop_sha256,
                    text_raw=text_raw,
                    text_normalized=norm_text,
                    text_search=search_text,
                    diacritics_status=diacritics_status,
                    special_tokens_used=tokens_used,
                    has_uncertainty=has_uncertainty,
                    uncertainty_notes=uncertainty_notes,
                    annotator_id=annotator_id,
                    annotated_at_utc=now_ts,
                    review_status=ReviewStatus.PENDING_REVIEW,
                    reviewer_id=None,
                    reviewed_at_utc=None,
                    audit_trail=prev.audit_trail + (event,),
                )
                lines_list[existing_idx] = updated_rec

            lines_list.sort(key=lambda ln: (ln.order_index, ln.line_id))
            updated_doc = replace(doc, saved_at_utc=now_ts, lines=tuple(lines_list))
            save_page_annotations(
                updated_doc,
                self._annotation_file_for_page(page_id),
                source_image_path=entry["image_path"],
                export_crops_dir=self.crops_dir,
                relative_to_dir=self.workspace_dir,
            )
            return self.get_page_bundle(page_id)

    def delete_line(self, page_id: str, line_id: str, *, actor_id: str) -> dict[str, Any]:
        """Delete an annotated line by ``line_id`` and persist the updated JSON."""
        with self._lock:
            if not actor_id.strip():
                raise AnnotationValidationError("actor_id is required to delete a line.")
            entry = self._get_registered_entry(page_id)
            doc = self._load_or_init_document(entry)
            remaining = [ln for ln in doc.lines if ln.line_id != line_id]
            if len(remaining) == len(doc.lines):
                raise AnnotationValidationError(f"Line '{line_id}' does not exist on page '{page_id}'.")

            reindexed: list[LineAnnotationRecord] = [
                replace(ln, order_index=idx) for idx, ln in enumerate(remaining)
            ]
            updated_doc = replace(doc, saved_at_utc=utc_now_iso(), lines=tuple(reindexed))
            save_page_annotations(
                updated_doc,
                self._annotation_file_for_page(page_id),
                source_image_path=entry["image_path"],
                export_crops_dir=self.crops_dir,
                relative_to_dir=self.workspace_dir,
            )
            LOGGER.info("Deleted line '%s' on page '%s' by '%s'.", line_id, page_id, actor_id)
            return self.get_page_bundle(page_id)

    def review_line(
        self,
        page_id: str,
        line_id: str,
        *,
        reviewer_id: str,
        action: str,
        comment: str = "",
        corrected_text_raw: str | None = None,
        corrected_bbox: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Execute a second-reviewer ``accept``, ``reject``, or ``correct`` transition with audit trail."""
        with self._lock:
            clean_reviewer = reviewer_id.strip() if isinstance(reviewer_id, str) else ""
            if not clean_reviewer:
                raise ReviewWorkflowError("reviewer_id must be a non-empty string.")
            clean_action = action.strip().lower()
            if clean_action not in ("accept", "reject", "correct"):
                raise ReviewWorkflowError(
                    f"Review action must be 'accept', 'reject', or 'correct'; got {action!r}."
                )

            entry = self._get_registered_entry(page_id)
            doc = self._load_or_init_document(entry)
            idx = next((i for i, ln in enumerate(doc.lines) if ln.line_id == line_id), None)
            if idx is None:
                raise AnnotationValidationError(f"Line '{line_id}' does not exist on page '{page_id}'.")

            prev = doc.lines[idx]
            if clean_reviewer == prev.annotator_id.strip():
                raise ReviewWorkflowError(
                    f"Second-reviewer rule violated: reviewer_id ({clean_reviewer!r}) cannot equal "
                    f"annotator_id ({prev.annotator_id!r})."
                )

            now_ts = utc_now_iso()
            new_text = prev.text_raw
            new_bbox = prev.bbox

            if clean_action == "accept":
                new_status = ReviewStatus.ACCEPTED
                audit_action = AuditAction.ACCEPTED
            elif clean_action == "reject":
                new_status = ReviewStatus.REJECTED
                audit_action = AuditAction.REJECTED
            else:
                if corrected_text_raw is None and corrected_bbox is None:
                    raise ReviewWorkflowError(
                        "action='correct' requires corrected_text_raw and/or corrected_bbox."
                    )
                if corrected_text_raw is not None:
                    new_text = corrected_text_raw
                if corrected_bbox is not None:
                    new_bbox = BoundingBox(
                        x_min=int(corrected_bbox["x_min"]),
                        y_min=int(corrected_bbox["y_min"]),
                        x_max=int(corrected_bbox["x_max"]),
                        y_max=int(corrected_bbox["y_max"]),
                        coordinate_frame=CoordinateFrame.ORIGINAL_PAGE,
                    )
                new_status = ReviewStatus.CORRECTED
                audit_action = AuditAction.CORRECTED

            norm_text, search_text, tokens_used, has_unc_tok = build_derived_texts_for_line(
                new_text,
                profile_id=doc.profile_id,
                normalization_policy_id=doc.normalization_policy_id,
                annotation_type=prev.annotation_type,
            )

            event = AuditEvent(
                event_id=new_event_id(),
                timestamp_utc=now_ts,
                actor_id=clean_reviewer,
                actor_role=ActorRole.REVIEWER,
                action=audit_action,
                previous_text_raw=prev.text_raw,
                new_text_raw=new_text,
                previous_bbox=prev.bbox,
                new_bbox=new_bbox,
                previous_review_status=prev.review_status,
                new_review_status=new_status,
                comment=str(comment or ""),
            )
            updated_line = LineAnnotationRecord(
                line_id=prev.line_id,
                order_index=prev.order_index,
                stream=prev.stream,
                region_id=prev.region_id,
                annotation_type=prev.annotation_type,
                bbox=new_bbox,
                polygon=prev.polygon,
                crop_rel_path=prev.crop_rel_path,
                crop_sha256=prev.crop_sha256,
                text_raw=new_text,
                text_normalized=norm_text,
                text_search=search_text,
                diacritics_status=prev.diacritics_status,
                special_tokens_used=tokens_used,
                has_uncertainty=prev.has_uncertainty or has_unc_tok,
                uncertainty_notes=prev.uncertainty_notes,
                annotator_id=prev.annotator_id,
                annotated_at_utc=prev.annotated_at_utc,
                review_status=new_status,
                reviewer_id=clean_reviewer,
                reviewed_at_utc=now_ts,
                audit_trail=prev.audit_trail + (event,),
            )
            lines_list = list(doc.lines)
            lines_list[idx] = updated_line
            updated_doc = replace(doc, saved_at_utc=now_ts, lines=tuple(lines_list))
            save_page_annotations(
                updated_doc,
                self._annotation_file_for_page(page_id),
                source_image_path=entry["image_path"],
                export_crops_dir=self.crops_dir,
                relative_to_dir=self.workspace_dir,
            )
            return self.get_page_bundle(page_id)
