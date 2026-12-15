"""Adapters converting P04/P06-P11 recognition and annotation artifacts into ``DocumentOCRBundle``."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from src.annotation.policy import AnnotationType, validate_raw_transcription
from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import SourceRecord, SourceRegistry
from src.search.exceptions import SearchSchemaError
from src.search.governance import enforce_indexing_eligibility
from src.search.models import (
    BundleDocumentInfo,
    BundleLineRecord,
    BundlePageRecord,
    DocumentBibliographicMetadata,
    DocumentOCRBundle,
    RecognitionProvenanceMetadata,
    SourceProvenanceSnapshot,
    utc_now_iso,
)
from src.search.normalization import (
    build_multitier_text_forms,
    guard_no_cross_script_auto_indexing,
)


def _provenance_from_source(rec: SourceRecord) -> SourceProvenanceSnapshot:
    return SourceProvenanceSnapshot(
        source_id=rec.source_id,
        title_or_work=rec.title_or_work,
        author=rec.author,
        publisher_or_archive=rec.publisher_or_archive,
        date_or_period=rec.date_or_period,
        license_status=rec.license_status.value,
        license_name_or_terms=rec.license_name_or_terms,
        access_control_policy=rec.access_control_policy.value,
        contains_personal_or_private_data=rec.contains_personal_or_private_data,
        attribution_requirements=rec.attribution_requirements,
    )


def _merge_bibliographic(
    source_rec: SourceRecord,
    bibliographic: DocumentBibliographicMetadata | dict[str, Any] | None,
    document_metadata: dict[str, Any] | None,
) -> DocumentBibliographicMetadata:
    base = DocumentBibliographicMetadata.from_dict(document_metadata)
    override = (
        bibliographic
        if isinstance(bibliographic, DocumentBibliographicMetadata)
        else DocumentBibliographicMetadata.from_dict(bibliographic)
    )
    return DocumentBibliographicMetadata(
        title=override.title or base.title or source_rec.title_or_work or None,
        author=override.author or base.author or (source_rec.author or None),
        date_or_period=override.date_or_period or base.date_or_period or (source_rec.date_or_period or None),
        archive_or_publisher=(
            override.archive_or_publisher
            or base.archive_or_publisher
            or (source_rec.publisher_or_archive or None)
        ),
        catalog_id=override.catalog_id or base.catalog_id or (source_rec.scan_or_page_identifiers or None),
        work_type=override.work_type or base.work_type,
        volume_or_issue=override.volume_or_issue or base.volume_or_issue,
        edition=override.edition or base.edition,
    )


def _extract_special_token_flags(text_raw: str) -> tuple[tuple[str, ...], bool]:
    try:
        return validate_raw_transcription(text_raw, AnnotationType.TEXT_LINE)
    except Exception:
        return (), ("[[" in text_raw)


def _build_layout_lookup(layout_payload: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not layout_payload:
        return {}
    region_class_by_id: dict[str, str] = {}
    anchor_by_region_id: dict[str, str | None] = {}
    for reg in layout_payload.get("regions", ()):
        rid = str(reg.get("region_id", ""))
        if rid:
            region_class_by_id[rid] = str(reg.get("region_class", ""))
            anchor_by_region_id[rid] = reg.get("anchor_line_id")

    by_line: dict[str, dict[str, Any]] = {}
    for ln in layout_payload.get("lines", ()):
        lid = str(ln.get("line_id", ""))
        if not lid:
            continue
        rid = ln.get("region_id")
        by_line[lid] = {
            "stream": ln.get("stream", "primary"),
            "region_id": rid,
            "region_class": ln.get("region_class") or (region_class_by_id.get(str(rid)) if rid else None),
            "anchor_line_id": ln.get("anchor_line_id") or (anchor_by_region_id.get(str(rid)) if rid else None),
            "polygon": ln.get("original_polygon") or ln.get("polygon"),
            "bbox": ln.get("original_bbox") or ln.get("bbox"),
        }
    return by_line


def build_bundle_from_page_recognition(
    payload: dict[str, Any],
    *,
    source_id: str,
    source_registry: SourceRegistry,
    profile_registry: ProfileRegistry | None = None,
    layout_payload: dict[str, Any] | None = None,
    bibliographic: DocumentBibliographicMetadata | dict[str, Any] | None = None,
    document_metadata: dict[str, Any] | None = None,
    local_inspection_mode: bool = False,
    allow_experimental_transliteration: bool = False,
) -> DocumentOCRBundle:
    """Convert a ``p06_page_recognition_v1`` payload (+ optional P03 layout) into ``DocumentOCRBundle``."""
    if payload.get("schema_version") != "p06_page_recognition_v1":
        raise SearchSchemaError(
            f"Expected schema_version='p06_page_recognition_v1'; got {payload.get('schema_version')!r}."
        )
    guard_no_cross_script_auto_indexing(
        payload, allow_experimental_transliteration=allow_experimental_transliteration
    )

    prof_reg = profile_registry or ProfileRegistry.from_yaml_file()
    raw_profile_id = str(payload["profile_id"])
    canonical_profile_id, _ = prof_reg.resolve_profile_id(raw_profile_id, allow_aliases=True)
    spec = prof_reg.get(canonical_profile_id, allow_aliases=False)

    warnings = list(
        enforce_indexing_eligibility(
            source_id,
            canonical_profile_id,
            source_registry=source_registry,
            profile_registry=prof_reg,
            local_inspection_mode=local_inspection_mode,
        )
    )
    source_rec = source_registry.get(source_id)
    bib = _merge_bibliographic(source_rec, bibliographic, document_metadata)
    dmeta = document_metadata or {}

    writing_style = (
        dmeta.get("known_style")
        or dmeta.get("handwriting_style")
        or dmeta.get("typeface_or_print_style")
        or source_rec.handwriting_or_print_style
        or None
    )
    style_verified = bool(dmeta.get("style_verified", source_rec.style_verified))
    writer_id = dmeta.get("writer_id")

    layout_lookup = _build_layout_lookup(layout_payload)
    norm_policy_id = spec.normalization_policy_id
    search_policy_id = spec.normalization_policy_id

    bundle_lines: list[BundleLineRecord] = []
    for raw_ln in payload.get("lines", ()):
        guard_no_cross_script_auto_indexing(
            raw_ln, allow_experimental_transliteration=allow_experimental_transliteration
        )
        lid = str(raw_ln["line_id"])
        l_extra = layout_lookup.get(lid, {})
        text_raw = str(raw_ln["text_raw"])
        forms = build_multitier_text_forms(
            text_raw,
            canonical_profile_id,
            normalization_policy_id=str(raw_ln.get("normalization_profile") or spec.normalization_policy_id),
            registry=prof_reg,
        )
        norm_policy_id = forms.normalization_policy_id
        search_policy_id = forms.search_policy_id
        special_tokens, has_unc = _extract_special_token_flags(text_raw)

        bbox = raw_ln.get("bbox") or l_extra.get("bbox")
        if isinstance(bbox, list):
            bbox_norm = {
                "x_min": int(bbox[0]),
                "y_min": int(bbox[1]),
                "x_max": int(bbox[2]),
                "y_max": int(bbox[3]),
                "coordinate_frame": "original_page",
            }
        else:
            bbox_norm = bbox

        bundle_lines.append(
            BundleLineRecord(
                line_id=lid,
                reading_order=int(raw_ln.get("reading_order", 0)),
                stream=str(raw_ln.get("stream") or l_extra.get("stream") or "primary"),
                region_id=raw_ln.get("region_id") or l_extra.get("region_id"),
                region_class=raw_ln.get("region_class") or l_extra.get("region_class"),
                anchor_line_id=raw_ln.get("anchor_line_id") or l_extra.get("anchor_line_id"),
                bbox=bbox_norm,
                polygon=raw_ln.get("polygon") or l_extra.get("polygon"),
                crop_rel_path=raw_ln.get("crop_rel_path"),
                confidence=float(raw_ln["confidence"]) if raw_ln.get("confidence") is not None else None,
                review_status=str(raw_ln.get("review_status", "unreviewed")),
                has_uncertainty=bool(raw_ln.get("has_uncertainty", has_unc)),
                special_tokens_used=tuple(raw_ln.get("special_tokens_used", special_tokens)),
                initial_ocr_text_raw=str(raw_ln.get("initial_ocr_text_raw") or text_raw),
                text_raw=forms.text_raw,
                text_normalized=forms.text_normalized,
                text_search_strict=forms.text_search_strict,
                text_search_broad=forms.text_search_broad,
            )
        )

    page_dims = (layout_payload or {}).get("original_dimensions") or {}
    page_rec = BundlePageRecord(
        page_id=str(payload["page_id"]),
        page_index=int(payload.get("page_index", 0)),
        source_mode=str(payload.get("source_mode", "scanned_image")),
        page_image_path=payload.get("source_path"),
        page_image_sha256=payload.get("source_sha256"),
        width=int(page_dims["width"]) if page_dims.get("width") is not None else None,
        height=int(page_dims["height"]) if page_dims.get("height") is not None else None,
        warnings=tuple(str(w) for w in payload.get("warnings", ())),
        lines=tuple(bundle_lines),
    )

    return DocumentOCRBundle(
        exported_at_utc=utc_now_iso(),
        redacted_for_privacy=False,
        banners=tuple(warnings),
        document=BundleDocumentInfo(
            document_id=str(payload["document_id"]),
            profile_id=spec.profile_id,
            language_code=spec.language_code,
            script_code=spec.script_code,
            reading_direction=spec.reading_direction,
            recognition_task=spec.recognition_task,
            text_modality=spec.text_modality,
            writing_style=str(writing_style) if writing_style else None,
            style_verified=style_verified,
            writer_id=str(writer_id) if writer_id else None,
            title=bib.title,
            author=bib.author,
            date_or_period=bib.date_or_period,
            archive_or_publisher=bib.archive_or_publisher,
            catalog_id=bib.catalog_id,
            work_type=bib.work_type,
            volume_or_issue=bib.volume_or_issue,
            edition=bib.edition,
        ),
        provenance=_provenance_from_source(source_rec),
        recognition_metadata=RecognitionProvenanceMetadata(
            model_version=payload.get("model_version"),
            charset_version=payload.get("charset_version"),
            transcription_policy_id=spec.transcription_policy_id,
            normalization_policy_id=norm_policy_id,
            search_policy_id=search_policy_id,
            preprocessing_recipe=payload.get("preprocessing_recipe"),
            layout_config_name=payload.get("layout_config_name"),
        ),
        pages=(page_rec,),
    )


def build_bundle_from_line_record(
    payload: dict[str, Any],
    *,
    source_id: str,
    source_registry: SourceRegistry,
    profile_registry: ProfileRegistry | None = None,
    bibliographic: DocumentBibliographicMetadata | dict[str, Any] | None = None,
    local_inspection_mode: bool = False,
) -> DocumentOCRBundle:
    """Wrap a single ``LineRecognitionRecord`` JSON object into a 1-page ``DocumentOCRBundle``."""
    if "line_id" not in payload or "text_raw" not in payload or "profile_id" not in payload:
        raise SearchSchemaError("Single line recognition payload must include line_id, profile_id, and text_raw.")
    wrapped_page = {
        "schema_version": "p06_page_recognition_v1",
        "source_path": None,
        "source_sha256": None,
        "document_id": payload.get("document_id", "doc_cli"),
        "page_id": payload.get("page_id", "page_cli"),
        "page_index": int(payload.get("page_index", 0)),
        "profile_id": payload["profile_id"],
        "model_version": payload.get("model_version"),
        "charset_version": payload.get("charset_version"),
        "preprocessing_recipe": payload.get("preprocessing_recipe"),
        "layout_config_name": None,
        "line_count": 1,
        "warnings": [],
        "lines": [payload],
    }
    return build_bundle_from_page_recognition(
        wrapped_page,
        source_id=source_id,
        source_registry=source_registry,
        profile_registry=profile_registry,
        bibliographic=bibliographic,
        local_inspection_mode=local_inspection_mode,
    )


def build_bundle_from_page_annotations(
    payload: dict[str, Any],
    *,
    source_registry: SourceRegistry,
    profile_registry: ProfileRegistry | None = None,
    bibliographic: DocumentBibliographicMetadata | dict[str, Any] | None = None,
    document_metadata: dict[str, Any] | None = None,
    local_inspection_mode: bool = False,
    allow_experimental_transliteration: bool = False,
) -> DocumentOCRBundle:
    """Convert a ``p04_page_annotations_v1`` payload into a ``DocumentOCRBundle``."""
    if payload.get("schema_version") != "p04_page_annotations_v1":
        raise SearchSchemaError(
            f"Expected schema_version='p04_page_annotations_v1'; got {payload.get('schema_version')!r}."
        )
    guard_no_cross_script_auto_indexing(
        payload, allow_experimental_transliteration=allow_experimental_transliteration
    )

    prof_reg = profile_registry or ProfileRegistry.from_yaml_file()
    canonical_profile_id, _ = prof_reg.resolve_profile_id(str(payload["profile_id"]), allow_aliases=True)
    spec = prof_reg.get(canonical_profile_id, allow_aliases=False)
    source_id = str(payload["source_id"])

    warnings = list(
        enforce_indexing_eligibility(
            source_id,
            canonical_profile_id,
            source_registry=source_registry,
            profile_registry=prof_reg,
            local_inspection_mode=local_inspection_mode,
        )
    )
    source_rec = source_registry.get(source_id)
    bib = _merge_bibliographic(source_rec, bibliographic, document_metadata)

    lines_out: list[BundleLineRecord] = []
    search_policy_id = spec.normalization_policy_id
    for ln in payload.get("lines", ()):
        guard_no_cross_script_auto_indexing(
            ln, allow_experimental_transliteration=allow_experimental_transliteration
        )
        text_raw = str(ln["text_raw"])
        forms = build_multitier_text_forms(
            text_raw,
            canonical_profile_id,
            normalization_policy_id=str(payload.get("normalization_policy_id") or spec.normalization_policy_id),
            registry=prof_reg,
        )
        search_policy_id = forms.search_policy_id
        lines_out.append(
            BundleLineRecord(
                line_id=str(ln["line_id"]),
                reading_order=int(ln.get("order_index", 0)),
                stream=str(ln.get("stream", "primary")),
                region_id=ln.get("region_id"),
                region_class=ln.get("region_class"),
                anchor_line_id=ln.get("anchor_line_id"),
                bbox=ln.get("bbox"),
                polygon=ln.get("polygon"),
                crop_rel_path=ln.get("crop_rel_path"),
                confidence=None,
                review_status=str(ln.get("review_status", "pending_review")),
                has_uncertainty=bool(ln.get("has_uncertainty", False)),
                special_tokens_used=tuple(str(t) for t in ln.get("special_tokens_used", ())),
                initial_ocr_text_raw=text_raw,
                text_raw=forms.text_raw,
                text_normalized=forms.text_normalized,
                text_search_strict=forms.text_search_strict,
                text_search_broad=forms.text_search_broad,
            )
        )

    page_rec = BundlePageRecord(
        page_id=str(payload["page_id"]),
        page_index=int(payload.get("page_index", 0)),
        source_mode="scanned_image",
        page_image_path=payload.get("page_image_rel_path"),
        page_image_sha256=payload.get("page_image_sha256"),
        width=int(payload["page_width"]) if payload.get("page_width") is not None else None,
        height=int(payload["page_height"]) if payload.get("page_height") is not None else None,
        warnings=(),
        lines=tuple(lines_out),
    )

    return DocumentOCRBundle(
        exported_at_utc=utc_now_iso(),
        redacted_for_privacy=False,
        banners=tuple(warnings),
        document=BundleDocumentInfo(
            document_id=str(payload["document_id"]),
            profile_id=spec.profile_id,
            language_code=spec.language_code,
            script_code=spec.script_code,
            reading_direction=spec.reading_direction,
            recognition_task=spec.recognition_task,
            text_modality=spec.text_modality,
            writing_style=payload.get("handwriting_style") or (source_rec.handwriting_or_print_style or None),
            style_verified=source_rec.style_verified,
            writer_id=payload.get("writer_id"),
            title=bib.title,
            author=bib.author,
            date_or_period=bib.date_or_period,
            archive_or_publisher=bib.archive_or_publisher,
            catalog_id=bib.catalog_id,
            work_type=bib.work_type,
            volume_or_issue=bib.volume_or_issue,
            edition=bib.edition,
        ),
        provenance=_provenance_from_source(source_rec),
        recognition_metadata=RecognitionProvenanceMetadata(
            model_version="ground_truth_annotation",
            charset_version=None,
            transcription_policy_id=spec.transcription_policy_id,
            normalization_policy_id=str(payload.get("normalization_policy_id") or spec.normalization_policy_id),
            search_policy_id=search_policy_id,
            preprocessing_recipe=None,
            layout_config_name=None,
        ),
        pages=(page_rec,),
    )


def build_bundles_from_split_manifest(
    payload: dict[str, Any],
    *,
    source_registry: SourceRegistry,
    profile_registry: ProfileRegistry | None = None,
    split_names: tuple[str, ...] | None = None,
    local_inspection_mode: bool = False,
) -> tuple[DocumentOCRBundle, ...]:
    """Convert a ``p04_dataset_split_manifest_v1`` payload into per-document ``DocumentOCRBundle`` objects."""
    if payload.get("schema_version") != "p04_dataset_split_manifest_v1":
        raise SearchSchemaError(
            f"Expected schema_version='p04_dataset_split_manifest_v1'; got {payload.get('schema_version')!r}."
        )
    prof_reg = profile_registry or ProfileRegistry.from_yaml_file()
    canonical_profile_id, _ = prof_reg.resolve_profile_id(str(payload["profile_id"]), allow_aliases=True)
    spec = prof_reg.get(canonical_profile_id, allow_aliases=False)

    selected_splits = split_names or ("train", "val", "test")
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for sp in selected_splits:
        for entry in payload.get("splits", {}).get(sp, ()):
            grouped[str(entry["document_id"])][str(entry["page_id"])].append(entry)

    bundles: list[DocumentOCRBundle] = []
    for doc_id in sorted(grouped):
        pages_map = grouped[doc_id]
        first_entry = next(iter(next(iter(pages_map.values()))))
        source_id = str(first_entry["source_id"])
        warnings = enforce_indexing_eligibility(
            source_id,
            spec.profile_id,
            source_registry=source_registry,
            profile_registry=prof_reg,
            local_inspection_mode=local_inspection_mode,
        )
        source_rec = source_registry.get(source_id)
        bib = _merge_bibliographic(source_rec, None, None)

        pages_out: list[BundlePageRecord] = []
        search_policy_id = spec.normalization_policy_id
        for pg_id in sorted(pages_map, key=lambda p: (int(pages_map[p][0].get("page_index", 0)), p)):
            entries = sorted(pages_map[pg_id], key=lambda e: int(e.get("order_index", 0)))
            lines_out: list[BundleLineRecord] = []
            for ent in entries:
                text_raw = str(ent["text_raw"])
                forms = build_multitier_text_forms(
                    text_raw,
                    spec.profile_id,
                    normalization_policy_id=str(ent.get("normalization_policy_id") or spec.normalization_policy_id),
                    registry=prof_reg,
                )
                search_policy_id = forms.search_policy_id
                lines_out.append(
                    BundleLineRecord(
                        line_id=str(ent["line_id"]),
                        reading_order=int(ent.get("order_index", 0)),
                        stream=str(ent.get("stream", "primary")),
                        region_id=ent.get("region_id"),
                        region_class=ent.get("region_class"),
                        anchor_line_id=ent.get("anchor_line_id"),
                        bbox=ent.get("bbox"),
                        polygon=ent.get("polygon"),
                        crop_rel_path=ent.get("crop_rel_path"),
                        confidence=None,
                        review_status=str(ent.get("review_status", "accepted")),
                        has_uncertainty=bool(ent.get("has_uncertainty", False)),
                        special_tokens_used=tuple(str(t) for t in ent.get("special_tokens_used", ())),
                        initial_ocr_text_raw=text_raw,
                        text_raw=forms.text_raw,
                        text_normalized=forms.text_normalized,
                        text_search_strict=forms.text_search_strict,
                        text_search_broad=forms.text_search_broad,
                    )
                )
            sample0 = entries[0]
            pages_out.append(
                BundlePageRecord(
                    page_id=pg_id,
                    page_index=int(sample0.get("page_index", 0)),
                    source_mode="scanned_image",
                    page_image_path=sample0.get("page_image_rel_path"),
                    page_image_sha256=sample0.get("page_image_sha256"),
                    width=int(sample0["page_width"]) if sample0.get("page_width") is not None else None,
                    height=int(sample0["page_height"]) if sample0.get("page_height") is not None else None,
                    warnings=(),
                    lines=tuple(lines_out),
                )
            )

        bundles.append(
            DocumentOCRBundle(
                exported_at_utc=utc_now_iso(),
                redacted_for_privacy=False,
                banners=warnings,
                document=BundleDocumentInfo(
                    document_id=doc_id,
                    profile_id=spec.profile_id,
                    language_code=spec.language_code,
                    script_code=spec.script_code,
                    reading_direction=spec.reading_direction,
                    recognition_task=spec.recognition_task,
                    text_modality=spec.text_modality,
                    writing_style=first_entry.get("handwriting_style") or (source_rec.handwriting_or_print_style or None),
                    style_verified=source_rec.style_verified,
                    writer_id=first_entry.get("writer_id"),
                    title=bib.title,
                    author=bib.author,
                    date_or_period=bib.date_or_period,
                    archive_or_publisher=bib.archive_or_publisher,
                    catalog_id=bib.catalog_id,
                    work_type=bib.work_type,
                    volume_or_issue=bib.volume_or_issue,
                    edition=bib.edition,
                ),
                provenance=_provenance_from_source(source_rec),
                recognition_metadata=RecognitionProvenanceMetadata(
                    model_version=f"dataset_manifest:{payload.get('dataset_version', 'v1')}",
                    charset_version=None,
                    transcription_policy_id=spec.transcription_policy_id,
                    normalization_policy_id=spec.normalization_policy_id,
                    search_policy_id=search_policy_id,
                    preprocessing_recipe=None,
                    layout_config_name=None,
                ),
                pages=tuple(pages_out),
            )
        )
    return tuple(bundles)


def load_bundles_from_json_path(
    path: str | Path,
    *,
    source_id: str | None = None,
    source_registry: SourceRegistry,
    profile_registry: ProfileRegistry | None = None,
    layout_path: str | Path | None = None,
    bibliographic: DocumentBibliographicMetadata | dict[str, Any] | None = None,
    document_metadata: dict[str, Any] | None = None,
    local_inspection_mode: bool = False,
) -> tuple[DocumentOCRBundle, ...]:
    """Load and adapt a P04/P06/P12 JSON file into one or more ``DocumentOCRBundle`` instances."""
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise SearchSchemaError(f"Input JSON file not found: '{resolved}'.")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SearchSchemaError(f"Failed to parse JSON '{resolved}': {exc}") from exc
    if not isinstance(payload, dict):
        raise SearchSchemaError(f"JSON file '{resolved}' must contain a JSON object.")

    layout_payload: dict[str, Any] | None = None
    if layout_path is not None:
        lres = Path(layout_path).resolve()
        if not lres.exists():
            raise SearchSchemaError(f"Layout JSON file not found: '{lres}'.")
        layout_payload = json.loads(lres.read_text(encoding="utf-8"))

    schema_ver = payload.get("schema_version")
    if schema_ver == "p12_document_ocr_bundle_v1":
        bundle = DocumentOCRBundle.from_dict(payload)
        enforce_indexing_eligibility(
            bundle.provenance.source_id,
            bundle.document.profile_id,
            source_registry=source_registry,
            profile_registry=profile_registry,
            local_inspection_mode=local_inspection_mode,
        )
        return (bundle,)
    if schema_ver == "p06_page_recognition_v1":
        if not source_id:
            raise SearchSchemaError(
                f"Input '{resolved.name}' has schema_version='p06_page_recognition_v1' which requires --source-id."
            )
        return (
            build_bundle_from_page_recognition(
                payload,
                source_id=source_id,
                source_registry=source_registry,
                profile_registry=profile_registry,
                layout_payload=layout_payload,
                bibliographic=bibliographic,
                document_metadata=document_metadata,
                local_inspection_mode=local_inspection_mode,
            ),
        )
    if schema_ver == "p04_page_annotations_v1":
        return (
            build_bundle_from_page_annotations(
                payload,
                source_registry=source_registry,
                profile_registry=profile_registry,
                bibliographic=bibliographic,
                document_metadata=document_metadata,
                local_inspection_mode=local_inspection_mode,
            ),
        )
    if schema_ver == "p04_dataset_split_manifest_v1":
        return build_bundles_from_split_manifest(
            payload,
            source_registry=source_registry,
            profile_registry=profile_registry,
            local_inspection_mode=local_inspection_mode,
        )
    if "line_id" in payload and "text_raw" in payload and "profile_id" in payload:
        if not source_id:
            raise SearchSchemaError(
                f"Single-line prediction '{resolved.name}' requires --source-id."
            )
        return (
            build_bundle_from_line_record(
                payload,
                source_id=source_id,
                source_registry=source_registry,
                profile_registry=profile_registry,
                bibliographic=bibliographic,
                local_inspection_mode=local_inspection_mode,
            ),
        )
    raise SearchSchemaError(
        f"Unrecognized JSON schema_version={schema_ver!r} in '{resolved}'."
    )
