"""Writer-aware HTR dataset split preflight, regime classification, and audit builder (P10)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.datasets.exceptions import InsufficientSplitClustersError
from src.datasets.ottoman_htr_audit import (
    OttomanHTRMetadataBundle,
    enforce_htr_style_scope_gate,
)
from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import SourceRegistry
from src.datasets.splitter import (
    SPLIT_NAMES,
    SplitConfig,
    build_leakage_safe_split_manifest,
    save_split_manifest,
)

if TYPE_CHECKING:
    from src.annotation.models import PageAnnotationDocument

WRITER_SPLIT_AUDIT_SCHEMA_VERSION = "p10_writer_split_audit_v1"


@dataclass(frozen=True)
class WriterAwareHTRSplitResult:
    """Result of building an Ottoman HTR split manifest and its writer-regime audit."""

    manifest: dict[str, Any]
    audit: dict[str, Any]
    manifest_path: Path | None = None
    audit_path: Path | None = None


def _is_known_writer(writer_id: str | None) -> bool:
    if writer_id is None:
        return False
    clean = str(writer_id).strip()
    return bool(clean) and clean.lower() != "unknown"


def build_writer_aware_htr_splits(
    page_docs: Sequence[PageAnnotationDocument],
    source_registry: SourceRegistry,
    htr_metadata: OttomanHTRMetadataBundle,
    *,
    dataset_version: str = "v0.1.0",
    handwriting_style_filter: str | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    near_duplicate_hamming_threshold: int = 6,
    require_second_review: bool = True,
    allow_non_commercial_research: bool = True,
    allow_private_controlled: bool = False,
    allowed_streams: tuple[str, ...] | None = ("primary",),
    exclude_special_token_lines: bool = True,
    allow_writer_seen: bool = False,
    allow_synthetic_pipeline_validation: bool = False,
    profile_registry: ProfileRegistry | None = None,
    page_dhashes: dict[str, str] | None = None,
    work_group_by_doc: dict[str, str] | None = None,
    manifest_output_path: str | Path | None = None,
    audit_output_path: str | Path | None = None,
) -> WriterAwareHTRSplitResult:
    """Build an Ottoman HTR split manifest with style-scope gating and explicit writer-regime labeling."""
    from src.annotation.policy import AnnotationType, ReviewStatus

    prof_reg = profile_registry or ProfileRegistry.from_yaml_file()
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    active_splits = [s for s in SPLIT_NAMES if ratios[s] > 0.0]

    # Pre-scan eligible ottoman_handwritten pages to inspect writer availability and document IDs.
    eligible_pages: list[PageAnnotationDocument] = []
    for pg in page_docs:
        if pg.profile_id != "ottoman_handwritten":
            continue
        if handwriting_style_filter is not None and pg.handwriting_style != handwriting_style_filter:
            continue
        elig = source_registry.check_training_eligibility(
            pg.source_id,
            allow_non_commercial_research=allow_non_commercial_research,
            allow_private_controlled=allow_private_controlled,
        )
        if not elig.eligible:
            continue

        has_trainable_line = False
        for ln in pg.lines:
            if ln.annotation_type != AnnotationType.TEXT_LINE:
                continue
            if allowed_streams is not None and ln.stream.value not in allowed_streams:
                continue
            if exclude_special_token_lines and (
                "[[" in ln.text_raw or "]]" in ln.text_raw or bool(ln.special_tokens_used)
            ):
                continue
            if ln.review_status == ReviewStatus.REJECTED:
                continue
            if require_second_review and ln.review_status not in (
                ReviewStatus.ACCEPTED,
                ReviewStatus.CORRECTED,
            ):
                continue
            has_trainable_line = True
            break
        if has_trainable_line:
            eligible_pages.append(pg)

    included_doc_ids = sorted({pg.document_id for pg in eligible_pages})
    style_warnings = list(
        enforce_htr_style_scope_gate(
            htr_metadata,
            included_document_ids=included_doc_ids,
            allow_synthetic_pipeline_validation=allow_synthetic_pipeline_validation,
        )
    )

    known_writers = sorted({str(pg.writer_id).strip() for pg in eligible_pages if _is_known_writer(pg.writer_id)})
    unknown_writer_pages = [pg.page_id for pg in eligible_pages if not _is_known_writer(pg.writer_id)]
    distinct_docs = sorted({pg.document_id for pg in eligible_pages})

    regime_warnings: list[str] = list(style_warnings)
    if not unknown_writer_pages and len(known_writers) >= len(active_splits):
        writer_grouping = "enforce"
        writer_regime = "writer_disjoint"
        is_writer_disjoint = True
    elif unknown_writer_pages and len(distinct_docs) >= len(active_splits):
        writer_grouping = "enforce"
        writer_regime = "writer_unverified_document_disjoint"
        is_writer_disjoint = False
        regime_warnings.append(
            f"WRITER_UNVERIFIED_WARNING: {len(unknown_writer_pages)} eligible page(s) lack verified writer_id "
            "(writer_id is null or 'unknown'); split is document-disjoint, NOT guaranteed writer-disjoint."
        )
    elif len(known_writers) < len(active_splits) and len(distinct_docs) >= len(active_splits):
        if not allow_writer_seen:
            raise InsufficientSplitClustersError(
                f"Cannot construct a writer-disjoint split across {len(active_splits)} splits ({active_splits}): "
                f"only {len(known_writers)} distinct known writer(s) ({known_writers}) found across "
                f"{len(distinct_docs)} document(s). Acquire more writers or pass --allow-writer-seen "
                "to build an explicitly labeled WRITER-SEEN document-disjoint split."
            )
        writer_grouping = "writer_seen_fallback"
        writer_regime = "writer_seen_document_disjoint"
        is_writer_disjoint = False
        regime_warnings.append(
            f"WRITER_SEEN_WARNING: Only {len(known_writers)} writer(s) ({known_writers}) exist across "
            f"{len(distinct_docs)} documents; split falls back to document-level partitioning with "
            "writer overlap (WRITER-SEEN). Do NOT report as writer-independent HTR generalization."
        )
    else:
        raise InsufficientSplitClustersError(
            f"Insufficient writers ({len(known_writers)}) and documents ({len(distinct_docs)}) to populate "
            f"{len(active_splits)} splits ({active_splits})."
        )

    cfg = SplitConfig(
        profile_id="ottoman_handwritten",
        dataset_version=dataset_version,
        handwriting_style_filter=handwriting_style_filter,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
        split_granularity="document_or_writer",
        near_duplicate_hamming_threshold=near_duplicate_hamming_threshold,
        require_second_review=require_second_review,
        allow_non_commercial_research=allow_non_commercial_research,
        allow_private_controlled=allow_private_controlled,
        allowed_streams=allowed_streams,
        exclude_special_token_lines=exclude_special_token_lines,
        writer_grouping=writer_grouping,  # type: ignore[arg-type]
    )
    manifest = build_leakage_safe_split_manifest(
        page_docs,
        source_registry,
        cfg,
        profile_registry=prof_reg,
        page_dhashes=page_dhashes,
        work_group_by_doc=work_group_by_doc,
    )
    # Merge style/regime warnings cleanly into manifest warnings without breaking content hash contract
    # (note: manifest_content_sha256 was computed inside build_leakage_safe_split_manifest, so keep manifest untouched
    #  and place full regime audit in writer_split_audit.json).
    writers_by_split: dict[str, list[str]] = {}
    for s_name in SPLIT_NAMES:
        writers_by_split[s_name] = sorted(
            {
                str(entry["writer_id"]) if _is_known_writer(entry.get("writer_id")) else "unknown"
                for entry in manifest["splits"][s_name]
            }
        )

    overlapping_writers = sorted(
        (
            set(writers_by_split["train"]) & set(writers_by_split["test"])
            | set(writers_by_split["train"]) & set(writers_by_split["val"])
            | set(writers_by_split["val"]) & set(writers_by_split["test"])
        )
        - {"unknown"}
    )

    if writer_regime == "writer_disjoint":
        banner_text = (
            "WRITER-DISJOINT SPLIT: Zero writer overlap across train, val, and test "
            f"(test writers: {writers_by_split['test']})."
        )
    elif writer_regime == "writer_seen_document_disjoint":
        banner_text = (
            "WRITER-SEEN SPLIT WARNING: Test writers also appear in train/val "
            f"(overlapping writers: {overlapping_writers}). Do NOT imply writer-independent HTR performance."
        )
    else:
        banner_text = (
            "WRITER-UNVERIFIED SPLIT WARNING: Some pages have writer_id='unknown'; "
            "split is document-disjoint, NOT guaranteed writer-independent."
        )

    if htr_metadata.experiment_kind.startswith("synthetic_"):
        banner_text += (
            " | SYNTHETIC PSEUDO-HANDWRITING PIPELINE VALIDATION — NOT REAL OTTOMAN HTR ACCURACY."
        )

    audit: dict[str, Any] = {
        "schema_version": WRITER_SPLIT_AUDIT_SCHEMA_VERSION,
        "profile_id": "ottoman_handwritten",
        "dataset_version": dataset_version,
        "manifest_content_sha256": manifest["manifest_content_sha256"],
        "split_policy": manifest["split_policy"],
        "writer_regime": writer_regime,
        "is_writer_disjoint": is_writer_disjoint,
        "banner_text": banner_text,
        "experiment_kind": htr_metadata.experiment_kind,
        "style_scope_decision": htr_metadata.style_scope_decision.to_dict(),
        "writers_by_split": writers_by_split,
        "overlapping_writers_across_splits": overlapping_writers,
        "unknown_writer_page_count": len(unknown_writer_pages),
        "unknown_writer_page_ids": sorted(unknown_writer_pages),
        "warnings": list(dict.fromkeys([*manifest.get("warnings", []), *regime_warnings])),
    }

    saved_manifest_path: Path | None = None
    saved_audit_path: Path | None = None
    if manifest_output_path is not None:
        saved_manifest_path = save_split_manifest(manifest, manifest_output_path)
    if audit_output_path is not None:
        from src.annotation.storage import assert_not_in_raw_data

        out_audit = assert_not_in_raw_data(audit_output_path)
        out_audit.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_audit.with_suffix(out_audit.suffix + ".tmp")
        tmp.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, out_audit)
        saved_audit_path = out_audit

    return WriterAwareHTRSplitResult(
        manifest=manifest,
        audit=audit,
        manifest_path=saved_manifest_path,
        audit_path=saved_audit_path,
    )
