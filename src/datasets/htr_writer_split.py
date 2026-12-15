"""Writer-aware HTR dataset split preflight, regime classification, and audit builder (P10 & P11)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from typing import TYPE_CHECKING, Any

from src.datasets.arabic_htr_audit import (
    ArabicHTRMetadataBundle,
    classify_arabic_htr_style_support,
    enforce_arabic_htr_style_scope_gate,
)
from src.datasets.exceptions import InsufficientSplitClustersError
from src.datasets.ottoman_htr_audit import (
    OttomanHTRMetadataBundle,
    enforce_htr_style_scope_gate,
)
from src.datasets.profiles import ProfileRegistry
from src.datasets.schemas import validate_dataset_split_manifest
from src.datasets.source_registry import SourceRegistry
from src.datasets.splitter import (
    SPLIT_NAMES,
    SplitConfig,
    build_leakage_safe_split_manifest,
    save_split_manifest,
    verify_no_split_leakage,
)

if TYPE_CHECKING:
    from src.annotation.models import PageAnnotationDocument

WRITER_SPLIT_AUDIT_SCHEMA_VERSION = "p10_writer_split_audit_v1"
ARABIC_WRITER_SPLIT_AUDIT_SCHEMA_VERSION = "p11_ar_writer_split_audit_v1"


@dataclass(frozen=True)
class WriterAwareHTRSplitResult:
    """Result of building an HTR split manifest and its writer-regime audit."""

    manifest: dict[str, Any]
    audit: dict[str, Any]
    manifest_path: Path | None = None
    audit_path: Path | None = None


def _is_known_writer(writer_id: str | None) -> bool:
    if writer_id is None:
        return False
    clean = str(writer_id).strip()
    return bool(clean) and clean.lower() != "unknown"


def _stratify_manifest_clusters_by_style(
    manifest: dict[str, Any],
    *,
    ratios: dict[str, float],
    random_seed: int,
    text_modality: str,
    writer_grouping: str,
) -> dict[str, Any]:
    """Re-assign whole leakage-free clusters per handwriting style without ever splitting a cluster."""
    all_entries: list[dict[str, Any]] = []
    for s_name in SPLIT_NAMES:
        all_entries.extend(manifest["splits"][s_name])

    entries_by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in all_entries:
        entries_by_cluster[str(entry["cluster_id"])].append(entry)

    clusters_by_style: dict[str, list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
    for cid in sorted(entries_by_cluster):
        items = entries_by_cluster[cid]
        style_counts = Counter(
            str(it.get("handwriting_style") or "unverified_arabic_style") for it in items
        )
        dom_style = sorted(style_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        clusters_by_style[dom_style].append((cid, items))

    if len(clusters_by_style) <= 1:
        return manifest

    active_splits = [s for s in SPLIT_NAMES if ratios[s] > 0.0]
    rng = random.Random(random_seed)
    assigned_clusters: dict[str, list[tuple[str, list[dict[str, Any]]]]] = {
        s: [] for s in SPLIT_NAMES
    }

    for style in sorted(clusters_by_style):
        group = clusters_by_style[style]
        tie_breakers = {cid: rng.random() for cid, _ in group}
        ordered = sorted(
            group,
            key=lambda item: (-len(item[1]), tie_breakers[item[0]], item[0]),
        )
        n_clusters = len(ordered)

        if n_clusters >= len(active_splits):
            tot_style_lines = sum(len(it[1]) for it in ordered)
            target_style = {s: ratios[s] * tot_style_lines for s in SPLIT_NAMES}
            cur_style = {s: 0 for s in SPLIT_NAMES}
            style_assigned = {s: 0 for s in SPLIT_NAMES}
            for idx, item in enumerate(ordered):
                clusters_left = n_clusters - idx - 1
                empty_active = [s for s in active_splits if style_assigned[s] == 0]
                if empty_active and clusters_left < len(empty_active):
                    chosen = max(
                        empty_active,
                        key=lambda s: (target_style[s] - cur_style[s], ratios[s]),
                    )
                else:
                    chosen = max(
                        active_splits,
                        key=lambda s: (target_style[s] - cur_style[s], ratios[s], -cur_style[s]),
                    )
                assigned_clusters[chosen].append(item)
                cur_style[chosen] += len(item[1])
                style_assigned[chosen] += 1
        elif n_clusters == 2 and "train" in active_splits and "test" in active_splits:
            # Small 2-writer experimental cohort: 1 writer in train, 1 unseen writer in test.
            assigned_clusters["train"].append(ordered[0])
            assigned_clusters["test"].append(ordered[1])
        else:
            # 1-writer cohort: hold out in test if active, else fallback to first active split.
            fallback_split = "test" if "test" in active_splits else active_splits[0]
            for item in ordered:
                assigned_clusters[fallback_split].append(item)

    new_splits: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLIT_NAMES}
    split_cluster_counts: dict[str, int] = {}
    split_page_counts: dict[str, int] = {}
    split_line_counts: dict[str, int] = {}

    for s_name in SPLIT_NAMES:
        cids_sorted = sorted(assigned_clusters[s_name], key=lambda item: item[0])
        split_cluster_counts[s_name] = len(cids_sorted)
        pages_seen: set[str] = set()
        for _, items in cids_sorted:
            ordered_items = sorted(items, key=lambda it: (str(it["page_id"]), int(it["order_index"]), str(it["line_id"])))
            for it in ordered_items:
                pages_seen.add(str(it["page_id"]))
                new_splits[s_name].append(dict(it))
        split_page_counts[s_name] = len(pages_seen)
        split_line_counts[s_name] = len(new_splits[s_name])

    verify_no_split_leakage(
        new_splits,
        split_granularity=manifest["split_granularity"],
        text_modality=text_modality,
        near_duplicate_hamming_threshold=int(manifest["near_duplicate_hamming_threshold"]),
        enforce_writer_disjoint=(writer_grouping == "enforce"),
    )

    updated = dict(manifest)
    updated["splits"] = new_splits
    updated["summary"] = {
        **manifest["summary"],
        "split_cluster_counts": split_cluster_counts,
        "split_page_counts": split_page_counts,
        "split_line_counts": split_line_counts,
    }
    core = {
        k: v
        for k, v in updated.items()
        if k not in ("created_at_utc", "manifest_content_sha256")
    }
    updated["manifest_content_sha256"] = sha256(
        json.dumps(core, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    validate_dataset_split_manifest(updated)
    return updated


def build_writer_aware_htr_splits(
    page_docs: Sequence[PageAnnotationDocument],
    source_registry: SourceRegistry,
    htr_metadata: OttomanHTRMetadataBundle | ArabicHTRMetadataBundle,
    *,
    profile_id: str = "ottoman_handwritten",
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
    """Build an HTR split manifest (P10 Ottoman or P11 Arabic) with style-scope gating and writer-regime audit."""
    from src.annotation.policy import AnnotationType, ReviewStatus

    prof_reg = profile_registry or ProfileRegistry.from_yaml_file()
    canonical_profile, _ = prof_reg.resolve_profile_id(profile_id, allow_aliases=True)
    if canonical_profile not in ("ottoman_handwritten", "ar_handwritten"):
        raise ValueError(
            f"build_writer_aware_htr_splits supports 'ottoman_handwritten' or 'ar_handwritten'; got {profile_id!r}."
        )

    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    active_splits = [s for s in SPLIT_NAMES if ratios[s] > 0.0]

    # Pre-scan eligible pages for the target HTR profile to inspect writer availability and document IDs.
    eligible_pages: list[PageAnnotationDocument] = []
    for pg in page_docs:
        if pg.profile_id != canonical_profile:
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
    if canonical_profile == "ar_handwritten":
        if not isinstance(htr_metadata, ArabicHTRMetadataBundle):
            raise TypeError(
                "ar_handwritten requires an ArabicHTRMetadataBundle from validate_arabic_htr_document_metadata."
            )
        style_warnings = list(
            enforce_arabic_htr_style_scope_gate(
                htr_metadata,
                included_document_ids=included_doc_ids,
                allow_synthetic_pipeline_validation=allow_synthetic_pipeline_validation,
            )
        )
    else:
        if not isinstance(htr_metadata, OttomanHTRMetadataBundle):
            raise TypeError(
                "ottoman_handwritten requires an OttomanHTRMetadataBundle from validate_ottoman_htr_document_metadata."
            )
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
        profile_id=canonical_profile,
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
    if canonical_profile == "ar_handwritten" and handwriting_style_filter is None:
        manifest = _stratify_manifest_clusters_by_style(
            manifest,
            ratios=ratios,
            random_seed=random_seed,
            text_modality="handwritten",
            writer_grouping=writer_grouping,
        )

    writers_by_split: dict[str, list[str]] = {}
    styles_by_split: dict[str, dict[str, int]] = {}
    for s_name in SPLIT_NAMES:
        writers_by_split[s_name] = sorted(
            {
                str(entry["writer_id"]) if _is_known_writer(entry.get("writer_id")) else "unknown"
                for entry in manifest["splits"][s_name]
            }
        )
        styles_by_split[s_name] = dict(
            sorted(
                Counter(
                    str(entry.get("handwriting_style") or "unknown")
                    for entry in manifest["splits"][s_name]
                ).items()
            )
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
        if canonical_profile == "ar_handwritten":
            banner_text += (
                " | SYNTHETIC PSEUDO-HANDWRITING PIPELINE VALIDATION — NOT REAL ARABIC HTR ACCURACY."
            )
        else:
            banner_text += (
                " | SYNTHETIC PSEUDO-HANDWRITING PIPELINE VALIDATION — NOT REAL OTTOMAN HTR ACCURACY."
            )

    audit: dict[str, Any] = {
        "schema_version": (
            ARABIC_WRITER_SPLIT_AUDIT_SCHEMA_VERSION
            if canonical_profile == "ar_handwritten"
            else WRITER_SPLIT_AUDIT_SCHEMA_VERSION
        ),
        "profile_id": canonical_profile,
        "dataset_version": dataset_version,
        "manifest_content_sha256": manifest["manifest_content_sha256"],
        "split_policy": manifest["split_policy"],
        "writer_regime": writer_regime,
        "is_writer_disjoint": is_writer_disjoint,
        "banner_text": banner_text,
        "experiment_kind": htr_metadata.experiment_kind,
        "style_scope_decision": htr_metadata.style_scope_decision.to_dict(),
        "writers_by_split": writers_by_split,
        "styles_by_split": styles_by_split,
        "overlapping_writers_across_splits": overlapping_writers,
        "unknown_writer_page_count": len(unknown_writer_pages),
        "unknown_writer_page_ids": sorted(unknown_writer_pages),
        "warnings": list(dict.fromkeys([*manifest.get("warnings", []), *regime_warnings])),
    }
    if canonical_profile == "ar_handwritten":
        assert isinstance(htr_metadata, ArabicHTRMetadataBundle)
        audit["style_support_matrix"] = classify_arabic_htr_style_support(
            htr_metadata,
            manifest=manifest,
        )
        trad_by_split: dict[str, dict[str, int]] = {}
        for s_name in SPLIT_NAMES:
            trad_cnt: Counter[str] = Counter()
            for entry in manifest["splits"][s_name]:
                drec = htr_metadata.documents.get(str(entry["document_id"]))
                trad_cnt[drec.source_tradition if drec else "unknown"] += 1
            trad_by_split[s_name] = dict(sorted(trad_cnt.items()))
        audit["source_traditions_by_split"] = trad_by_split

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
