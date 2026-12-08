"""Leakage-safe, deterministic, license-gated dataset split manifest builder."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from typing import TYPE_CHECKING, Any, Literal

from src.datasets.exceptions import (
    DatasetLeakageError,
    InsufficientSplitClustersError,
    LicenseGovernanceError,
)
from src.datasets.hashing import hamming_distance_64
from src.datasets.profiles import ProfileRegistry
from src.datasets.schemas import validate_dataset_split_manifest
from src.datasets.source_registry import SourceRegistry

if TYPE_CHECKING:
    from src.annotation.models import PageAnnotationDocument

SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")


@dataclass(frozen=True)
class SplitConfig:
    """Configuration controlling profile filtering, license gating, and leakage-safe splitting."""

    profile_id: str
    dataset_version: str = "v0.1.0"
    handwriting_style_filter: str | None = None
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    split_granularity: Literal["document_or_writer", "page_prototype_only"] = "document_or_writer"
    near_duplicate_hamming_threshold: int = 6
    require_second_review: bool = True
    allow_non_commercial_research: bool = True
    allow_private_controlled: bool = False
    allowed_streams: tuple[str, ...] | None = None
    exclude_special_token_lines: bool = False
    writer_grouping: Literal["enforce", "writer_seen_fallback"] = "enforce"

    def __post_init__(self) -> None:
        if not self.dataset_version or not self.dataset_version.strip():
            raise ValueError("dataset_version must be a non-empty string.")
        for name, val in (
            ("train_ratio", self.train_ratio),
            ("val_ratio", self.val_ratio),
            ("test_ratio", self.test_ratio),
        ):
            if val < 0.0 or val > 1.0:
                raise ValueError(f"{name} must be in [0.0, 1.0]; got {val}.")
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0; got {total}.")
        if self.split_granularity not in ("document_or_writer", "page_prototype_only"):
            raise ValueError(f"Invalid split_granularity: {self.split_granularity!r}.")
        if self.writer_grouping not in ("enforce", "writer_seen_fallback"):
            raise ValueError(f"Invalid writer_grouping: {self.writer_grouping!r}.")
        if self.near_duplicate_hamming_threshold < 0 or self.near_duplicate_hamming_threshold > 64:
            raise ValueError("near_duplicate_hamming_threshold must be in [0, 64].")
        if self.allowed_streams is not None:
            valid_streams = {"primary", "footnote", "marginalia", "non_text"}
            cleaned = tuple(str(s) for s in self.allowed_streams)
            if not cleaned or any(s not in valid_streams for s in cleaned):
                raise ValueError(
                    f"allowed_streams must be a non-empty subset of {sorted(valid_streams)}; got {self.allowed_streams!r}."
                )
            object.__setattr__(self, "allowed_streams", cleaned)


class _UnionFind:
    """Deterministic Disjoint-Set Union for grouping documents, writers, and near-duplicates."""

    def __init__(self, items: Sequence[str]) -> None:
        self._parent = {item: item for item in items}

    def find(self, item: str) -> str:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:
            nxt = self._parent[item]
            self._parent[item] = root
            item = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self._parent[rb] = ra
        else:
            self._parent[ra] = rb


def _excluded_record(
    *,
    level: Literal["page", "line"],
    source_id: str,
    document_id: str,
    page_id: str,
    line_id: str | None,
    profile_id: str,
    reasons: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    return {
        "level": level,
        "source_id": source_id,
        "document_id": document_id,
        "page_id": page_id,
        "line_id": line_id,
        "profile_id": profile_id,
        "reasons": list(reasons),
    }


def verify_no_split_leakage(
    splits: dict[str, list[dict[str, Any]]],
    *,
    split_granularity: Literal["document_or_writer", "page_prototype_only"],
    text_modality: str,
    near_duplicate_hamming_threshold: int,
    enforce_writer_disjoint: bool = True,
) -> None:
    """Verify zero page, image SHA-256, document, writer, or near-duplicate overlap across splits."""
    page_to_split: dict[str, str] = {}
    sha_to_split: dict[str, str] = {}
    doc_to_split: dict[str, str] = {}
    work_to_split: dict[str, str] = {}
    writer_to_split: dict[str, str] = {}
    dhash_by_page: dict[str, tuple[str, str]] = {}

    for split_name in SPLIT_NAMES:
        for entry in splits[split_name]:
            pid = entry["page_id"]
            if pid in page_to_split and page_to_split[pid] != split_name:
                raise DatasetLeakageError(
                    f"Page leakage detected: page_id={pid!r} appears in both '{page_to_split[pid]}' and '{split_name}'."
                )
            page_to_split[pid] = split_name

            psha = entry["page_image_sha256"]
            if psha in sha_to_split and sha_to_split[psha] != split_name:
                raise DatasetLeakageError(
                    f"Image SHA-256 leakage detected: sha={psha} appears in both '{sha_to_split[psha]}' and '{split_name}'."
                )
            sha_to_split[psha] = split_name

            if split_granularity == "document_or_writer":
                did = entry["document_id"]
                if did in doc_to_split and doc_to_split[did] != split_name:
                    raise DatasetLeakageError(
                        f"Document leakage detected: document_id={did!r} spans '{doc_to_split[did]}' and '{split_name}'."
                    )
                doc_to_split[did] = split_name

                wid_grp = entry["work_group_id"]
                if wid_grp in work_to_split and work_to_split[wid_grp] != split_name:
                    raise DatasetLeakageError(
                        f"Work-group leakage detected: work_group_id={wid_grp!r} spans '{work_to_split[wid_grp]}' and '{split_name}'."
                    )
                work_to_split[wid_grp] = split_name

                writer_id = entry.get("writer_id")
                if enforce_writer_disjoint and text_modality == "handwritten" and writer_id and str(writer_id).strip().lower() != "unknown":
                    if writer_id in writer_to_split and writer_to_split[writer_id] != split_name:
                        raise DatasetLeakageError(
                            f"Writer leakage detected: writer_id={writer_id!r} spans '{writer_to_split[writer_id]}' and '{split_name}'."
                        )
                    writer_to_split[writer_id] = split_name

            dh = entry.get("page_dhash_hex")
            if dh:
                dhash_by_page[pid] = (split_name, dh)

    page_keys = sorted(dhash_by_page)
    for i in range(len(page_keys)):
        p1 = page_keys[i]
        s1, h1 = dhash_by_page[p1]
        for j in range(i + 1, len(page_keys)):
            p2 = page_keys[j]
            s2, h2 = dhash_by_page[p2]
            if s1 != s2 and hamming_distance_64(h1, h2) <= near_duplicate_hamming_threshold:
                raise DatasetLeakageError(
                    f"Near-duplicate page leakage detected between '{p1}' ({s1}) and '{p2}' ({s2})."
                )


def build_leakage_safe_split_manifest(
    page_docs: Sequence[PageAnnotationDocument],
    source_registry: SourceRegistry,
    config: SplitConfig,
    *,
    profile_registry: ProfileRegistry | None = None,
    page_dhashes: dict[str, str] | None = None,
    work_group_by_doc: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Filter sources by license/profile governance and build deterministic leakage-safe splits."""
    from src.annotation.policy import AnnotationType, ReviewStatus

    prof_reg = profile_registry or ProfileRegistry.from_yaml_file()
    canonical_profile, _ = prof_reg.resolve_profile_id(config.profile_id, allow_aliases=True)
    target_spec = prof_reg.get(canonical_profile, allow_aliases=False)

    prof_ok, block_reason = prof_reg.check_general_training_eligibility(canonical_profile, allow_aliases=False)
    if not prof_ok:
        raise LicenseGovernanceError(
            f"Cannot build general training split manifest for profile '{canonical_profile}': {block_reason}"
        )

    dhashes = page_dhashes or {}
    work_groups = work_group_by_doc or {}
    excluded: list[dict[str, Any]] = []
    warnings: list[str] = []

    if config.split_granularity == "page_prototype_only":
        warnings.append(
            "PROTOTYPE_WARNING: split_granularity='page_prototype_only' splits by page/near-duplicate cluster "
            "and does NOT guarantee document-level or writer-level generalization."
        )

    eligible_pages: list[tuple[PageAnnotationDocument, list[dict[str, Any]]]] = []
    seen_page_ids: set[str] = set()

    for page_doc in sorted(page_docs, key=lambda d: (d.document_id, d.page_index, d.page_id)):
        if page_doc.page_id in seen_page_ids:
            raise DatasetLeakageError(f"Duplicate page_id {page_doc.page_id!r} passed to splitter.")
        seen_page_ids.add(page_doc.page_id)

        page_reasons: list[str] = []
        if page_doc.profile_id != canonical_profile:
            page_reasons.append(f"different_profile:{page_doc.profile_id}")

        if config.handwriting_style_filter is not None and page_doc.handwriting_style != config.handwriting_style_filter:
            page_reasons.append(
                f"handwriting_style_mismatch:{page_doc.handwriting_style!r}!={config.handwriting_style_filter!r}"
            )

        elig = source_registry.check_training_eligibility(
            page_doc.source_id,
            allow_non_commercial_research=config.allow_non_commercial_research,
            allow_private_controlled=config.allow_private_controlled,
        )
        if not elig.eligible:
            page_reasons.extend(elig.reasons)

        if page_reasons:
            excluded.append(
                _excluded_record(
                    level="page",
                    source_id=page_doc.source_id,
                    document_id=page_doc.document_id,
                    page_id=page_doc.page_id,
                    line_id=None,
                    profile_id=page_doc.profile_id,
                    reasons=page_reasons,
                )
            )
            continue

        src_rec = source_registry.get(page_doc.source_id)
        warnings.extend(elig.warnings)

        kept_lines: list[dict[str, Any]] = []
        for ln in sorted(page_doc.lines, key=lambda item: (item.order_index, item.line_id)):
            line_reasons: list[str] = []
            if ln.annotation_type != AnnotationType.TEXT_LINE:
                line_reasons.append(f"non_trainable_annotation_type:{ln.annotation_type.value}")
            if config.allowed_streams is not None and ln.stream.value not in config.allowed_streams:
                line_reasons.append(f"excluded_stream:{ln.stream.value}")
            if config.exclude_special_token_lines and (
                "[[" in ln.text_raw or "]]" in ln.text_raw or bool(ln.special_tokens_used)
            ):
                line_reasons.append("unresolved_special_token_for_ctc")
            if ln.review_status == ReviewStatus.REJECTED:
                line_reasons.append("review_status_rejected")
            elif config.require_second_review and ln.review_status not in (
                ReviewStatus.ACCEPTED,
                ReviewStatus.CORRECTED,
            ):
                line_reasons.append(f"second_review_required:{ln.review_status.value}")

            if line_reasons:
                excluded.append(
                    _excluded_record(
                        level="line",
                        source_id=page_doc.source_id,
                        document_id=page_doc.document_id,
                        page_id=page_doc.page_id,
                        line_id=ln.line_id,
                        profile_id=page_doc.profile_id,
                        reasons=line_reasons,
                    )
                )
                continue

            kept_lines.append(
                {
                    "cluster_id": "",  # populated once clusters are built
                    "source_id": page_doc.source_id,
                    "document_id": page_doc.document_id,
                    "work_group_id": work_groups.get(page_doc.document_id, page_doc.document_id),
                    "page_id": page_doc.page_id,
                    "page_index": page_doc.page_index,
                    "line_id": ln.line_id,
                    "order_index": ln.order_index,
                    "profile_id": page_doc.profile_id,
                    "language_code": page_doc.language_code,
                    "script_code": page_doc.script_code,
                    "reading_direction": page_doc.reading_direction,
                    "text_modality": page_doc.text_modality,
                    "handwriting_style": page_doc.handwriting_style,
                    "writer_id": page_doc.writer_id,
                    "page_image_rel_path": page_doc.page_image_rel_path,
                    "page_image_sha256": page_doc.page_image_sha256,
                    "page_dhash_hex": dhashes.get(page_doc.page_id),
                    "crop_rel_path": ln.crop_rel_path,
                    "crop_sha256": ln.crop_sha256,
                    "bbox": ln.bbox.to_dict(),
                    "text_raw": ln.text_raw,
                    "text_normalized": ln.text_normalized,
                    "text_search": ln.text_search,
                    "diacritics_status": ln.diacritics_status.value,
                    "review_status": ln.review_status.value,
                    "license_status": src_rec.license_status.value,
                    "permitted_uses": [u.value for u in src_rec.permitted_uses],
                }
            )

        if kept_lines:
            eligible_pages.append((page_doc, kept_lines))
        else:
            excluded.append(
                _excluded_record(
                    level="page",
                    source_id=page_doc.source_id,
                    document_id=page_doc.document_id,
                    page_id=page_doc.page_id,
                    line_id=None,
                    profile_id=page_doc.profile_id,
                    reasons=["no_eligible_lines_remaining"],
                )
            )

    page_ids = [pg.page_id for pg, _ in eligible_pages]
    uf = _UnionFind(page_ids)
    page_lines_map = {pg.page_id: lines for pg, lines in eligible_pages}
    page_doc_map = {pg.page_id: pg for pg, _ in eligible_pages}

    # 1. Exact SHA-256 & perceptual dHash near-duplicate clustering (always enforced).
    sha_owner: dict[str, str] = {}
    dup_uf = _UnionFind(page_ids)
    for pid in page_ids:
        sha = page_doc_map[pid].page_image_sha256
        if sha in sha_owner:
            uf.union(sha_owner[sha], pid)
            dup_uf.union(sha_owner[sha], pid)
        else:
            sha_owner[sha] = pid

    for i in range(len(page_ids)):
        p1 = page_ids[i]
        h1 = dhashes.get(p1)
        if not h1:
            continue
        for j in range(i + 1, len(page_ids)):
            p2 = page_ids[j]
            h2 = dhashes.get(p2)
            if not h2:
                continue
            if hamming_distance_64(h1, h2) <= config.near_duplicate_hamming_threshold:
                uf.union(p1, p2)
                dup_uf.union(p1, p2)

    # 2. Document, work-group, and HTR writer clustering.
    if config.split_granularity == "document_or_writer":
        doc_owner: dict[str, str] = {}
        work_owner: dict[str, str] = {}
        writer_owner: dict[str, str] = {}
        for pid in page_ids:
            pg = page_doc_map[pid]
            if pg.document_id in doc_owner:
                uf.union(doc_owner[pg.document_id], pid)
            else:
                doc_owner[pg.document_id] = pid

            wgrp = work_groups.get(pg.document_id, pg.document_id)
            if wgrp in work_owner:
                uf.union(work_owner[wgrp], pid)
            else:
                work_owner[wgrp] = pid

            if (
                target_spec.text_modality == "handwritten"
                and pg.writer_id
                and pg.writer_id.strip().lower() != "unknown"
                and config.writer_grouping == "enforce"
            ):
                if pg.writer_id in writer_owner:
                    uf.union(writer_owner[pg.writer_id], pid)
                else:
                    writer_owner[pg.writer_id] = pid

    # Group pages into deterministic cluster records.
    clusters_by_root: dict[str, list[str]] = {}
    for pid in page_ids:
        clusters_by_root.setdefault(uf.find(pid), []).append(pid)

    dup_groups_by_root: dict[str, list[str]] = {}
    for pid in page_ids:
        dup_groups_by_root.setdefault(dup_uf.find(pid), []).append(pid)

    near_dup_clusters: list[dict[str, Any]] = []
    for root in sorted(dup_groups_by_root):
        members = sorted(dup_groups_by_root[root])
        if len(members) >= 2:
            near_dup_clusters.append(
                {
                    "cluster_id": f"dup_{root}",
                    "page_ids": members,
                    "reason": f"sha256_or_dhash_distance<={config.near_duplicate_hamming_threshold}",
                }
            )

    cluster_items: list[tuple[str, list[str], int]] = []
    for root in sorted(clusters_by_root):
        members = sorted(clusters_by_root[root])
        line_cnt = sum(len(page_lines_map[p]) for p in members)
        cluster_items.append((f"cluster_{root}", members, line_cnt))

    ratios = {"train": config.train_ratio, "val": config.val_ratio, "test": config.test_ratio}
    active_splits = [s for s in SPLIT_NAMES if ratios[s] > 0.0]

    if len(cluster_items) < len(active_splits):
        raise InsufficientSplitClustersError(
            f"Profile '{canonical_profile}' has only {len(cluster_items)} independent leakage-free cluster(s), "
            f"which is fewer than the {len(active_splits)} non-zero split(s) requested ({active_splits}). "
            "Add more independent documents/writers or use split_granularity='page_prototype_only' explicitly for single-doc prototyping."
        )

    rng = random.Random(config.random_seed)
    tie_breakers = {cid: rng.random() for cid, _, _ in cluster_items}
    # Sort descending by line count, deterministically broken by seeded tie-breakers.
    ordered_clusters = sorted(
        cluster_items,
        key=lambda item: (-item[2], tie_breakers[item[0]], item[0]),
    )

    total_lines = sum(item[2] for item in ordered_clusters)
    target_lines = {s: ratios[s] * total_lines for s in SPLIT_NAMES}
    assigned: dict[str, list[tuple[str, list[str], int]]] = {s: [] for s in SPLIT_NAMES}
    cur_lines = {s: 0 for s in SPLIT_NAMES}

    # First guarantee every active split receives at least one cluster (preferring train last or smallest clusters?
    # Better: assign largest clusters by deficit while reserving remaining clusters if needed).
    remaining = list(ordered_clusters)
    for idx, item in enumerate(remaining):
        clusters_left_after_this = len(remaining) - idx - 1
        empty_active = [s for s in active_splits if not assigned[s]]
        if empty_active and clusters_left_after_this < len(empty_active):
            # Must place into one of the still-empty active splits to keep all requested splits non-empty.
            chosen = max(empty_active, key=lambda s: (target_lines[s] - cur_lines[s], ratios[s]))
        else:
            chosen = max(
                active_splits,
                key=lambda s: (target_lines[s] - cur_lines[s], ratios[s], -cur_lines[s]),
            )
        assigned[chosen].append(item)
        cur_lines[chosen] += item[2]

    splits_out: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLIT_NAMES}
    split_cluster_counts = {s: len(assigned[s]) for s in SPLIT_NAMES}
    split_page_counts = {s: 0 for s in SPLIT_NAMES}
    split_line_counts = {s: 0 for s in SPLIT_NAMES}

    for s in SPLIT_NAMES:
        for cid, members, _ in sorted(assigned[s], key=lambda item: item[0]):
            split_page_counts[s] += len(members)
            for pid in members:
                for line_entry in page_lines_map[pid]:
                    rec = dict(line_entry)
                    rec["cluster_id"] = cid
                    splits_out[s].append(rec)
        split_line_counts[s] = len(splits_out[s])

    verify_no_split_leakage(
        splits_out,
        split_granularity=config.split_granularity,
        text_modality=target_spec.text_modality,
        near_duplicate_hamming_threshold=config.near_duplicate_hamming_threshold,
        enforce_writer_disjoint=(config.writer_grouping == "enforce"),
    )

    if config.split_granularity == "page_prototype_only":
        split_policy = "page_dhash_prototype_cluster_v1"
    elif config.writer_grouping == "writer_seen_fallback":
        split_policy = "document_dhash_cluster_writer_seen_v1"
        warnings.append(
            "WRITER_SEEN_WARNING: split_policy='document_dhash_cluster_writer_seen_v1' splits by document/dHash "
            "while allowing the same writer across train/val/test; results MUST be labeled WRITER-SEEN and do NOT "
            "measure writer-independent generalization."
        )
    else:
        split_policy = "document_writer_dhash_cluster_v1"

    manifest_core: dict[str, Any] = {
        "schema_version": "p04_dataset_split_manifest_v1",
        "dataset_version": config.dataset_version,
        "profile_id": canonical_profile,
        "handwriting_style_filter": config.handwriting_style_filter,
        "split_policy": split_policy,
        "split_granularity": config.split_granularity,
        "random_seed": config.random_seed,
        "ratios": ratios,
        "near_duplicate_hamming_threshold": config.near_duplicate_hamming_threshold,
        "require_second_review": config.require_second_review,
        "source_registry_sha256": source_registry.source_registry_sha256,
        "summary": {
            "total_eligible_clusters": len(cluster_items),
            "total_eligible_pages": len(eligible_pages),
            "total_eligible_lines": total_lines,
            "total_excluded_records": len(excluded),
            "split_cluster_counts": split_cluster_counts,
            "split_page_counts": split_page_counts,
            "split_line_counts": split_line_counts,
        },
        "excluded_records": excluded,
        "near_duplicate_clusters": near_dup_clusters,
        "warnings": list(dict.fromkeys(warnings)),
        "splits": splits_out,
    }
    content_sha = sha256(
        json.dumps(manifest_core, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    manifest = {
        **manifest_core,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_content_sha256": content_sha,
    }
    validate_dataset_split_manifest(manifest)
    return manifest


def save_split_manifest(manifest: dict[str, Any], output_path: str | Path) -> Path:
    """Validate and atomically write a split manifest JSON outside ``data/raw/``."""
    from src.annotation.storage import assert_not_in_raw_data

    out_file = assert_not_in_raw_data(output_path)
    validate_dataset_split_manifest(manifest)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(out_file.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, out_file)
    return out_file
