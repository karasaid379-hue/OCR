"""Explicit LTR / RTL reading-order solver, anchor linking, and ambiguity detection."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Sequence

from src.layout_analysis.models import (
    BoundingBox,
    LayoutConfig,
    LayoutRegion,
    LineSegment,
    ReadingDirection,
    ReadingOrderEdge,
    ReadingOrderGraph,
    ReadingOrderNode,
    RegionClass,
    StreamKind,
)


def _vertical_overlap_fraction(a: BoundingBox, b: BoundingBox) -> float:
    ov = max(0, min(a.y_max, b.y_max) - max(a.y_min, b.y_min))
    min_h = max(1, min(a.height, b.height))
    return float(ov) / float(min_h)


def _horizontal_overlap_fraction(a: BoundingBox, b: BoundingBox) -> float:
    ov = max(0, min(a.x_max, b.x_max) - max(a.x_min, b.x_min))
    min_w = max(1, min(a.width, b.width))
    return float(ov) / float(min_w)


def _order_regions_in_tiers(
    regs: Sequence[LayoutRegion],
    direction: ReadingDirection,
) -> tuple[list[LayoutRegion], bool, list[str]]:
    """Group regions into horizontal tiers and sort LTR or RTL within each tier."""
    if not regs:
        return [], False, []

    sorted_y = sorted(regs, key=lambda r: (r.working_bbox.y_min, r.working_bbox.x_min))
    tiers: list[list[LayoutRegion]] = [[sorted_y[0]]]

    for reg in sorted_y[1:]:
        placed = False
        for tier in tiers:
            if any(_vertical_overlap_fraction(reg.working_bbox, existing.working_bbox) >= 0.35 for existing in tier):
                tier.append(reg)
                placed = True
                break
        if not placed:
            tiers.append([reg])

    tiers.sort(key=lambda t: min(r.working_bbox.y_min for r in t))

    is_ambiguous = False
    reasons: list[str] = []
    ordered: list[LayoutRegion] = []

    for tier in tiers:
        if direction == ReadingDirection.LTR:
            tier_sorted = sorted(tier, key=lambda r: (r.working_bbox.x_min, r.working_bbox.y_min))
        else:
            tier_sorted = sorted(tier, key=lambda r: (-r.working_bbox.x_max, r.working_bbox.y_min))

        # Flag staggered / non-guillotine horizontal overlap within a tier
        for i in range(len(tier_sorted)):
            for j in range(i + 1, len(tier_sorted)):
                if _horizontal_overlap_fraction(tier_sorted[i].working_bbox, tier_sorted[j].working_bbox) >= 0.25:
                    is_ambiguous = True
                    reasons.append("ambiguous_overlapping_regions_in_tier")
        if len(tier_sorted) > 3:
            is_ambiguous = True
            reasons.append("irregular_multi_column_count_gt_3")

        ordered.extend(tier_sorted)

    return ordered, is_ambiguous, list(dict.fromkeys(reasons))


def _line_sort_key(line: LineSegment, direction: ReadingDirection) -> tuple[int, int]:
    if direction == ReadingDirection.LTR:
        return (line.core_ink_bbox.y_min, line.core_ink_bbox.x_min)
    return (line.core_ink_bbox.y_min, -line.core_ink_bbox.x_max)


def solve_reading_order(
    regions: Sequence[LayoutRegion],
    lines: Sequence[LineSegment],
    config: LayoutConfig,
) -> tuple[
    tuple[LayoutRegion, ...],
    tuple[LineSegment, ...],
    ReadingOrderGraph,
    bool,
    tuple[str, ...],
]:
    """Build an explicit reading-order sequence and graph across primary, footnote, and marginalia streams."""
    direction = config.reading_direction

    primary_containers = [
        r
        for r in regions
        if r.stream == StreamKind.PRIMARY and r.region_class != RegionClass.PARAGRAPH
    ]
    paragraph_regions = [r for r in regions if r.region_class == RegionClass.PARAGRAPH]
    footnote_regions = [r for r in regions if r.stream == StreamKind.FOOTNOTE]
    marginalia_regions = [r for r in regions if r.stream == StreamKind.MARGINALIA]
    nontext_regions = [r for r in regions if r.stream == StreamKind.NON_TEXT]

    ordered_primary, p_ambig, p_reasons = _order_regions_in_tiers(primary_containers, direction)
    ordered_footnotes, f_ambig, f_reasons = _order_regions_in_tiers(footnote_regions, direction)
    ordered_marginalia = sorted(
        marginalia_regions,
        key=lambda r: (
            r.working_bbox.y_min,
            r.working_bbox.x_min if direction == ReadingDirection.LTR else -r.working_bbox.x_max,
        ),
    )

    # Index lines by region_id and column_id
    lines_by_region: dict[str, list[LineSegment]] = {}
    lines_by_column: dict[str, list[LineSegment]] = {}
    for ln in lines:
        lines_by_region.setdefault(ln.region_id, []).append(ln)
        if ln.column_id is not None:
            lines_by_column.setdefault(ln.column_id, []).append(ln)

    paras_by_parent: dict[str, list[LayoutRegion]] = {}
    for para in paragraph_regions:
        if para.parent_region_id is not None:
            paras_by_parent.setdefault(para.parent_region_id, []).append(para)

    ordered_lines: list[LineSegment] = []
    ordered_regions_with_indices: list[LayoutRegion] = []
    region_nodes: list[ReadingOrderNode] = []
    line_nodes: list[ReadingOrderNode] = []
    edges: list[ReadingOrderEdge] = []

    reg_order_idx = 0
    line_order_idx = 0
    prev_primary_line_id: str | None = None
    prev_primary_container_id: str | None = None

    def process_container(
        reg: LayoutRegion,
        *,
        is_primary_flow: bool,
        first_footnote_transition: bool = False,
    ) -> None:
        nonlocal reg_order_idx, line_order_idx, prev_primary_line_id, prev_primary_container_id

        cur_reg_idx = reg_order_idx
        reg_order_idx += 1

        # Collect lines belonging to this container (whether directly or via child paragraphs)
        child_paras = sorted(
            paras_by_parent.get(reg.region_id, []),
            key=lambda p: (p.working_bbox.y_min, p.working_bbox.x_min),
        )
        if child_paras:
            container_lines: list[LineSegment] = []
            for p_reg in child_paras:
                p_lines = sorted(
                    lines_by_region.get(p_reg.region_id, []),
                    key=lambda ln: _line_sort_key(ln, direction),
                )
                container_lines.extend(p_lines)
        else:
            container_lines = sorted(
                lines_by_region.get(reg.region_id, []),
                key=lambda ln: _line_sort_key(ln, direction),
            )

        assigned_line_ids_by_para: dict[str, list[str]] = {p.region_id: [] for p in child_paras}
        container_line_ids: list[str] = []

        prev_local_id: str | None = None
        for idx_in_reg, ln in enumerate(container_lines):
            new_ln = replace(ln, order_index=line_order_idx)
            ordered_lines.append(new_ln)
            container_line_ids.append(new_ln.line_id)
            if new_ln.region_id in assigned_line_ids_by_para:
                assigned_line_ids_by_para[new_ln.region_id].append(new_ln.line_id)

            line_nodes.append(
                ReadingOrderNode(
                    element_id=new_ln.line_id,
                    element_kind="line",
                    stream=new_ln.stream,
                    order_index=line_order_idx,
                    direction=new_ln.direction,
                    confidence=new_ln.quality.confidence,
                    requires_manual_review=new_ln.quality.requires_manual_review,
                )
            )

            if is_primary_flow:
                if idx_in_reg == 0 and prev_primary_line_id is not None and prev_primary_container_id != reg.region_id:
                    edges.append(
                        ReadingOrderEdge(
                            source_id=prev_primary_line_id,
                            target_id=new_ln.line_id,
                            edge_type="column_transition",
                        )
                    )
                elif prev_local_id is not None:
                    edges.append(
                        ReadingOrderEdge(
                            source_id=prev_local_id,
                            target_id=new_ln.line_id,
                            edge_type="next_in_flow",
                        )
                    )
                prev_primary_line_id = new_ln.line_id
                prev_primary_container_id = reg.region_id
            else:
                if idx_in_reg == 0 and first_footnote_transition and prev_primary_line_id is not None:
                    edges.append(
                        ReadingOrderEdge(
                            source_id=prev_primary_line_id,
                            target_id=new_ln.line_id,
                            edge_type="footnote_supplement",
                        )
                    )
                elif prev_local_id is not None:
                    edges.append(
                        ReadingOrderEdge(
                            source_id=prev_local_id,
                            target_id=new_ln.line_id,
                            edge_type="next_in_flow",
                        )
                    )

            prev_local_id = new_ln.line_id
            line_order_idx += 1

        updated_container = replace(
            reg,
            order_index=cur_reg_idx,
            line_ids=tuple(container_line_ids),
        )
        ordered_regions_with_indices.append(updated_container)
        region_nodes.append(
            ReadingOrderNode(
                element_id=updated_container.region_id,
                element_kind="region",
                stream=updated_container.stream,
                order_index=cur_reg_idx,
                direction=updated_container.direction,
                confidence=updated_container.quality.confidence,
                requires_manual_review=updated_container.quality.requires_manual_review,
            )
        )

        # Assign sequential order_index to child PARAGRAPH regions right after parent container
        for p_reg in child_paras:
            p_idx = reg_order_idx
            reg_order_idx += 1
            updated_para = replace(
                p_reg,
                order_index=p_idx,
                line_ids=tuple(assigned_line_ids_by_para[p_reg.region_id]),
            )
            ordered_regions_with_indices.append(updated_para)
            region_nodes.append(
                ReadingOrderNode(
                    element_id=updated_para.region_id,
                    element_kind="region",
                    stream=updated_para.stream,
                    order_index=p_idx,
                    direction=updated_para.direction,
                    confidence=updated_para.quality.confidence,
                    requires_manual_review=updated_para.quality.requires_manual_review,
                )
            )

    for reg in ordered_primary:
        process_container(reg, is_primary_flow=True)

    primary_lines_snapshot = [ln for ln in ordered_lines if ln.stream == StreamKind.PRIMARY]

    for f_idx, reg in enumerate(ordered_footnotes):
        process_container(
            reg,
            is_primary_flow=False,
            first_footnote_transition=(f_idx == 0),
        )

    # Process MARGINALIA separately and link each to its nearest candidate primary anchor line
    for reg in ordered_marginalia:
        cur_reg_idx = reg_order_idx
        reg_order_idx += 1
        m_lines = sorted(
            lines_by_region.get(reg.region_id, []),
            key=lambda ln: _line_sort_key(ln, direction),
        )
        anchor_id: str | None = None
        if primary_lines_snapshot:
            m_cx, m_cy = reg.working_bbox.center
            anchor_line = min(
                primary_lines_snapshot,
                key=lambda pl: (
                    abs(pl.working_bbox.center[1] - m_cy)
                    + 0.15 * abs(pl.working_bbox.center[0] - m_cx)
                ),
            )
            anchor_id = anchor_line.line_id
            edges.append(
                ReadingOrderEdge(
                    source_id=anchor_id,
                    target_id=reg.region_id,
                    edge_type="marginal_anchor_candidate",
                )
            )

        m_line_ids: list[str] = []
        prev_m_id: str | None = None
        for ln in m_lines:
            new_ln = replace(ln, order_index=line_order_idx)
            ordered_lines.append(new_ln)
            m_line_ids.append(new_ln.line_id)
            line_nodes.append(
                ReadingOrderNode(
                    element_id=new_ln.line_id,
                    element_kind="line",
                    stream=new_ln.stream,
                    order_index=line_order_idx,
                    direction=new_ln.direction,
                    confidence=new_ln.quality.confidence,
                    requires_manual_review=True,
                )
            )
            if prev_m_id is not None:
                edges.append(
                    ReadingOrderEdge(
                        source_id=prev_m_id,
                        target_id=new_ln.line_id,
                        edge_type="next_in_flow",
                    )
                )
            prev_m_id = new_ln.line_id
            line_order_idx += 1

        updated_marg = replace(
            reg,
            order_index=cur_reg_idx,
            anchor_line_id=anchor_id,
            line_ids=tuple(m_line_ids),
        )
        ordered_regions_with_indices.append(updated_marg)
        region_nodes.append(
            ReadingOrderNode(
                element_id=updated_marg.region_id,
                element_kind="region",
                stream=updated_marg.stream,
                order_index=cur_reg_idx,
                direction=updated_marg.direction,
                confidence=updated_marg.quality.confidence,
                requires_manual_review=True,
            )
        )

    # Append NON_TEXT regions (order_index=None)
    ordered_regions_with_indices.extend(nontext_regions)

    ambiguity_reasons = list(dict.fromkeys(p_reasons + f_reasons))
    if ordered_marginalia:
        ambiguity_reasons.append("marginalia_requires_anchor_confirmation")
    if any(r.region_class == RegionClass.TABLE for r in nontext_regions):
        ambiguity_reasons.append("table_layout_requires_manual_review")
    if any(ln.quality.possibly_merged for ln in ordered_lines):
        ambiguity_reasons.append("possible_merged_lines_manual_review")

    is_graph_ambiguous = p_ambig or f_ambig or bool(ordered_marginalia)
    requires_manual_review = (
        is_graph_ambiguous
        or any(r.quality.requires_manual_review for r in ordered_regions_with_indices)
        or any(ln.quality.requires_manual_review for ln in ordered_lines)
    )

    if is_graph_ambiguous:
        ord_conf = 0.72
    elif requires_manual_review:
        ord_conf = 0.85
    else:
        ord_conf = 0.97

    graph = ReadingOrderGraph(
        reading_direction=direction,
        region_nodes=tuple(region_nodes),
        line_nodes=tuple(line_nodes),
        edges=tuple(edges),
        ordering_confidence=ord_conf,
        is_ambiguous=is_graph_ambiguous,
        ambiguity_reasons=tuple(dict.fromkeys(ambiguity_reasons)),
    )

    return (
        tuple(ordered_regions_with_indices),
        tuple(ordered_lines),
        graph,
        requires_manual_review,
        tuple(dict.fromkeys(ambiguity_reasons)),
    )
