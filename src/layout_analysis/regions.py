"""Structural page region, column, header, footnote, marginalia, paragraph, and non-text detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.layout_analysis.models import (
    BoundingBox,
    ComponentRole,
    ConnectedComponent,
    CoordinateFrame,
    LayoutConfig,
    LayoutRegion,
    LineSegment,
    QualityIndicators,
    ReadingDirection,
    RegionClass,
    StreamKind,
)
from src.layout_analysis.projections import (
    build_component_mask,
    compute_horizontal_projection,
    compute_vertical_projection,
    extract_active_bands_1d,
    extract_valleys_1d,
)
from src.layout_analysis.transforms import PageCoordinateTransform


@dataclass(frozen=True)
class RegionDraft:
    """Intermediate text-bearing or non-text region paired with its constituent components."""

    region: LayoutRegion
    body_components: tuple[ConnectedComponent, ...]
    diacritic_components: tuple[ConnectedComponent, ...]


def _union_component_bboxes(
    components: Sequence[ConnectedComponent],
    frame: CoordinateFrame,
) -> BoundingBox:
    box = components[0].bbox
    if box.coordinate_frame != frame:
        box = BoundingBox(
            box.x_min,
            box.y_min,
            box.x_max,
            box.y_max,
            coordinate_frame=frame,
        )
    for comp in components[1:]:
        other = comp.bbox
        if other.coordinate_frame != frame:
            other = BoundingBox(
                other.x_min,
                other.y_min,
                other.x_max,
                other.y_max,
                coordinate_frame=frame,
            )
        box = box.union(other)
    return box


def _centroid_inside(comp: ConnectedComponent, box: BoundingBox) -> bool:
    return (
        box.x_min <= comp.centroid_x < box.x_max
        and box.y_min <= comp.centroid_y < box.y_max
    )


def _make_region(
    *,
    region_id: str,
    page_index: int,
    region_class: RegionClass,
    stream: StreamKind,
    direction: ReadingDirection,
    working_bbox: BoundingBox,
    transform: PageCoordinateTransform,
    body_components: Sequence[ConnectedComponent],
    diacritic_components: Sequence[ConnectedComponent] = (),
    parent_region_id: str | None = None,
    anchor_line_id: str | None = None,
    confidence: float = 0.92,
    requires_manual_review: bool = False,
    warnings: Sequence[str] = (),
) -> LayoutRegion:
    orig_poly = transform.working_bbox_to_original_polygon(working_bbox)
    orig_bbox, was_clipped = transform.working_bbox_to_original_bbox(working_bbox)
    warn_list = list(warnings)
    if was_clipped and "rotated_polygon_clipped_at_page_edge" not in warn_list:
        warn_list.append("rotated_polygon_clipped_at_page_edge")

    total_ink = sum(c.area for c in body_components) + sum(c.area for c in diacritic_components)
    ink_ratio = float(total_ink) / float(max(1, working_bbox.area))
    touches_border = (
        working_bbox.x_min <= 1
        or working_bbox.y_min <= 1
        or working_bbox.x_max >= transform.working_width - 1
        or working_bbox.y_max >= transform.working_height - 1
    )

    return LayoutRegion(
        region_id=region_id,
        page_index=page_index,
        region_class=region_class,
        stream=stream,
        order_index=None,
        direction=direction,
        parent_region_id=parent_region_id,
        anchor_line_id=anchor_line_id,
        original_bbox=orig_bbox,
        original_polygon=orig_poly,
        working_bbox=working_bbox,
        line_ids=(),
        quality=QualityIndicators(
            confidence=confidence,
            ink_ratio=ink_ratio,
            component_count=len(body_components) + len(diacritic_components),
            diacritic_component_count=len(diacritic_components),
            touches_page_border=touches_border,
            has_neighbor_intrusion=False,
            possibly_merged=False,
            requires_manual_review=requires_manual_review,
            warnings=tuple(dict.fromkeys(warn_list)),
        ),
    )


def _find_valid_column_gutters(
    zone_bodies: Sequence[ConnectedComponent],
    label_map: np.ndarray,
    page_shape: tuple[int, int],
    min_gutter_px: int,
) -> list[int]:
    """Find x-cut midpoints of vertical whitespace gutters not bridged by any TEXT_BODY."""
    if len(zone_bodies) < 2:
        return []
    body_mask = build_component_mask(page_shape, zone_bodies, label_map=label_map)
    v_proj = compute_vertical_projection(body_mask)
    active_x = extract_active_bands_1d(v_proj.astype(np.float64), min_value=1.0, merge_gap=0)
    valleys = extract_valleys_1d(active_x, min_valley_width=min_gutter_px)
    if not valleys:
        return []

    cuts: list[int] = []
    for gx0, gx1 in valleys:
        # Ensure no component bridges completely across the gutter and both sides hold content.
        left_count = sum(1 for c in zone_bodies if c.centroid_x < gx0)
        right_count = sum(1 for c in zone_bodies if c.centroid_x >= gx1)
        bridging = sum(1 for c in zone_bodies if c.bbox.x_min < gx0 and c.bbox.x_max > gx1)
        if left_count > 0 and right_count > 0 and bridging == 0:
            cuts.append((gx0 + gx1) // 2)
    return cuts


def _partition_by_y_cuts(
    bodies: Sequence[ConnectedComponent],
    diacritics: Sequence[ConnectedComponent],
    y_cuts: Sequence[int],
) -> list[tuple[list[ConnectedComponent], list[ConnectedComponent]]]:
    """Partition components into ordered top-to-bottom horizontal buckets across ``y_cuts``."""
    sorted_cuts = sorted(set(y_cuts))
    n_buckets = len(sorted_cuts) + 1
    body_buckets: list[list[ConnectedComponent]] = [[] for _ in range(n_buckets)]
    diac_buckets: list[list[ConnectedComponent]] = [[] for _ in range(n_buckets)]

    def bucket_for(y: float) -> int:
        for idx, cut in enumerate(sorted_cuts):
            if y < cut:
                return idx
        return len(sorted_cuts)

    for comp in bodies:
        body_buckets[bucket_for(comp.centroid_y)].append(comp)
    for comp in diacritics:
        diac_buckets[bucket_for(comp.centroid_y)].append(comp)

    return [
        (b_list, d_list)
        for b_list, d_list in zip(body_buckets, diac_buckets)
        if b_list or d_list
    ]


def _partition_by_x_cuts(
    bodies: Sequence[ConnectedComponent],
    diacritics: Sequence[ConnectedComponent],
    x_cuts: Sequence[int],
) -> list[tuple[list[ConnectedComponent], list[ConnectedComponent]]]:
    """Partition components into ordered left-to-right vertical strips across ``x_cuts``."""
    sorted_cuts = sorted(set(x_cuts))
    n_strips = len(sorted_cuts) + 1
    body_strips: list[list[ConnectedComponent]] = [[] for _ in range(n_strips)]
    diac_strips: list[list[ConnectedComponent]] = [[] for _ in range(n_strips)]

    def strip_for(x: float) -> int:
        for idx, cut in enumerate(sorted_cuts):
            if x < cut:
                return idx
        return len(sorted_cuts)

    for comp in bodies:
        body_strips[strip_for(comp.centroid_x)].append(comp)
    for comp in diacritics:
        diac_strips[strip_for(comp.centroid_x)].append(comp)

    return [
        (b_list, d_list)
        for b_list, d_list in zip(body_strips, diac_strips)
        if b_list or d_list
    ]


def _compute_horizontal_macro_cuts(
    bodies: Sequence[ConnectedComponent],
    h_separators: Sequence[ConnectedComponent],
    label_map: np.ndarray,
    page_shape: tuple[int, int],
    config: LayoutConfig,
    body_h_med: float,
) -> list[int]:
    """Find horizontal macro-zone splits at separators, wide valleys, or column-revealing gaps."""
    if not bodies:
        return []
    frame = bodies[0].bbox.coordinate_frame
    text_bbox = _union_component_bboxes(bodies, frame)

    cuts: list[int] = []
    # 1. Explicit horizontal separators spanning at least 25% of the text width
    for sep in h_separators:
        if sep.bbox.width >= max(48, int(round(0.25 * text_bbox.width))):
            cuts.append(int(round(sep.centroid_y)))

    # 2. Wide horizontal valleys (header/footer/block transitions)
    # Respect the page's typical inter-line spacing so wide-spaced columns are not sliced row-by-row.
    body_mask = build_component_mask(page_shape, bodies, label_map=label_map)
    h_proj = compute_horizontal_projection(body_mask)
    active_y = extract_active_bands_1d(h_proj.astype(np.float64), min_value=1.0, merge_gap=1)
    all_valleys = extract_valleys_1d(active_y, min_valley_width=1)
    typical_line_gap = (
        float(np.median([v1 - v0 for v0, v1 in all_valleys]))
        if len(all_valleys) >= 3
        else 0.0
    )
    macro_gap = max(
        16,
        int(round(config.macro_zone_gap_body_scale * body_h_med)),
        int(round(1.45 * typical_line_gap)),
    )
    for vy0, vy1 in extract_valleys_1d(active_y, min_valley_width=macro_gap):
        cuts.append((vy0 + vy1) // 2)

    # 3. Recursive XY-cut check: if a bucket still has a full-width header/footer preventing
    # column detection, split at a secondary horizontal gap (>= 1.25 * body_h_med) when doing
    # so uncovers multi-column gutters in one of the resulting sub-zones.
    min_gutter = max(config.min_column_gutter_px, int(round(config.column_gutter_body_scale * body_h_med)))
    secondary_gap = max(10, int(round(1.25 * body_h_med)))
    buckets = _partition_by_y_cuts(bodies, [], cuts)
    extra_cuts: list[int] = []

    for b_list, _ in buckets:
        if len(b_list) < 4:
            continue
        if _find_valid_column_gutters(b_list, label_map, page_shape, min_gutter):
            continue
        sub_mask = build_component_mask(page_shape, b_list, label_map=label_map)
        sub_hp = compute_horizontal_projection(sub_mask)
        sub_active = extract_active_bands_1d(sub_hp.astype(np.float64), min_value=1.0, merge_gap=1)
        sub_valleys = extract_valleys_1d(sub_active, min_valley_width=secondary_gap)
        for vy0, vy1 in sub_valleys:
            candidate_cut = (vy0 + vy1) // 2
            top_b = [c for c in b_list if c.centroid_y < candidate_cut]
            bot_b = [c for c in b_list if c.centroid_y >= candidate_cut]
            if (
                top_b
                and bot_b
                and (
                    _find_valid_column_gutters(top_b, label_map, page_shape, min_gutter)
                    or _find_valid_column_gutters(bot_b, label_map, page_shape, min_gutter)
                )
            ):
                extra_cuts.append(candidate_cut)

    return sorted(set(cuts + extra_cuts))


def detect_page_regions(
    classified_components: Sequence[ConnectedComponent],
    label_map: np.ndarray,
    page_shape: tuple[int, int],
    page_index: int,
    config: LayoutConfig,
    transform: PageCoordinateTransform,
    body_h_med: float,
) -> tuple[tuple[RegionDraft, ...], tuple[str, ...]]:
    """Detect non-text regions, headers, columns, main blocks, marginalia, and footnotes."""
    page_h, page_w = page_shape
    working_frame = transform.working_frame
    warnings: list[str] = []

    separators = [c for c in classified_components if c.role == ComponentRole.SEPARATOR]
    images = [c for c in classified_components if c.role == ComponentRole.IMAGE]
    tables = [c for c in classified_components if c.role == ComponentRole.TABLE_GRID]
    bodies = [c for c in classified_components if c.role == ComponentRole.TEXT_BODY]
    diacritics = [c for c in classified_components if c.role == ComponentRole.DIACRITIC_OR_DOT]

    absorbed_ids: set[int] = set()
    drafts: list[RegionDraft] = []
    reg_counter = 0

    def next_region_id(prefix: str) -> str:
        nonlocal reg_counter
        rid = f"{prefix}_{reg_counter:04d}"
        reg_counter += 1
        return rid

    # 1. Non-text regions first (TABLE, IMAGE, SEPARATOR)
    for tbl in tables:
        absorbed_bodies = [c for c in bodies if _centroid_inside(c, tbl.bbox)]
        absorbed_diacs = [c for c in diacritics if _centroid_inside(c, tbl.bbox)]
        for c in absorbed_bodies + absorbed_diacs:
            absorbed_ids.add(c.component_id)
        reg = _make_region(
            region_id=next_region_id("region"),
            page_index=page_index,
            region_class=RegionClass.TABLE,
            stream=StreamKind.NON_TEXT,
            direction=config.reading_direction,
            working_bbox=tbl.bbox,
            transform=transform,
            body_components=[tbl, *absorbed_bodies],
            diacritic_components=absorbed_diacs,
            confidence=0.82,
            requires_manual_review=True,
            warnings=("table_structure_detected_manual_review",),
        )
        drafts.append(RegionDraft(region=reg, body_components=(), diacritic_components=()))
        warnings.append("table_structure_detected_manual_review")

    for img_comp in images:
        if img_comp.component_id in absorbed_ids:
            continue
        absorbed_bodies = [
            c for c in bodies if c.component_id not in absorbed_ids and _centroid_inside(c, img_comp.bbox)
        ]
        absorbed_diacs = [
            c for c in diacritics if c.component_id not in absorbed_ids and _centroid_inside(c, img_comp.bbox)
        ]
        for c in absorbed_bodies + absorbed_diacs:
            absorbed_ids.add(c.component_id)
        reg = _make_region(
            region_id=next_region_id("region"),
            page_index=page_index,
            region_class=RegionClass.IMAGE,
            stream=StreamKind.NON_TEXT,
            direction=config.reading_direction,
            working_bbox=img_comp.bbox,
            transform=transform,
            body_components=[img_comp, *absorbed_bodies],
            diacritic_components=absorbed_diacs,
            confidence=0.90,
            requires_manual_review=False,
            warnings=("non_text_image_region_detected",),
        )
        drafts.append(RegionDraft(region=reg, body_components=(), diacritic_components=()))

    h_separators: list[ConnectedComponent] = []
    for sep in separators:
        if sep.component_id in absorbed_ids:
            continue
        if sep.bbox.width > sep.bbox.height:
            h_separators.append(sep)
        reg = _make_region(
            region_id=next_region_id("region"),
            page_index=page_index,
            region_class=RegionClass.SEPARATOR,
            stream=StreamKind.NON_TEXT,
            direction=config.reading_direction,
            working_bbox=sep.bbox,
            transform=transform,
            body_components=[sep],
            confidence=0.95,
            requires_manual_review=False,
        )
        drafts.append(RegionDraft(region=reg, body_components=(), diacritic_components=()))

    rem_bodies = [c for c in bodies if c.component_id not in absorbed_ids]
    rem_diacs = [c for c in diacritics if c.component_id not in absorbed_ids]

    if not rem_bodies:
        if rem_diacs:
            # Never silently discard orphan diacritics
            orphan_box = _union_component_bboxes(rem_diacs, working_frame)
            reg = _make_region(
                region_id=next_region_id("region"),
                page_index=page_index,
                region_class=RegionClass.UNKNOWN,
                stream=StreamKind.PRIMARY,
                direction=config.reading_direction,
                working_bbox=orphan_box,
                transform=transform,
                body_components=rem_diacs,
                confidence=0.40,
                requires_manual_review=True,
                warnings=("orphan_small_components_only",),
            )
            drafts.append(
                RegionDraft(
                    region=reg,
                    body_components=tuple(rem_diacs),
                    diacritic_components=(),
                )
            )
            warnings.append("orphan_small_components_only")
        return tuple(drafts), tuple(dict.fromkeys(warnings))

    # 2. Horizontal macro-zone partitioning
    y_cuts = _compute_horizontal_macro_cuts(
        rem_bodies,
        h_separators,
        label_map,
        page_shape,
        config,
        body_h_med,
    )
    macro_zones = _partition_by_y_cuts(rem_bodies, rem_diacs, y_cuts)
    min_gutter = max(config.min_column_gutter_px, int(round(config.column_gutter_body_scale * body_h_med)))

    n_zones = len(macro_zones)
    for zone_idx, (z_bodies, z_diacs) in enumerate(macro_zones):
        if not z_bodies:
            # Attach stray diacritics to nearest populated zone or preserve as UNKNOWN
            if z_diacs:
                box = _union_component_bboxes(z_diacs, working_frame)
                reg = _make_region(
                    region_id=next_region_id("region"),
                    page_index=page_index,
                    region_class=RegionClass.UNKNOWN,
                    stream=StreamKind.PRIMARY,
                    direction=config.reading_direction,
                    working_bbox=box,
                    transform=transform,
                    body_components=z_diacs,
                    confidence=0.45,
                    requires_manual_review=True,
                    warnings=("isolated_small_components_preserved",),
                )
                drafts.append(
                    RegionDraft(region=reg, body_components=tuple(z_diacs), diacritic_components=())
                )
            continue

        x_cuts = _find_valid_column_gutters(z_bodies, label_map, page_shape, min_gutter)
        strips = _partition_by_x_cuts(z_bodies, z_diacs, x_cuts)
        non_empty_strips = [(sb, sd) for sb, sd in strips if sb]
        if not non_empty_strips:
            continue

        # Identify strip bounding boxes for column vs marginalia classification
        strip_boxes = [_union_component_bboxes(sb + sd, working_frame) for sb, sd in non_empty_strips]
        widest_idx = int(np.argmax([b.width * b.height for b in strip_boxes]))
        widest_box = strip_boxes[widest_idx]

        # Classify outer narrow/short side notes as MARGINALIA
        is_marginalia_strip: list[bool] = [False] * len(non_empty_strips)
        if len(non_empty_strips) >= 2:
            for s_idx, box in enumerate(strip_boxes):
                is_outer = s_idx == 0 or s_idx == (len(non_empty_strips) - 1)
                if not is_outer or s_idx == widest_idx:
                    continue
                if (
                    box.width <= 0.25 * page_w
                    and box.width <= 0.48 * widest_box.width
                    and box.height <= 0.65 * widest_box.height
                ):
                    is_marginalia_strip[s_idx] = True

        primary_strip_count = sum(1 for m in is_marginalia_strip if not m)

        # Check zone-level footnote status (below a lower separator or separated at bottom)
        zone_box = _union_component_bboxes(z_bodies, working_frame)
        has_separator_above = any(sep.centroid_y < zone_box.y_min for sep in h_separators)
        zone_h_med = float(np.median([c.bbox.height for c in z_bodies]))
        is_footnote_zone = (
            (zone_idx == n_zones - 1 and n_zones >= 2)
            and (
                (has_separator_above and zone_box.y_min >= 0.55 * page_h)
                or (zone_box.y_min >= 0.72 * page_h and zone_h_med <= 0.98 * body_h_med)
            )
        )

        for s_idx, ((sb, sd), s_box) in enumerate(zip(non_empty_strips, strip_boxes)):
            if is_marginalia_strip[s_idx]:
                reg_cls = RegionClass.MARGINALIA
                stream = StreamKind.MARGINALIA
                manual = True
                reg_warns: tuple[str, ...] = ("marginalia_separated_from_primary_flow",)
                warnings.append("marginalia_separated_from_primary_flow")
                conf = 0.84
            elif is_footnote_zone and len(sb) >= 3:
                reg_cls = RegionClass.FOOTNOTE
                stream = StreamKind.FOOTNOTE
                manual = False
                reg_warns = ()
                conf = 0.90
            elif (
                len(non_empty_strips) == 1
                and n_zones >= 2
                and (zone_idx == 0 or zone_idx == n_zones - 1)
                and (s_box.y_max <= 0.14 * page_h or s_box.y_min >= 0.86 * page_h)
                and s_box.height <= 2.0 * body_h_med
                and s_box.width <= 5.0 * body_h_med
                and len(sb) <= 5
            ):
                reg_cls = RegionClass.PAGE_NUMBER
                stream = StreamKind.NON_TEXT
                manual = False
                reg_warns = ()
                conf = 0.88
            elif (
                len(non_empty_strips) == 1
                and zone_idx == 0
                and n_zones >= 2
                and s_box.y_max <= 0.24 * page_h
                and s_box.height <= 3.6 * body_h_med
            ):
                reg_cls = RegionClass.HEADER
                stream = StreamKind.PRIMARY
                manual = False
                reg_warns = ()
                conf = 0.91
            elif primary_strip_count >= 2:
                reg_cls = RegionClass.COLUMN
                stream = StreamKind.PRIMARY
                manual = False
                reg_warns = ()
                conf = 0.94
            else:
                reg_cls = RegionClass.MAIN_TEXT_BLOCK
                stream = StreamKind.PRIMARY
                manual = False
                reg_warns = ()
                conf = 0.94

            reg = _make_region(
                region_id=next_region_id("region"),
                page_index=page_index,
                region_class=reg_cls,
                stream=stream,
                direction=config.reading_direction,
                working_bbox=s_box,
                transform=transform,
                body_components=sb,
                diacritic_components=sd,
                confidence=conf,
                requires_manual_review=manual,
                warnings=reg_warns,
            )
            drafts.append(
                RegionDraft(
                    region=reg,
                    body_components=tuple(sb),
                    diacritic_components=tuple(sd),
                )
            )

    return tuple(drafts), tuple(dict.fromkeys(warnings))


def subdivide_paragraphs(
    regions: Sequence[LayoutRegion],
    lines: Sequence[LineSegment],
    config: LayoutConfig,
    transform: PageCoordinateTransform,
    body_h_med: float,
) -> tuple[tuple[LayoutRegion, ...], tuple[LineSegment, ...]]:
    """Split multi-paragraph ``COLUMN`` / ``MAIN_TEXT_BLOCK`` regions into child ``PARAGRAPH`` regions."""
    if not config.detect_paragraphs:
        return tuple(regions), tuple(lines)

    lines_by_region: dict[str, list[LineSegment]] = {}
    for ln in lines:
        lines_by_region.setdefault(ln.region_id, []).append(ln)

    updated_regions: list[LayoutRegion] = []
    line_region_override: dict[str, str] = {}
    para_counter = 0

    for reg in regions:
        updated_regions.append(reg)
        if reg.region_class not in (RegionClass.MAIN_TEXT_BLOCK, RegionClass.COLUMN):
            continue
        reg_lines = sorted(
            lines_by_region.get(reg.region_id, []),
            key=lambda l: l.core_ink_bbox.y_min,
        )
        if len(reg_lines) < 2:
            continue

        # Compute positive vertical gaps between consecutive lines
        gaps = [
            max(0, reg_lines[i + 1].core_ink_bbox.y_min - reg_lines[i].core_ink_bbox.y_max)
            for i in range(len(reg_lines) - 1)
        ]
        pos_gaps = [g for g in gaps if g > 0]
        med_gap = float(np.median(pos_gaps)) if pos_gaps else 0.0
        gap_threshold = max(body_h_med * 0.9, config.paragraph_gap_scale * med_gap) if med_gap > 0 else (1.5 * body_h_med)
        indent_threshold = config.paragraph_indent_body_scale * body_h_med

        col_left = reg.working_bbox.x_min
        col_right = reg.working_bbox.x_max

        groups: list[list[LineSegment]] = [[reg_lines[0]]]
        for i in range(len(reg_lines) - 1):
            curr_ln = reg_lines[i]
            nxt_ln = reg_lines[i + 1]
            v_gap = gaps[i]

            if config.reading_direction == ReadingDirection.LTR:
                nxt_indent = float(nxt_ln.core_ink_bbox.x_min - col_left)
                curr_short_end = float(col_right - curr_ln.core_ink_bbox.x_max) >= indent_threshold
            else:
                nxt_indent = float(col_right - nxt_ln.core_ink_bbox.x_max)
                curr_short_end = float(curr_ln.core_ink_bbox.x_min - col_left) >= indent_threshold

            is_new_para = (v_gap >= gap_threshold) or (nxt_indent >= indent_threshold and v_gap >= 0.4 * med_gap) or (
                curr_short_end and nxt_indent >= 0.8 * indent_threshold
            )
            if is_new_para:
                groups.append([nxt_ln])
            else:
                groups[-1].append(nxt_ln)

        if len(groups) < 2:
            continue

        for grp in groups:
            para_id = f"para_{para_counter:04d}"
            para_counter += 1
            para_box = grp[0].working_bbox
            for ln in grp[1:]:
                para_box = para_box.union(ln.working_bbox)
            orig_poly = transform.working_bbox_to_original_polygon(para_box)
            orig_bbox, _ = transform.working_bbox_to_original_bbox(para_box)
            para_reg = LayoutRegion(
                region_id=para_id,
                page_index=reg.page_index,
                region_class=RegionClass.PARAGRAPH,
                stream=reg.stream,
                order_index=None,
                direction=reg.direction,
                parent_region_id=reg.region_id,
                anchor_line_id=None,
                original_bbox=orig_bbox,
                original_polygon=orig_poly,
                working_bbox=para_box,
                line_ids=tuple(ln.line_id for ln in grp),
                quality=QualityIndicators(
                    confidence=reg.quality.confidence,
                    ink_ratio=float(np.mean([ln.quality.ink_ratio for ln in grp])),
                    component_count=sum(ln.quality.component_count for ln in grp),
                    diacritic_component_count=sum(ln.quality.diacritic_component_count for ln in grp),
                    touches_page_border=any(ln.quality.touches_page_border for ln in grp),
                    has_neighbor_intrusion=any(ln.quality.has_neighbor_intrusion for ln in grp),
                    possibly_merged=any(ln.quality.possibly_merged for ln in grp),
                    requires_manual_review=any(ln.quality.requires_manual_review for ln in grp),
                    warnings=(),
                ),
            )
            updated_regions.append(para_reg)
            for ln in grp:
                line_region_override[ln.line_id] = para_id

    updated_lines: list[LineSegment] = []
    for ln in lines:
        new_rid = line_region_override.get(ln.line_id)
        if new_rid is None:
            updated_lines.append(ln)
        else:
            updated_lines.append(
                LineSegment(
                    line_id=ln.line_id,
                    page_index=ln.page_index,
                    region_id=new_rid,
                    column_id=ln.region_id,
                    stream=ln.stream,
                    order_index=ln.order_index,
                    direction=ln.direction,
                    original_bbox=ln.original_bbox,
                    original_polygon=ln.original_polygon,
                    working_bbox=ln.working_bbox,
                    core_ink_bbox=ln.core_ink_bbox,
                    baseline_y=ln.baseline_y,
                    quality=ln.quality,
                    crop_image=ln.crop_image,
                    crop_file_name=ln.crop_file_name,
                    crop_sha256=ln.crop_sha256,
                )
            )

    return tuple(updated_regions), tuple(updated_lines)
