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
    clip_bbox: BoundingBox | None = None
    separator_bboxes: tuple[BoundingBox, ...] = ()


def _touches_component_pixels(
    comp: ConnectedComponent,
    target_comp: ConnectedComponent,
    label_map: np.ndarray,
    body_h_med: float,
) -> bool:
    """Return True if ``target_comp`` actually has foreground pixels near ``comp.bbox``."""
    h, w = label_map.shape
    pad = max(4, int(round(0.35 * body_h_med)))
    y0 = max(0, comp.bbox.y_min - pad)
    y1 = min(h, comp.bbox.y_max + pad)
    x0 = max(0, comp.bbox.x_min - pad)
    x1 = min(w, comp.bbox.x_max + pad)
    sub = label_map[y0:y1, x0:x1]
    if bool(np.any(sub == target_comp.component_id)):
        return True

    # Also absorb if `target_comp` tightly surrounds `comp` on all four cardinal directions.
    cx = int(min(max(0, round(comp.centroid_x)), w - 1))
    cy = int(min(max(0, round(comp.centroid_y)), h - 1))
    ray = max(20, int(round(2.0 * body_h_med)))
    tb = target_comp.bbox
    rx0, rx1 = max(tb.x_min, cx - ray), min(tb.x_max, cx + ray + 1)
    ry0, ry1 = max(tb.y_min, cy - ray), min(tb.y_max, cy + ray + 1)
    tid = target_comp.component_id
    has_up = ry0 < cy and bool(np.any(label_map[ry0:cy, cx] == tid))
    has_down = cy + 1 < ry1 and bool(np.any(label_map[cy + 1 : ry1, cx] == tid))
    has_left = rx0 < cx and bool(np.any(label_map[cy, rx0:cx] == tid))
    has_right = cx + 1 < rx1 and bool(np.any(label_map[cy, cx + 1 : rx1] == tid))
    return has_up and has_down and has_left and has_right


def _extract_table_cells(
    tbl: ConnectedComponent,
    enclosed_bodies: Sequence[ConnectedComponent],
    enclosed_diacs: Sequence[ConnectedComponent],
    label_map: np.ndarray,
    body_h_med: float,
    direction: ReadingDirection,
    working_frame: CoordinateFrame,
) -> list[tuple[BoundingBox, list[ConnectedComponent], list[ConnectedComponent]]]:
    """Decompose a populated ``TABLE_GRID`` or closed diagram box into interior cell sub-regions."""
    from src.layout_analysis.connected_components import extract_connected_components

    tb = tbl.bbox
    bw, bh = tb.width, tb.height
    grid_sub = label_map[tb.y_min : tb.y_max, tb.x_min : tb.x_max] == tbl.component_id

    # 3x3 binary dilation seals 1px corner anti-aliasing gaps before interior cavity labeling
    gp = np.pad(grid_sub, 1, mode="constant", constant_values=False)
    grid_closed = (
        gp[:-2, :-2]
        | gp[:-2, 1:-1]
        | gp[:-2, 2:]
        | gp[1:-1, :-2]
        | gp[1:-1, 1:-1]
        | gp[1:-1, 2:]
        | gp[2:, :-2]
        | gp[2:, 1:-1]
        | gp[2:, 2:]
    )

    min_cell_area = max(64, int(round(1.5 * body_h_med * body_h_med)))
    _, bg_comps = extract_connected_components(~grid_closed, connectivity=4, coordinate_frame=working_frame)

    cell_boxes: list[BoundingBox] = []
    for c in bg_comps:
        if c.area < min_cell_area:
            continue
        cb = c.bbox
        # Skip exterior background corners of rounded rectangles or exterior leaks
        touches_corner = (
            (cb.x_min == 0 and cb.y_min == 0)
            or (cb.x_max == bw and cb.y_min == 0)
            or (cb.x_min == 0 and cb.y_max == bh)
            or (cb.x_max == bw and cb.y_max == bh)
        )
        if touches_corner or (cb.width >= bw - 1 and cb.height >= bh - 1):
            continue
        cell_boxes.append(
            BoundingBox(
                x_min=tb.x_min + cb.x_min,
                y_min=tb.y_min + cb.y_min,
                x_max=tb.x_min + cb.x_max,
                y_max=tb.y_min + cb.y_max,
                coordinate_frame=working_frame,
            )
        )

    # Fallback rule-projection grid split when broken borders caused cavities to touch corners
    if not cell_boxes:
        h_bands = extract_active_bands_1d(
            (np.sum(grid_sub, axis=1) >= 0.45 * bw).astype(np.float64),
            min_value=1.0,
            merge_gap=2,
        )
        v_bands = extract_active_bands_1d(
            (np.sum(grid_sub, axis=0) >= 0.45 * bh).astype(np.float64),
            min_value=1.0,
            merge_gap=2,
        )
        y_intervals: list[tuple[int, int]] = []
        if len(h_bands) >= 2:
            for i in range(len(h_bands) - 1):
                if h_bands[i + 1][0] - h_bands[i][1] >= max(8, int(round(0.6 * body_h_med))):
                    y_intervals.append((tb.y_min + h_bands[i][1], tb.y_min + h_bands[i + 1][0]))
        if not y_intervals and bh > 6:
            y_intervals = [(tb.y_min + 2, tb.y_max - 2)]

        x_intervals: list[tuple[int, int]] = []
        if len(v_bands) >= 2:
            for i in range(len(v_bands) - 1):
                if v_bands[i + 1][0] - v_bands[i][1] >= max(8, int(round(0.6 * body_h_med))):
                    x_intervals.append((tb.x_min + v_bands[i][1], tb.x_min + v_bands[i + 1][0]))
        if not x_intervals and bw > 6:
            x_intervals = [(tb.x_min + 2, tb.x_max - 2)]

        for ry0, ry1 in y_intervals:
            for rx0, rx1 in x_intervals:
                if rx1 > rx0 + 2 and ry1 > ry0 + 2:
                    cell_boxes.append(
                        BoundingBox(
                            x_min=rx0,
                            y_min=ry0,
                            x_max=rx1,
                            y_max=ry1,
                            coordinate_frame=working_frame,
                        )
                    )

    if not cell_boxes:
        pad_x = min(3, max(1, bw // 10))
        pad_y = min(3, max(1, bh // 10))
        if tb.width > 2 * pad_x and tb.height > 2 * pad_y:
            cell_boxes = [
                BoundingBox(
                    x_min=tb.x_min + pad_x,
                    y_min=tb.y_min + pad_y,
                    x_max=tb.x_max - pad_x,
                    y_max=tb.y_max - pad_y,
                    coordinate_frame=working_frame,
                )
            ]
        else:
            cell_boxes = [tb]

    cell_bodies: list[list[ConnectedComponent]] = [[] for _ in cell_boxes]
    cell_diacs: list[list[ConnectedComponent]] = [[] for _ in cell_boxes]

    def _assign_to_cell(comp: ConnectedComponent) -> int:
        if len(cell_boxes) == 1:
            return 0
        for idx, cb in enumerate(cell_boxes):
            if _centroid_inside(comp, cb):
                return idx
        best_idx = 0
        best_dist = float("inf")
        for idx, cb in enumerate(cell_boxes):
            dx = max(0.0, float(cb.x_min - comp.centroid_x), float(comp.centroid_x - cb.x_max))
            dy = max(0.0, float(cb.y_min - comp.centroid_y), float(comp.centroid_y - cb.y_max))
            dist = dx * dx + dy * dy
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        return best_idx

    for c in enclosed_bodies:
        cell_bodies[_assign_to_cell(c)].append(c)
    for c in enclosed_diacs:
        cell_diacs[_assign_to_cell(c)].append(c)

    populated = [
        (cb, b_list, d_list)
        for cb, b_list, d_list in zip(cell_boxes, cell_bodies, cell_diacs)
        if b_list
    ]
    if not populated:
        return []

    # Sort populated cells in reading-order tiers (row-major top->bottom, LTR or RTL per tier)
    populated.sort(key=lambda item: (item[0].y_min, item[0].x_min))
    tiers: list[list[tuple[BoundingBox, list[ConnectedComponent], list[ConnectedComponent]]]] = [[populated[0]]]
    for item in populated[1:]:
        placed = False
        for tier in tiers:
            ref_box = tier[0][0]
            ov = min(item[0].y_max, ref_box.y_max) - max(item[0].y_min, ref_box.y_min)
            min_h = max(1, min(item[0].height, ref_box.height))
            if float(ov) / float(min_h) >= 0.45:
                tier.append(item)
                placed = True
                break
        if not placed:
            tiers.append([item])

    ordered_cells: list[tuple[BoundingBox, list[ConnectedComponent], list[ConnectedComponent]]] = []
    for tier in tiers:
        if direction == ReadingDirection.LTR:
            tier.sort(key=lambda item: (item[0].x_min, item[0].y_min))
        else:
            tier.sort(key=lambda item: (-item[0].x_max, item[0].y_min))
        ordered_cells.extend(tier)
    return ordered_cells


def _filter_graphic_clusters_and_connectors(
    bodies: list[ConnectedComponent],
    diacritics: list[ConnectedComponent],
    fg_mask: np.ndarray,
    body_h_med: float,
    page_shape: tuple[int, int],
    direction: ReadingDirection,
    page_index: int,
    transform: PageCoordinateTransform,
    next_region_id_fn,
) -> tuple[list[ConnectedComponent], list[ConnectedComponent], list[RegionDraft]]:
    """Filter 2D QR/matrix blocks, tall decorative emblems, and isolated diagram arrows/ornaments."""
    page_h, page_w = page_shape
    working_frame = transform.working_frame
    all_comps = bodies + diacritics
    if not all_comps:
        return bodies, diacritics, []

    non_text_ids: set[int] = set()
    extra_drafts: list[RegionDraft] = []

    # 1. Tall decorative graphic bars/arcs next to shorter stacked text (e.g. left vertical wing emblems)
    min_emblem_h = max(130.0, 4.0 * body_h_med)
    for c in bodies:
        if c.bbox.height >= min_emblem_h and c.bbox.height <= 0.35 * page_h and c.aspect_ratio <= 0.22:
            # Ensure no horizontally chained glyph of matching scale exists
            has_same_scale_peer = any(
                p.component_id != c.component_id
                and 0.65 * c.bbox.height <= p.bbox.height <= 1.45 * c.bbox.height
                and p.aspect_ratio > 0.22
                and max(0, c.bbox.x_min - p.bbox.x_max, p.bbox.x_min - c.bbox.x_max) <= 1.5 * c.bbox.height
                and (min(c.bbox.y_max, p.bbox.y_max) - max(c.bbox.y_min, p.bbox.y_min)) >= 0.50 * min(c.bbox.height, p.bbox.height)
                for p in bodies
            )
            if not has_same_scale_peer:
                non_text_ids.add(c.component_id)
                reg = _make_region(
                    region_id=next_region_id_fn("region"),
                    page_index=page_index,
                    region_class=RegionClass.IMAGE,
                    stream=StreamKind.NON_TEXT,
                    direction=direction,
                    working_bbox=c.bbox,
                    transform=transform,
                    body_components=[c],
                    confidence=0.88,
                    requires_manual_review=False,
                    warnings=("non_text_image_region_detected",),
                )
                extra_drafts.append(RegionDraft(region=reg, body_components=(), diacritic_components=()))

    # 2. 2D QR-code / dense checkerboard matrix graphic cluster detection
    remaining_for_qr = [c for c in all_comps if c.component_id not in non_text_ids]
    qr_gap = max(10, int(round(0.55 * body_h_med)))
    min_qr_dim = max(48, int(round(2.2 * body_h_med)))
    visited_qr: set[int] = set()

    for seed in remaining_for_qr:
        if seed.component_id in visited_qr or seed.component_id in non_text_ids:
            continue
        if seed.bbox.height > 0.9 * min_qr_dim and seed.area < 0.015 * page_h * page_w:
            pass
        cluster: list[ConnectedComponent] = [seed]
        visited_qr.add(seed.component_id)
        queue = [seed]
        while queue:
            cur = queue.pop(0)
            for cand in remaining_for_qr:
                if cand.component_id in visited_qr or cand.component_id in non_text_ids:
                    continue
                if cand.bbox.height > max(120.0, 2.6 * body_h_med) and cand.bbox.width > max(120.0, 2.6 * body_h_med):
                    continue
                dx = max(0, cur.bbox.x_min - cand.bbox.x_max, cand.bbox.x_min - cur.bbox.x_max)
                dy = max(0, cur.bbox.y_min - cand.bbox.y_max, cand.bbox.y_min - cur.bbox.y_max)
                if dx <= qr_gap and dy <= qr_gap:
                    visited_qr.add(cand.component_id)
                    cluster.append(cand)
                    queue.append(cand)

        if len(cluster) < 20:
            continue
        cl_box = _union_component_bboxes(cluster, working_frame)
        if cl_box.width < min_qr_dim or cl_box.height < min_qr_dim:
            continue
        cl_aspect = float(cl_box.width) / float(max(1, cl_box.height))
        if not (0.72 <= cl_aspect <= 1.38):
            continue
        med_area = float(np.median([c.area for c in cluster]))
        if med_area > 0.04 * float(cl_box.area):
            continue

        # Check inner 80% 2D projection density: QR grids have ink on almost every inner row and column
        ix0 = cl_box.x_min + max(1, int(round(0.10 * cl_box.width)))
        ix1 = cl_box.x_max - max(1, int(round(0.10 * cl_box.width)))
        iy0 = cl_box.y_min + max(1, int(round(0.10 * cl_box.height)))
        iy1 = cl_box.y_max - max(1, int(round(0.10 * cl_box.height)))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        sub_fg = fg_mask[iy0:iy1, ix0:ix1]
        active_row_frac = float(np.count_nonzero(np.any(sub_fg, axis=1))) / float(sub_fg.shape[0])
        active_col_frac = float(np.count_nonzero(np.any(sub_fg, axis=0))) / float(sub_fg.shape[1])
        if active_row_frac >= 0.68 and active_col_frac >= 0.68:
            for c in cluster:
                non_text_ids.add(c.component_id)
            reg = _make_region(
                region_id=next_region_id_fn("region"),
                page_index=page_index,
                region_class=RegionClass.IMAGE,
                stream=StreamKind.NON_TEXT,
                direction=direction,
                working_bbox=cl_box,
                transform=transform,
                body_components=[c for c in cluster if c.role == ComponentRole.TEXT_BODY] or cluster,
                diacritic_components=[c for c in cluster if c.role == ComponentRole.DIACRITIC_OR_DOT],
                confidence=0.90,
                requires_manual_review=False,
                warnings=("non_text_2d_graphic_cluster_detected",),
            )
            extra_drafts.append(RegionDraft(region=reg, body_components=(), diacritic_components=()))

    # 3. Isolated single diagram connector arrows (`→`) and tiny decorative stars (`★`)
    min_iso_dist = max(18.0, 0.9 * body_h_med)
    live_all = [c for c in all_comps if c.component_id not in non_text_ids]
    for c in [item for item in bodies if item.component_id not in non_text_ids]:
        is_connector = c.bbox.height <= 0.62 * body_h_med and c.aspect_ratio >= 2.0
        is_small_ornament = c.bbox.height <= 0.52 * body_h_med and c.bbox.width <= 0.62 * body_h_med
        if not (is_connector or is_small_ornament):
            continue
        nearest = float("inf")
        for other in live_all:
            if other.component_id == c.component_id or other.component_id in non_text_ids:
                continue
            dx = float(max(0, c.bbox.x_min - other.bbox.x_max, other.bbox.x_min - c.bbox.x_max))
            dy = float(max(0, c.bbox.y_min - other.bbox.y_max, other.bbox.y_min - c.bbox.y_max))
            d = float(np.hypot(dx, dy))
            if d < nearest:
                nearest = d
        if nearest >= min_iso_dist:
            non_text_ids.add(c.component_id)
            reg = _make_region(
                region_id=next_region_id_fn("region"),
                page_index=page_index,
                region_class=RegionClass.SEPARATOR,
                stream=StreamKind.NON_TEXT,
                direction=direction,
                working_bbox=c.bbox,
                transform=transform,
                body_components=[c],
                confidence=0.88,
                requires_manual_review=False,
            )
            extra_drafts.append(RegionDraft(region=reg, body_components=(), diacritic_components=()))

    kept_bodies = [c for c in bodies if c.component_id not in non_text_ids]
    kept_diacs = [c for c in diacritics if c.component_id not in non_text_ids]
    return kept_bodies, kept_diacs, extra_drafts


def _count_horizontal_line_bands(
    comps: Sequence[ConnectedComponent],
    label_map: np.ndarray,
    page_shape: tuple[int, int],
) -> int:
    """Count distinct horizontal ink bands occupied by ``comps``."""
    if not comps:
        return 0
    mask = build_component_mask(page_shape, comps, label_map=label_map)
    h_proj = compute_horizontal_projection(mask)
    bands = extract_active_bands_1d(h_proj.astype(np.float64), min_value=1.0, merge_gap=2)
    return len(bands)


def _find_emblem_vs_multiline_cut(
    bodies: Sequence[ConnectedComponent],
    label_map: np.ndarray,
    page_shape: tuple[int, int],
    local_h: float,
) -> int | None:
    """Split a tall side emblem/logo from adjacent multi-line text across a narrower valley."""
    if len(bodies) < 5:
        return None
    min_valley = max(14, int(round(0.28 * local_h)))
    cuts = _find_valid_column_gutters(bodies, label_map, page_shape, min_valley)
    for xc in cuts:
        left_b = [c for c in bodies if c.centroid_x < xc]
        right_b = [c for c in bodies if c.centroid_x >= xc]
        if not left_b or not right_b:
            continue
        for emblem_side, text_side in ((left_b, right_b), (right_b, left_b)):
            if not (1 <= len(emblem_side) <= 6) or len(text_side) < 4:
                continue
            med_text_h = max(8.0, float(np.median([c.bbox.height for c in text_side])))
            emblem_span_h = max(c.bbox.y_max for c in emblem_side) - min(c.bbox.y_min for c in emblem_side)
            max_emblem_comp_h = max(c.bbox.height for c in emblem_side)
            if emblem_span_h >= 1.8 * med_text_h and max_emblem_comp_h >= 1.5 * med_text_h:
                if _count_horizontal_line_bands(text_side, label_map, page_shape) >= 2:
                    return xc
    return None


def _recursive_xy_split_strip(
    bodies: list[ConnectedComponent],
    diacritics: list[ConnectedComponent],
    label_map: np.ndarray,
    page_shape: tuple[int, int],
    depth: int = 0,
) -> list[tuple[list[ConnectedComponent], list[ConnectedComponent]]]:
    """Recursively split heterogeneous multi-block strips using local scale gutters & valleys."""
    if depth >= 3 or len(bodies) < 4:
        return [(bodies, diacritics)]

    weights = [float(np.sqrt(float(c.area))) for c in bodies]
    total_w = sum(weights)
    if total_w > 0.0:
        paired = sorted(zip([float(c.bbox.height) for c in bodies], weights), key=lambda p: p[0])
        cum = 0.0
        local_h = paired[-1][0]
        for v, w in paired:
            cum += w
            if cum >= 0.5 * total_w:
                local_h = v
                break
    else:
        local_h = float(np.median([c.bbox.height for c in bodies]))
    local_h = max(8.0, local_h)

    # Try vertical gutter split first when horizontal clusters sit far apart (> 1.85 * local_h)
    local_gutter = max(22, int(round(1.85 * local_h)))
    x_cuts = _find_valid_column_gutters(bodies, label_map, page_shape, local_gutter)
    if x_cuts:
        strips = [(sb, sd) for sb, sd in _partition_by_x_cuts(bodies, diacritics, x_cuts) if sb]
        if len(strips) >= 2:
            out: list[tuple[list[ConnectedComponent], list[ConnectedComponent]]] = []
            for sb, sd in strips:
                out.extend(_recursive_xy_split_strip(sb, sd, label_map, page_shape, depth + 1))
            return out

    # Try narrower vertical valley separating a tall emblem/logo from adjacent multi-line text
    emblem_cut = _find_emblem_vs_multiline_cut(bodies, label_map, page_shape, local_h)
    if emblem_cut is not None:
        strips = [(sb, sd) for sb, sd in _partition_by_x_cuts(bodies, diacritics, [emblem_cut]) if sb]
        if len(strips) >= 2:
            out_e: list[tuple[list[ConnectedComponent], list[ConnectedComponent]]] = []
            for sb, sd in strips:
                out_e.extend(_recursive_xy_split_strip(sb, sd, label_map, page_shape, depth + 1))
            return out_e

    # Otherwise try clean horizontal valley split (>= 1.45 * local_h) if it unlocks column gutters
    body_mask = build_component_mask(page_shape, bodies, label_map=label_map)
    h_proj = compute_horizontal_projection(body_mask)
    active_y = extract_active_bands_1d(h_proj.astype(np.float64), min_value=1.0, merge_gap=1)
    y_valleys = extract_valleys_1d(active_y, min_valley_width=max(12, int(round(1.45 * local_h))))
    for vy0, vy1 in y_valleys:
        y_cut = (vy0 + vy1) // 2
        tb = [c for c in bodies if c.centroid_y < y_cut]
        bb = [c for c in bodies if c.centroid_y >= y_cut]
        if tb and bb and (
            _find_valid_column_gutters(tb, label_map, page_shape, local_gutter)
            or _find_valid_column_gutters(bb, label_map, page_shape, local_gutter)
        ):
            y_buckets = _partition_by_y_cuts(bodies, diacritics, [y_cut])
            out_y: list[tuple[list[ConnectedComponent], list[ConnectedComponent]]] = []
            for yb, yd in y_buckets:
                if yb:
                    out_y.extend(_recursive_xy_split_strip(yb, yd, label_map, page_shape, depth + 1))
            return out_y

    return [(bodies, diacritics)]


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

    all_sep_boxes = tuple(c.bbox for c in separators + tables)

    # 1. Non-text regions first (TABLE with interior cell extraction, IMAGE with pixel overlap, SEPARATOR)
    for tbl in tables:
        enclosed_bodies = [c for c in bodies if c.component_id not in absorbed_ids and _centroid_inside(c, tbl.bbox)]
        enclosed_diacs = [c for c in diacritics if c.component_id not in absorbed_ids and _centroid_inside(c, tbl.bbox)]
        for c in enclosed_bodies + enclosed_diacs:
            absorbed_ids.add(c.component_id)
        tbl_id = next_region_id("region")
        reg = _make_region(
            region_id=tbl_id,
            page_index=page_index,
            region_class=RegionClass.TABLE,
            stream=StreamKind.NON_TEXT,
            direction=config.reading_direction,
            working_bbox=tbl.bbox,
            transform=transform,
            body_components=[tbl],
            diacritic_components=(),
            confidence=0.82,
            requires_manual_review=True,
            warnings=("table_structure_detected_manual_review",),
        )
        drafts.append(RegionDraft(region=reg, body_components=(), diacritic_components=()))
        warnings.append("table_structure_detected_manual_review")

        if enclosed_bodies:
            cells = _extract_table_cells(
                tbl,
                enclosed_bodies,
                enclosed_diacs,
                label_map,
                body_h_med,
                config.reading_direction,
                working_frame,
            )
            for cell_clip, cell_bodies, cell_diacs in cells:
                c_box = _union_component_bboxes(cell_bodies + cell_diacs, working_frame)
                cell_reg = _make_region(
                    region_id=next_region_id("region"),
                    page_index=page_index,
                    region_class=RegionClass.MAIN_TEXT_BLOCK,
                    stream=StreamKind.PRIMARY,
                    direction=config.reading_direction,
                    working_bbox=c_box,
                    transform=transform,
                    body_components=cell_bodies,
                    diacritic_components=cell_diacs,
                    parent_region_id=tbl_id,
                    confidence=0.90,
                    requires_manual_review=False,
                )
                drafts.append(
                    RegionDraft(
                        region=cell_reg,
                        body_components=tuple(cell_bodies),
                        diacritic_components=tuple(cell_diacs),
                        clip_bbox=cell_clip,
                        separator_bboxes=all_sep_boxes,
                    )
                )

    for img_comp in images:
        if img_comp.component_id in absorbed_ids:
            continue
        absorbed_bodies = [
            c
            for c in bodies
            if c.component_id not in absorbed_ids
            and _centroid_inside(c, img_comp.bbox)
            and _touches_component_pixels(c, img_comp, label_map, body_h_med)
        ]
        absorbed_diacs = [
            c
            for c in diacritics
            if c.component_id not in absorbed_ids
            and _centroid_inside(c, img_comp.bbox)
            and _touches_component_pixels(c, img_comp, label_map, body_h_med)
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

    fg_bool = label_map > 0
    rem_bodies, rem_diacs, graphic_drafts = _filter_graphic_clusters_and_connectors(
        rem_bodies,
        rem_diacs,
        fg_bool,
        body_h_med,
        page_shape,
        config.reading_direction,
        page_index,
        transform,
        next_region_id,
    )
    drafts.extend(graphic_drafts)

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

        zone_h_med = float(np.median([c.bbox.height for c in z_bodies]))
        zone_min_gutter = max(min_gutter, int(round(0.95 * zone_h_med)))
        x_cuts = _find_valid_column_gutters(z_bodies, label_map, page_shape, zone_min_gutter)
        strips = _partition_by_x_cuts(z_bodies, z_diacs, x_cuts)
        non_empty_strips = [(sb, sd) for sb, sd in strips if sb]
        if not non_empty_strips:
            continue

        # Identify strip bounding boxes for column vs marginalia classification
        strip_boxes = [_union_component_bboxes(sb + sd, working_frame) for sb, sd in non_empty_strips]
        widest_idx = int(np.argmax([b.width * b.height for b in strip_boxes]))
        widest_box = strip_boxes[widest_idx]

        # Classify outer narrow/short side notes as MARGINALIA (excluding top-page header metadata)
        zone_box = _union_component_bboxes(z_bodies, working_frame)
        is_top_header_zone = zone_idx == 0 and zone_box.y_max <= 0.24 * page_h
        is_marginalia_strip: list[bool] = [False] * len(non_empty_strips)
        if len(non_empty_strips) >= 2 and not is_top_header_zone:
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
        has_separator_above = any(sep.centroid_y < zone_box.y_min for sep in h_separators)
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
                sub_strips = [(sb, sd)]
            elif is_footnote_zone and len(sb) >= 3:
                reg_cls = RegionClass.FOOTNOTE
                stream = StreamKind.FOOTNOTE
                manual = False
                reg_warns = ()
                conf = 0.90
                sub_strips = _recursive_xy_split_strip(sb, sd, label_map, page_shape) if len(sb) >= 4 else [(sb, sd)]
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
                sub_strips = [(sb, sd)]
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
                sub_strips = _recursive_xy_split_strip(sb, sd, label_map, page_shape) if len(sb) >= 4 else [(sb, sd)]
            elif primary_strip_count >= 2:
                reg_cls = RegionClass.COLUMN
                stream = StreamKind.PRIMARY
                manual = False
                reg_warns = ()
                conf = 0.94
                sub_strips = _recursive_xy_split_strip(sb, sd, label_map, page_shape) if len(sb) >= 4 else [(sb, sd)]
            else:
                reg_cls = RegionClass.MAIN_TEXT_BLOCK
                stream = StreamKind.PRIMARY
                manual = False
                reg_warns = ()
                conf = 0.94
                sub_strips = _recursive_xy_split_strip(sb, sd, label_map, page_shape) if len(sb) >= 4 else [(sb, sd)]

            for sub_b, sub_d in sub_strips:
                sub_box = _union_component_bboxes(sub_b + sub_d, working_frame)
                eff_cls = reg_cls
                eff_stream = stream
                eff_manual = manual
                eff_warns = reg_warns
                eff_conf = conf
                emit_b: tuple[ConnectedComponent, ...] = tuple(sub_b)
                emit_d: tuple[ConnectedComponent, ...] = tuple(sub_d)

                if eff_stream != StreamKind.NON_TEXT:
                    total_sub_area = sum(c.area for c in sub_b + sub_d)
                    if (
                        len(sub_b) <= 2
                        and sub_box.height < 0.55 * body_h_med
                        and sub_box.width < 0.85 * body_h_med
                        and total_sub_area <= 0.45 * body_h_med * body_h_med
                    ):
                        eff_cls = RegionClass.SEPARATOR
                        eff_stream = StreamKind.NON_TEXT
                        eff_manual = False
                        eff_warns = ()
                        eff_conf = 0.88
                        emit_b = ()
                        emit_d = ()
                    elif (
                        len(sub_strips) >= 2
                        and len(sub_b) <= 5
                        and max(c.bbox.height for c in sub_b) >= 2.2 * body_h_med
                        and _count_horizontal_line_bands(sub_b, label_map, page_shape) <= 1
                        and any(
                            other_b is not sub_b
                            and len(other_b) >= 4
                            and _count_horizontal_line_bands(other_b, label_map, page_shape) >= 2
                            for other_b, _ in sub_strips
                        )
                    ):
                        eff_cls = RegionClass.IMAGE
                        eff_stream = StreamKind.NON_TEXT
                        eff_manual = False
                        eff_warns = ("non_text_image_region_detected",)
                        eff_conf = 0.88
                        emit_b = ()
                        emit_d = ()

                reg = _make_region(
                    region_id=next_region_id("region"),
                    page_index=page_index,
                    region_class=eff_cls,
                    stream=eff_stream,
                    direction=config.reading_direction,
                    working_bbox=sub_box,
                    transform=transform,
                    body_components=sub_b,
                    diacritic_components=sub_d,
                    confidence=eff_conf,
                    requires_manual_review=eff_manual,
                    warnings=eff_warns,
                )
                drafts.append(
                    RegionDraft(
                        region=reg,
                        body_components=emit_b,
                        diacritic_components=emit_d,
                        separator_bboxes=all_sep_boxes if emit_b else (),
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
