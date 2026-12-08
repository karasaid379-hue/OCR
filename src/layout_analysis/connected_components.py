"""From-scratch connected-component labeling, shape statistics, and diacritic-safe role filtering."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from src.layout_analysis.exceptions import InvalidLayoutConfigError, InvalidLayoutInputError
from src.layout_analysis.models import (
    BoundingBox,
    ComponentRole,
    ComponentSummary,
    ConnectedComponent,
    CoordinateFrame,
    LayoutConfig,
)


def _coerce_foreground_mask(fg_mask: np.ndarray) -> np.ndarray:
    """Validate and coerce a 2D foreground mask into a contiguous boolean array."""
    if not isinstance(fg_mask, np.ndarray):
        raise InvalidLayoutInputError(
            f"fg_mask must be a numpy.ndarray; got {type(fg_mask).__name__}."
        )
    if fg_mask.ndim != 2:
        raise InvalidLayoutInputError(
            f"fg_mask must be 2D; got ndim={fg_mask.ndim} (shape={fg_mask.shape})."
        )
    if fg_mask.shape[0] <= 0 or fg_mask.shape[1] <= 0:
        raise InvalidLayoutInputError(f"fg_mask dimensions must be positive; got {fg_mask.shape}.")
    if fg_mask.dtype == np.bool_:
        return fg_mask
    return fg_mask != 0


def extract_connected_components(
    fg_mask: np.ndarray,
    *,
    connectivity: Literal[4, 8] = 8,
    coordinate_frame: CoordinateFrame = CoordinateFrame.ORIGINAL_PAGE,
) -> tuple[np.ndarray, tuple[ConnectedComponent, ...]]:
    """Label 4- or 8-connected foreground components from scratch via row runs and Union-Find.

    Returns ``(label_map, components)`` where ``label_map`` is an ``int32`` array of shape
    ``(H, W)`` containing ``0`` for background and deterministic ``1..K`` IDs in raster order.
    """
    if isinstance(connectivity, bool) or connectivity not in (4, 8):
        raise InvalidLayoutConfigError(
            f"connectivity must be 4 or 8; got {connectivity!r}."
        )
    if not isinstance(coordinate_frame, CoordinateFrame):
        raise InvalidLayoutConfigError(
            f"coordinate_frame must be CoordinateFrame; got {coordinate_frame!r}."
        )

    fg_bool = _coerce_foreground_mask(fg_mask)
    height, width = fg_bool.shape
    label_map = np.zeros((height, width), dtype=np.int32)

    if not bool(np.any(fg_bool)):
        return label_map, ()

    # Extract all foreground horizontal runs across rows in a single vectorized NumPy pass.
    padded = np.pad(fg_bool, ((0, 0), (1, 1)), mode="constant", constant_values=False)
    transitions = padded[:, 1:] != padded[:, :-1]
    t_rows, t_cols = np.nonzero(transitions)

    starts_rows = t_rows[0::2]
    starts_x = t_cols[0::2]
    ends_x = t_cols[1::2]
    num_runs = int(starts_rows.size)
    if num_runs == 0:  # pragma: no cover
        return label_map, ()

    rows_list = starts_rows.tolist()
    x0_list = starts_x.tolist()
    x1_list = ends_x.tolist()

    # Group run indices by row for two-pointer overlap unioning.
    row_runs: list[list[int]] = [[] for _ in range(height)]
    for run_id, r in enumerate(rows_list):
        row_runs[r].append(run_id)

    parent = list(range(num_runs))
    rank = [0] * num_runs

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1

    diag_slack = 1 if connectivity == 8 else 0
    for y in range(1, height):
        prev_ids = row_runs[y - 1]
        curr_ids = row_runs[y]
        if not prev_ids or not curr_ids:
            continue

        i = 0
        j = 0
        len_prev = len(prev_ids)
        len_curr = len(curr_ids)
        while i < len_prev and j < len_curr:
            ra = prev_ids[i]
            rb = curr_ids[j]
            a0 = x0_list[ra]
            a1 = x1_list[ra]
            b0 = x0_list[rb]
            b1 = x1_list[rb]

            # Half-open intervals [a0, a1) and [b0, b1):
            # 4-connected iff a0 < b1 and b0 < a1
            # 8-connected iff a0 <= b1 and b0 <= a1
            if (a0 < b1 + diag_slack) and (b0 < a1 + diag_slack):
                union(ra, rb)

            if a1 < b1:
                i += 1
            elif b1 < a1:
                j += 1
            else:
                i += 1

    # Assign deterministic 1..K component IDs ordered by first raster appearance.
    root_to_comp: dict[int, int] = {}
    run_comp_ids = [0] * num_runs
    comp_data: list[list[float | int]] = []
    # Each entry: [x_min, y_min, x_max, y_max, area, sum_x, sum_y]

    for run_id in range(num_runs):
        root = find(run_id)
        cid = root_to_comp.get(root)
        r = rows_list[run_id]
        x0 = x0_list[run_id]
        x1 = x1_list[run_id]
        run_len = x1 - x0
        # Sum of integer x coordinates in [x0, x1) = run_len * (x0 + x1 - 1) / 2.
        sx = 0.5 * float(run_len) * float(x0 + x1 - 1)
        sy = float(r) * float(run_len)

        if cid is None:
            cid = len(comp_data) + 1
            root_to_comp[root] = cid
            comp_data.append([x0, r, x1, r + 1, run_len, sx, sy])
        else:
            rec = comp_data[cid - 1]
            if x0 < int(rec[0]):
                rec[0] = x0
            if r < int(rec[1]):
                rec[1] = r
            if x1 > int(rec[2]):
                rec[2] = x1
            if r + 1 > int(rec[3]):
                rec[3] = r + 1
            rec[4] = int(rec[4]) + run_len
            rec[5] = float(rec[5]) + sx
            rec[6] = float(rec[6]) + sy

        run_comp_ids[run_id] = cid
        label_map[r, x0:x1] = cid

    components: list[ConnectedComponent] = []
    for cid, rec in enumerate(comp_data, start=1):
        x0 = int(rec[0])
        y0 = int(rec[1])
        x1 = int(rec[2])
        y1 = int(rec[3])
        area = int(rec[4])
        sum_x = float(rec[5])
        sum_y = float(rec[6])

        bbox = BoundingBox(
            x_min=x0,
            y_min=y0,
            x_max=x1,
            y_max=y1,
            coordinate_frame=coordinate_frame,
        )
        cx = sum_x / float(area)
        cy = sum_y / float(area)
        aspect = float(bbox.width) / float(bbox.height)
        fill = float(area) / float(bbox.area)

        components.append(
            ConnectedComponent(
                component_id=cid,
                bbox=bbox,
                area=area,
                centroid_x=cx,
                centroid_y=cy,
                aspect_ratio=aspect,
                fill_ratio=fill,
                role=ComponentRole.TEXT_BODY,
                nearest_body_distance_px=None,
            )
        )

    return label_map, tuple(components)


def _bbox_gap(a: BoundingBox, b: BoundingBox) -> tuple[float, float, float]:
    """Return ``(dx_gap, dy_gap, euclidean_gap)`` between two bounding boxes (0 if overlapping)."""
    dx = float(max(0, a.x_min - b.x_max, b.x_min - a.x_max))
    dy = float(max(0, a.y_min - b.y_max, b.y_min - a.y_max))
    return dx, dy, math.hypot(dx, dy)


def _is_border_artifact(comp: ConnectedComponent, page_h: int, page_w: int) -> bool:
    """Detect edge scan-border lines and hollow ornamental outer frames."""
    b = comp.bbox
    touches_edge = (
        b.x_min <= 2
        or b.y_min <= 2
        or b.x_max >= page_w - 2
        or b.y_max >= page_h - 2
    )
    if touches_edge:
        if b.height >= 0.80 * page_h and b.width <= 10:
            return True
        if b.width >= 0.80 * page_w and b.height <= 10:
            return True
    # Hollow decorative frame enclosing most of the page
    if b.width >= 0.75 * page_w and b.height >= 0.75 * page_h and comp.fill_ratio < 0.12:
        return True
    return False


def _count_contiguous_true_runs(mask_1d: np.ndarray) -> int:
    """Count distinct contiguous True bands in a 1D boolean mask."""
    if mask_1d.size == 0:
        return 0
    transitions = int(np.count_nonzero(mask_1d[1:] & ~mask_1d[:-1]))
    return transitions + (1 if bool(mask_1d[0]) else 0)


def _weighted_median(values: list[float], weights: list[float]) -> float:
    """Compute the area-weighted median so small dots/harakat do not skew glyph scale."""
    total_w = sum(weights)
    if total_w <= 0.0:
        return float(np.median(values))
    paired = sorted(zip(values, weights), key=lambda pair: pair[0])
    half_w = 0.5 * total_w
    cum = 0.0
    for val, w in paired:
        cum += w
        if cum >= half_w:
            return float(val)
    return float(paired[-1][0])


def _classify_large_component(
    comp: ConnectedComponent,
    fg_mask: np.ndarray,
    body_h_med: float,
    body_w_med: float,
) -> ComponentRole | None:
    """Distinguish TABLE_GRID and IMAGE components from normal calligraphy/text clusters."""
    b = comp.bbox
    min_w = max(48.0, 4.2 * body_h_med)
    min_h = max(36.0, 3.2 * body_h_med)
    if b.width < min_w or b.height < min_h:
        return None

    sub = fg_mask[b.y_min : b.y_max, b.x_min : b.x_max]
    row_sums = np.sum(sub, axis=1)
    col_sums = np.sum(sub, axis=0)
    h_rule_bands = _count_contiguous_true_runs(row_sums >= 0.65 * b.width)
    v_rule_bands = _count_contiguous_true_runs(col_sums >= 0.65 * b.height)

    if comp.fill_ratio <= 0.42 and h_rule_bands >= 2 and v_rule_bands >= 2:
        return ComponentRole.TABLE_GRID

    if comp.fill_ratio > 0.30 or comp.area >= int(round(14.0 * body_h_med * body_w_med)):
        return ComponentRole.IMAGE

    return None


def classify_components(
    components: tuple[ConnectedComponent, ...],
    fg_mask: np.ndarray,
    page_shape: tuple[int, int],
    config: LayoutConfig,
) -> tuple[tuple[ConnectedComponent, ...], ComponentSummary]:
    """Conservatively classify components without discarding diacritics/dots as noise."""
    page_h, page_w = page_shape
    if not components:
        empty_summary = ComponentSummary(
            total_components=0,
            role_counts={role.value: 0 for role in ComponentRole},
            median_body_height_px=0.0,
            median_body_width_px=0.0,
            connectivity=config.connectivity,
        )
        return (), empty_summary

    assigned_roles: dict[int, ComponentRole] = {}
    body_dists: dict[int, float | None] = {}

    # Stage 1: Border artifacts
    remaining: list[ConnectedComponent] = []
    for comp in components:
        if _is_border_artifact(comp, page_h, page_w):
            assigned_roles[comp.component_id] = ComponentRole.BORDER_ARTIFACT
        else:
            remaining.append(comp)

    # Stage 2: Estimate typical body glyph scale robustly (area-weighted to resist dense dots/harakat)
    max_text_comp_area = max(1.0, 0.04 * float(page_h * page_w))
    scale_candidates = [
        c
        for c in remaining
        if c.area >= config.min_body_area_px
        and c.area < max_text_comp_area
        and config.min_body_dim_px <= c.bbox.height <= max(16.0, 0.20 * page_h)
        and c.aspect_ratio < 10.0
    ]
    if scale_candidates:
        weights = [float(c.area) for c in scale_candidates]
        body_h_med = _weighted_median([float(c.bbox.height) for c in scale_candidates], weights)
        body_w_med = _weighted_median([float(c.bbox.width) for c in scale_candidates], weights)
    else:
        body_h_med = 14.0
        body_w_med = 12.0

    # Stage 3: Separators, tables, and images
    text_or_small: list[ConnectedComponent] = []
    for comp in remaining:
        b = comp.bbox
        is_h_sep = (
            b.width >= max(48.0, 5.5 * body_h_med)
            and b.height <= max(4.0, 0.35 * body_h_med)
            and comp.aspect_ratio >= 12.0
        )
        is_v_sep = (
            b.height >= max(60.0, 6.0 * body_h_med)
            and b.width <= max(4.0, 0.35 * body_h_med)
            and comp.aspect_ratio <= (1.0 / 12.0)
        )
        if is_h_sep or is_v_sep:
            assigned_roles[comp.component_id] = ComponentRole.SEPARATOR
            continue

        large_role = _classify_large_component(comp, fg_mask, body_h_med, body_w_med)
        if large_role is not None:
            assigned_roles[comp.component_id] = large_role
            continue

        text_or_small.append(comp)

    # Stage 4: Split remaining components into preliminary TEXT_BODY vs small candidates
    large_body_area_min = max(config.min_body_area_px + 6, int(round(1.1 * body_h_med)))
    prelim_bodies: list[ConnectedComponent] = []
    anchor_bodies: list[ConnectedComponent] = []
    small_candidates: list[ConnectedComponent] = []
    for comp in text_or_small:
        is_tiny_mark_shape = (
            body_h_med >= 10.0
            and comp.area <= large_body_area_min
            and comp.bbox.height <= max(3, int(round(0.35 * body_h_med)))
        )
        if (
            not is_tiny_mark_shape
            and comp.area >= config.min_body_area_px
            and max(comp.bbox.width, comp.bbox.height) >= config.min_body_dim_px
        ):
            prelim_bodies.append(comp)
            assigned_roles[comp.component_id] = ComponentRole.TEXT_BODY
            if comp.area > large_body_area_min or comp.bbox.height >= 0.5 * body_h_med:
                anchor_bodies.append(comp)
        else:
            small_candidates.append(comp)

    if not anchor_bodies:
        anchor_bodies = prelim_bodies

    # Stage 5: Protect diacritics/dots near any TEXT_BODY component
    max_x_gap = max(float(config.diacritic_max_x_gap_px), config.diacritic_x_gap_body_scale * body_h_med)
    max_y_gap = max(float(config.diacritic_max_y_gap_px), config.diacritic_y_gap_body_scale * body_h_med)

    for small in small_candidates:
        nearest_dist: float | None = None
        is_near_body = False
        for body in anchor_bodies:
            dx, dy, dist = _bbox_gap(small.bbox, body.bbox)
            if nearest_dist is None or dist < nearest_dist:
                nearest_dist = dist
            if dx <= max_x_gap and dy <= max_y_gap:
                is_near_body = True
        body_dists[small.component_id] = nearest_dist
        if is_near_body:
            assigned_roles[small.component_id] = ComponentRole.DIACRITIC_OR_DOT
        elif small.area <= config.max_noise_speck_area_px:
            assigned_roles[small.component_id] = ComponentRole.NOISE_SPECK
        else:
            # Conservative retention: never drop non-trivial isolated punctuation/symbols
            assigned_roles[small.component_id] = ComponentRole.TEXT_BODY

    classified = tuple(
        comp.with_role(
            assigned_roles[comp.component_id],
            nearest_body_distance_px=body_dists.get(comp.component_id),
        )
        for comp in components
    )

    role_counts = {role.value: 0 for role in ComponentRole}
    for comp in classified:
        role_counts[comp.role.value] += 1

    summary = ComponentSummary(
        total_components=len(classified),
        role_counts=role_counts,
        median_body_height_px=body_h_med,
        median_body_width_px=body_w_med,
        connectivity=config.connectivity,
    )
    return classified, summary
