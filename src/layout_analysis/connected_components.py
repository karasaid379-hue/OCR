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
    """Detect edge scan-border lines, decorative edge bars, and hollow outer page frames."""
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
    touches_outer = (
        b.x_min <= 3
        or b.y_min <= 3
        or b.x_max >= page_w - 3
        or b.y_max >= page_h - 3
    )
    if touches_outer:
        if (
            (b.y_min <= 4 or b.y_max >= page_h - 4)
            and comp.aspect_ratio >= 10.0
            and b.width >= 0.22 * page_w
            and b.height <= max(96, int(round(0.03 * page_h)))
        ):
            return True
        if (
            (b.x_min <= 4 or b.x_max >= page_w - 4)
            and comp.aspect_ratio <= 0.10
            and b.height >= 0.18 * page_h
            and b.width <= max(96, int(round(0.03 * page_w)))
        ):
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


def _is_inline_display_glyph(
    comp: ConnectedComponent,
    candidates: list[ConnectedComponent],
    page_h: int,
) -> bool:
    """Protect giant display headline letters (e.g. ``A``, ``M`` in 240px titles) from IMAGE classification."""
    b = comp.bbox
    if b.height > max(280, int(round(0.18 * page_h))) or not (0.15 <= comp.aspect_ratio <= 2.5):
        return False

    h = float(b.height)
    max_dx = max(12.0, 1.8 * h)
    chain: list[ConnectedComponent] = [comp]
    visited = {comp.component_id}
    queue = [comp]
    while queue and len(chain) < 4:
        cur = queue.pop(0)
        for p in candidates:
            if p.component_id in visited:
                continue
            if not (0.55 * h <= p.bbox.height <= 1.55 * h) or not (0.12 <= p.aspect_ratio <= 3.0):
                continue
            v_ov = min(cur.bbox.y_max, p.bbox.y_max) - max(cur.bbox.y_min, p.bbox.y_min)
            if v_ov < 0.50 * min(cur.bbox.height, p.bbox.height):
                continue
            dx = max(0, cur.bbox.x_min - p.bbox.x_max, p.bbox.x_min - cur.bbox.x_max)
            if dx <= max_dx:
                visited.add(p.component_id)
                chain.append(p)
                queue.append(p)
    return len(chain) >= 3


def _estimate_body_scale(
    remaining: list[ConnectedComponent],
    page_h: int,
    page_w: int,
    config: LayoutConfig,
) -> tuple[float, float]:
    """Estimate typical body glyph height and width robustly across mixed banner/body scales.

    Uses linear ``sqrt(area)`` weights instead of quadratic ``area`` so a small set of giant
    display headline characters does not overwhelm normal body text or small footers.
    """
    max_text_comp_area = max(1.0, 0.025 * float(page_h * page_w))
    scale_candidates = [
        c
        for c in remaining
        if c.area >= config.min_body_area_px
        and c.area < max_text_comp_area
        and config.min_body_dim_px <= c.bbox.height <= max(16.0, 0.14 * page_h)
        and 0.12 <= c.aspect_ratio <= 8.5
    ]
    if not scale_candidates:
        max_fallback_area = max(1.0, 0.04 * float(page_h * page_w))
        scale_candidates = [
            c
            for c in remaining
            if c.area >= config.min_body_area_px
            and c.area < max_fallback_area
            and config.min_body_dim_px <= c.bbox.height <= max(16.0, 0.20 * page_h)
            and c.aspect_ratio < 10.0
        ]
    if not scale_candidates:
        return 14.0, 12.0

    weights = [math.sqrt(float(c.area)) for c in scale_candidates]
    body_h_med = _weighted_median([float(c.bbox.height) for c in scale_candidates], weights)
    body_w_med = _weighted_median([float(c.bbox.width) for c in scale_candidates], weights)

    if len(scale_candidates) >= 20:
        unweighted_med = float(np.median([c.bbox.height for c in scale_candidates]))
        if unweighted_med >= 10.0 and body_h_med > 2.1 * unweighted_med:
            trimmed = [c for c in scale_candidates if c.bbox.height <= 2.4 * unweighted_med]
            if trimmed:
                t_weights = [math.sqrt(float(c.area)) for c in trimmed]
                body_h_med = _weighted_median([float(c.bbox.height) for c in trimmed], t_weights)
                body_w_med = _weighted_median([float(c.bbox.width) for c in trimmed], t_weights)

    return body_h_med, body_w_med


def _detect_dashed_rules(
    text_or_small: list[ConnectedComponent],
    body_h_med: float,
) -> set[int]:
    """Identify collinear horizontal and vertical dashed box borders/rules as ``SEPARATOR``."""
    if len(text_or_small) < 5:
        return set()

    sep_ids: set[int] = set()
    by_id = {c.component_id: c for c in text_or_small}

    # 1. Horizontal dashed rules (e.g. `╭ - - - - - - ╮`)
    max_dash_h = max(8, int(round(0.45 * body_h_med)))
    max_dash_w = max(24, int(round(4.5 * body_h_med)))
    min_chain_span_h = max(90, int(round(4.8 * body_h_med)))
    max_gap_x = max(28, int(round(1.6 * body_h_med)))
    y_tol = max(3.5, 0.16 * body_h_med)

    h_cands = [
        c
        for c in text_or_small
        if c.bbox.height <= max_dash_h
        and max(5, int(round(1.5 * c.bbox.height))) <= c.bbox.width <= max_dash_w
        and c.fill_ratio >= 0.25
    ]
    h_cands.sort(key=lambda c: (c.centroid_y, c.bbox.x_min))

    h_groups: list[list[ConnectedComponent]] = []
    for c in h_cands:
        placed = False
        for grp in h_groups:
            mean_y = sum(item.centroid_y for item in grp) / float(len(grp))
            if abs(c.centroid_y - mean_y) <= y_tol:
                grp.append(c)
                placed = True
                break
        if not placed:
            h_groups.append([c])

    for grp in h_groups:
        if len(grp) < 6:
            continue
        grp.sort(key=lambda c: c.bbox.x_min)
        chains: list[list[ConnectedComponent]] = [[grp[0]]]
        for nxt in grp[1:]:
            prev = chains[-1][-1]
            dx = nxt.bbox.x_min - prev.bbox.x_max
            if -2 <= dx <= max_gap_x:
                chains[-1].append(nxt)
            else:
                chains.append([nxt])

        for chain in chains:
            if len(chain) < 6:
                continue
            cx0 = min(c.bbox.x_min for c in chain)
            cx1 = max(c.bbox.x_max for c in chain)
            cy0 = min(c.bbox.y_min for c in chain)
            cy1 = max(c.bbox.y_max for c in chain)
            if (cx1 - cx0) < min_chain_span_h:
                continue
            ys_c = [c.centroid_y for c in chain]
            if (max(ys_c) - min(ys_c)) > max(3.5, 0.16 * body_h_med):
                continue
            ws = [float(c.bbox.width) for c in chain]
            hs = [float(c.bbox.height) for c in chain]
            gaps = [float(max(1, chain[i + 1].bbox.x_min - chain[i].bbox.x_max)) for i in range(len(chain) - 1)]
            if (
                np.percentile(ws, 90) > 1.85 * max(1.0, float(np.percentile(ws, 10)))
                or np.percentile(hs, 90) > 2.0 * max(1.0, float(np.percentile(hs, 10)))
                or np.percentile(gaps, 90) > 2.0 * max(1.0, float(np.percentile(gaps, 10)))
            ):
                continue
            chain_ids = {c.component_id for c in chain}
            intersecting_tall = sum(
                1
                for c in text_or_small
                if c.component_id not in chain_ids
                and c.bbox.height >= 0.75 * body_h_med
                and cx0 <= c.centroid_x <= cx1
                and min(c.bbox.y_max, cy1) - max(c.bbox.y_min, cy0) > 0
            )
            if intersecting_tall >= 3:
                continue
            sep_ids.update(chain_ids)

            # Attach immediate rounded box corner ticks (`╭`, `╮`, `╰`, `╯`) flanking the chain ends
            med_area = float(np.median([c.area for c in chain]))
            corner_pad_x = max(16, int(round(0.9 * body_h_med)))
            corner_pad_y = max(14, int(round(0.75 * body_h_med)))
            corner_max_h = max(18, int(round(0.85 * body_h_med)))
            for end_comp in (chain[0], chain[-1]):
                for cand in text_or_small:
                    if cand.component_id in sep_ids:
                        continue
                    dx, dy, _ = _bbox_gap(cand.bbox, end_comp.bbox)
                    if (
                        dx <= corner_pad_x
                        and dy <= corner_pad_y
                        and cand.area <= 3.0 * med_area
                        and cand.bbox.height <= corner_max_h
                        and cand.bbox.width <= max_dash_w
                        and (cand.bbox.x_max <= end_comp.bbox.x_min + 2 or cand.bbox.x_min >= end_comp.bbox.x_max - 2)
                    ):
                        sep_ids.add(cand.component_id)

    # 2. Vertical dashed rules (e.g. left/right dashed edges of flow boxes)
    min_chain_span_v = max(80, int(round(4.0 * body_h_med)))
    max_gap_y = max(28, int(round(1.6 * body_h_med)))
    x_tol = max(3.5, 0.16 * body_h_med)

    v_cands = [
        c
        for c in text_or_small
        if c.component_id not in sep_ids
        and c.bbox.width <= max_dash_h
        and max(5, int(round(1.5 * c.bbox.width))) <= c.bbox.height <= max_dash_w
        and c.fill_ratio >= 0.25
    ]
    v_cands.sort(key=lambda c: (c.centroid_x, c.bbox.y_min))

    v_groups: list[list[ConnectedComponent]] = []
    for c in v_cands:
        placed = False
        for grp in v_groups:
            mean_x = sum(item.centroid_x for item in grp) / float(len(grp))
            if abs(c.centroid_x - mean_x) <= x_tol:
                grp.append(c)
                placed = True
                break
        if not placed:
            v_groups.append([c])

    for grp in v_groups:
        if len(grp) < 5:
            continue
        grp.sort(key=lambda c: c.bbox.y_min)
        chains_v: list[list[ConnectedComponent]] = [[grp[0]]]
        for nxt in grp[1:]:
            prev = chains_v[-1][-1]
            dy = nxt.bbox.y_min - prev.bbox.y_max
            if -2 <= dy <= max_gap_y:
                chains_v[-1].append(nxt)
            else:
                chains_v.append([nxt])

        for chain in chains_v:
            if len(chain) < 5:
                continue
            vx0 = min(c.bbox.x_min for c in chain)
            vx1 = max(c.bbox.x_max for c in chain)
            vy0 = min(c.bbox.y_min for c in chain)
            vy1 = max(c.bbox.y_max for c in chain)
            if (vy1 - vy0) < min_chain_span_v:
                continue
            xs_c = [c.centroid_x for c in chain]
            if (max(xs_c) - min(xs_c)) > max(3.5, 0.16 * body_h_med):
                continue
            ws = [float(c.bbox.width) for c in chain]
            hs = [float(c.bbox.height) for c in chain]
            gaps = [float(max(1, chain[i + 1].bbox.y_min - chain[i].bbox.y_max)) for i in range(len(chain) - 1)]
            if (
                np.percentile(hs, 90) > 1.85 * max(1.0, float(np.percentile(hs, 10)))
                or np.percentile(ws, 90) > 2.0 * max(1.0, float(np.percentile(ws, 10)))
                or np.percentile(gaps, 90) > 2.0 * max(1.0, float(np.percentile(gaps, 10)))
            ):
                continue
            chain_ids = {c.component_id for c in chain}
            intersecting_wide = sum(
                1
                for c in text_or_small
                if c.component_id not in chain_ids
                and c.component_id not in sep_ids
                and c.bbox.width >= 0.75 * body_h_med
                and vy0 <= c.centroid_y <= vy1
                and min(c.bbox.x_max, vx1) - max(c.bbox.x_min, vx0) > 0
            )
            if intersecting_wide >= 3:
                continue
            sep_ids.update(chain_ids)

    return {cid for cid in sep_ids if cid in by_id}


def _reclassify_local_scale_diacritics(
    prelim_bodies: list[ConnectedComponent],
    assigned_roles: dict[int, ComponentRole],
    body_dists: dict[int, float | None],
) -> tuple[list[ConnectedComponent], list[ConnectedComponent]]:
    """Attach large-font/bold detached dots and umlauts (`İ`, `Ö`, `Ü`, `Ş`, `Ç`) back as diacritics."""
    if len(prelim_bodies) < 2:
        return prelim_bodies, []

    diac_ids: set[int] = set()
    min_dists: dict[int, float] = {}

    for d in prelim_bodies:
        if not (0.28 <= d.aspect_ratio <= 3.6) or d.fill_ratio < 0.25:
            continue
        best_stem_dist: float | None = None
        for s in prelim_bodies:
            if s.component_id == d.component_id:
                continue
            if s.bbox.height < max(16, int(round(1.85 * d.bbox.height))) or d.area > 0.42 * s.area:
                continue
            x_margin = 0.40 * float(s.bbox.width)
            if not ((s.bbox.x_min - x_margin) <= d.centroid_x <= (s.bbox.x_max + x_margin)):
                continue
            is_above = (
                0 <= (s.bbox.y_min - d.bbox.y_max) <= 0.55 * s.bbox.height
                and d.bbox.y_max <= s.bbox.y_min + 0.15 * s.bbox.height
            )
            is_below = 0 <= (d.bbox.y_min - s.bbox.y_max) <= 0.40 * s.bbox.height
            if not (is_above or is_below):
                continue
            _, dy, dist = _bbox_gap(d.bbox, s.bbox)
            if best_stem_dist is None or dist < best_stem_dist:
                best_stem_dist = dist

        if best_stem_dist is None:
            continue

        # Safeguard against reclassifying multi-character small words positioned near a big title:
        # collect same-scale horizontally connected peers on `d`'s vertical band via BFS.
        peer_gap_x = max(6.0, 1.8 * float(d.bbox.height))
        peer_cluster: list[ConnectedComponent] = [d]
        visited = {d.component_id}
        queue = [d]
        while queue and len(peer_cluster) <= 3:
            cur = queue.pop(0)
            for p in prelim_bodies:
                if p.component_id in visited:
                    continue
                if not (0.60 * d.bbox.height <= p.bbox.height <= 1.65 * d.bbox.height):
                    continue
                v_ov = min(cur.bbox.y_max, p.bbox.y_max) - max(cur.bbox.y_min, p.bbox.y_min)
                if v_ov < 0.45 * min(cur.bbox.height, p.bbox.height):
                    continue
                dx = max(0, cur.bbox.x_min - p.bbox.x_max, p.bbox.x_min - cur.bbox.x_max)
                if dx <= peer_gap_x:
                    visited.add(p.component_id)
                    peer_cluster.append(p)
                    queue.append(p)
        if len(peer_cluster) > 2:
            continue

        diac_ids.add(d.component_id)
        min_dists[d.component_id] = best_stem_dist

    if not diac_ids:
        return prelim_bodies, []

    kept_bodies: list[ConnectedComponent] = []
    demoted_diacs: list[ConnectedComponent] = []
    for c in prelim_bodies:
        if c.component_id in diac_ids:
            assigned_roles[c.component_id] = ComponentRole.DIACRITIC_OR_DOT
            body_dists[c.component_id] = min_dists[c.component_id]
            demoted_diacs.append(c)
        else:
            kept_bodies.append(c)
    return kept_bodies, demoted_diacs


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

    # Stage 2: Estimate typical body glyph scale robustly (sqrt-area weighted against giant banners & dots)
    body_h_med, body_w_med = _estimate_body_scale(remaining, page_h, page_w, config)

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
        if large_role == ComponentRole.IMAGE and _is_inline_display_glyph(comp, remaining, page_h):
            large_role = None
        if large_role is not None:
            assigned_roles[comp.component_id] = large_role
            continue

        text_or_small.append(comp)

    # Stage 3b: Collinear dashed horizontal/vertical box borders & rules
    dashed_sep_ids = _detect_dashed_rules(text_or_small, body_h_med)
    if dashed_sep_ids:
        filtered_text_or_small: list[ConnectedComponent] = []
        for comp in text_or_small:
            if comp.component_id in dashed_sep_ids:
                assigned_roles[comp.component_id] = ComponentRole.SEPARATOR
            else:
                filtered_text_or_small.append(comp)
        text_or_small = filtered_text_or_small

    # Stage 4: Split remaining components into preliminary TEXT_BODY vs small candidates
    large_body_area_min = max(config.min_body_area_px + 6, int(round(1.1 * body_h_med)))
    prelim_bodies: list[ConnectedComponent] = []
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
        else:
            small_candidates.append(comp)

    # Stage 4b: Reclassify detached giant-font/bold dots & accents (`İ`, `Ö`, `Ü`, `Ş`, `Ç`)
    prelim_bodies, _ = _reclassify_local_scale_diacritics(prelim_bodies, assigned_roles, body_dists)

    anchor_bodies = [
        comp
        for comp in prelim_bodies
        if comp.area > large_body_area_min or comp.bbox.height >= 0.5 * body_h_med
    ]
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
