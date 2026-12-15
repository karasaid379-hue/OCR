"""Hybrid projection-profile + connected-component line detection and diacritic-safe line cropping."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Sequence

import numpy as np

from src.image_processing.models import PreprocessingImage
from src.layout_analysis.models import (
    BoundingBox,
    ConnectedComponent,
    LayoutConfig,
    LayoutRegion,
    LineSegment,
    QualityIndicators,
    StreamKind,
)
from src.layout_analysis.projections import (
    build_component_mask,
    compute_horizontal_projection,
    extract_active_bands_1d,
    smooth_profile_1d,
)
from src.layout_analysis.regions import RegionDraft
from src.layout_analysis.transforms import PageCoordinateTransform


def _split_tall_line_band(
    h_proj: np.ndarray,
    band: tuple[int, int],
    smooth_window: int,
    expected_line_h: float,
    merged_scale: float,
) -> tuple[list[tuple[int, int]], bool, list[str]]:
    """Attempt conservative valley splitting on abnormally tall touching-line bands."""
    y0, y1 = band
    band_h = y1 - y0
    if band_h <= merged_scale * expected_line_h:
        return [band], False, []

    sub = h_proj[y0:y1]
    smoothed = smooth_profile_1d(sub, window_size=smooth_window)
    max_peak = float(np.max(smoothed)) if smoothed.size > 0 else 0.0
    if max_peak <= 0.0:
        return [band], False, []

    min_sep = max(6, int(round(0.75 * expected_line_h)))
    valley_thresh = 0.30 * max_peak

    # Find local minima below valley_thresh separated by at least min_sep
    candidates: list[tuple[int, float]] = []
    for k in range(min_sep, band_h - min_sep):
        val = float(smoothed[k])
        if val <= valley_thresh and val <= float(smoothed[k - 1]) and val <= float(smoothed[k + 1]):
            if float(np.max(smoothed[:k])) >= 0.45 * max_peak and float(np.max(smoothed[k + 1 :])) >= 0.45 * max_peak:
                candidates.append((k, val))

    if not candidates:
        return [band], True, ["possible_merged_lines_manual_review"]

    # Greedily select deepest separated split points
    selected: list[int] = []
    for k, _val in sorted(candidates, key=lambda item: item[1]):
        if all(abs(k - prev_k) >= min_sep for prev_k in selected):
            selected.append(k)
    selected.sort()

    splits = [y0] + [y0 + k for k in selected] + [y1]
    out_bands = [(splits[i], splits[i + 1]) for i in range(len(splits) - 1) if splits[i + 1] > splits[i]]
    if len(out_bands) <= 1:
        return [band], True, ["possible_merged_lines_manual_review"]
    return out_bands, False, ["split_touching_lines"]


def _dx_gap(a: BoundingBox, b: BoundingBox) -> float:
    return float(max(0, a.x_min - b.x_max, b.x_min - a.x_max))


def _dy_gap_span(box: BoundingBox, y0: int, y1: int) -> float:
    return float(max(0, y0 - box.y_max, box.y_min - y1))


def segment_lines_in_regions(
    region_drafts: Sequence[RegionDraft],
    label_map: np.ndarray,
    crop_source_image: PreprocessingImage,
    fg_mask: np.ndarray,
    config: LayoutConfig,
    transform: PageCoordinateTransform,
    body_h_med: float,
) -> tuple[tuple[LayoutRegion, ...], tuple[LineSegment, ...]]:
    """Detect horizontal line bands, attach diacritics safely, and crop unmirrored line images."""
    page_h, page_w = crop_source_image.height, crop_source_image.width
    working_frame = transform.working_frame
    max_diac_x = max(float(config.diacritic_max_x_gap_px), config.diacritic_x_gap_body_scale * body_h_med) + 4.0

    updated_regions: list[LayoutRegion] = []
    all_lines: list[LineSegment] = []
    line_counter = 0

    for draft in region_drafts:
        reg = draft.region
        if reg.stream == StreamKind.NON_TEXT or (not draft.body_components and not draft.diacritic_components):
            updated_regions.append(reg)
            continue

        bodies = list(draft.body_components)
        diacritics = list(draft.diacritic_components)

        # Build region body mask and HPP
        body_mask = build_component_mask((page_h, page_w), bodies, label_map=label_map)
        h_proj = compute_horizontal_projection(body_mask)
        raw_bands = extract_active_bands_1d(
            h_proj.astype(np.float64),
            min_value=1.0,
            merge_gap=config.line_merge_gap_px,
            min_band_length=1,
        )

        if not raw_bands and bodies:
            b_union = bodies[0].bbox
            for c in bodies[1:]:
                b_union = b_union.union(c.bbox)
            raw_bands = ((b_union.y_min, b_union.y_max),)

        band_heights = [b[1] - b[0] for b in raw_bands]
        expected_line_h = float(np.median(band_heights)) if band_heights else max(body_h_med, 10.0)
        expected_line_h = max(expected_line_h, 0.85 * body_h_med, 6.0)

        refined_bands: list[tuple[int, int]] = []
        band_flags: list[tuple[bool, list[str]]] = []
        for band in raw_bands:
            sub_bands, possibly_merged, b_warns = _split_tall_line_band(
                h_proj,
                band,
                config.projection_smooth_window,
                expected_line_h,
                config.merged_line_height_scale,
            )
            for sb in sub_bands:
                refined_bands.append(sb)
                band_flags.append((possibly_merged, list(b_warns)))

        # Assign TEXT_BODY components to refined bands
        line_bodies: list[list[ConnectedComponent]] = [[] for _ in refined_bands]
        unassigned_bodies: list[ConnectedComponent] = []

        for comp in bodies:
            best_idx = -1
            best_overlap = 0
            for idx, (by0, by1) in enumerate(refined_bands):
                ov = min(comp.bbox.y_max, by1) - max(comp.bbox.y_min, by0)
                if ov > best_overlap:
                    best_overlap = ov
                    best_idx = idx
            if best_idx >= 0:
                line_bodies[best_idx].append(comp)
            else:
                # Try nearest band within 0.8 * body_h_med, else preserve as its own line
                nearest_idx = -1
                nearest_dist = float("inf")
                for idx, (by0, by1) in enumerate(refined_bands):
                    d = _dy_gap_span(comp.bbox, by0, by1)
                    if d < nearest_dist:
                        nearest_dist = d
                        nearest_idx = idx
                if nearest_idx >= 0 and nearest_dist <= 0.8 * body_h_med:
                    line_bodies[nearest_idx].append(comp)
                else:
                    unassigned_bodies.append(comp)

        for orphan in unassigned_bodies:
            refined_bands.append((orphan.bbox.y_min, orphan.bbox.y_max))
            band_flags.append((False, ["isolated_component_line"]))
            line_bodies.append([orphan])

        # Drop empty bands
        raw_active_entries = [
            (band, flags, blist)
            for band, flags, blist in zip(refined_bands, band_flags, line_bodies)
            if blist
        ]

        # Horizontal gap sub-clustering: split side-by-side blocks sharing a Y-band when
        # separated by a large horizontal gap (>= max(64, 4.5 * band_h_med)).
        active_entries: list[tuple[tuple[int, int], tuple[bool, list[str]], list[ConnectedComponent]]] = []
        for band, flags, blist in raw_active_entries:
            if len(blist) < 2:
                active_entries.append((band, flags, blist))
                continue
            by_x = sorted(blist, key=lambda c: (c.bbox.x_min, c.bbox.y_min))
            band_h_med = max(8.0, float(np.median([c.bbox.height for c in by_x])))
            split_gap = max(64, int(round(4.5 * band_h_med)))
            x_clusters: list[list[ConnectedComponent]] = [[by_x[0]]]
            cur_x_max = by_x[0].bbox.x_max
            for comp in by_x[1:]:
                if comp.bbox.x_min - cur_x_max >= split_gap:
                    x_clusters.append([comp])
                else:
                    x_clusters[-1].append(comp)
                if comp.bbox.x_max > cur_x_max:
                    cur_x_max = comp.bbox.x_max

            if len(x_clusters) == 1:
                active_entries.append((band, flags, blist))
                continue

            for sub_comps in x_clusters:
                sub_h_med = max(8.0, float(np.median([c.bbox.height for c in sub_comps])))
                sy0 = min(c.bbox.y_min for c in sub_comps)
                sy1 = max(c.bbox.y_max for c in sub_comps)
                if (sy1 - sy0) > 1.85 * sub_h_med and len(sub_comps) >= 2:
                    sub_mask = build_component_mask((page_h, page_w), sub_comps, label_map=label_map)
                    sub_hp = compute_horizontal_projection(sub_mask)
                    sub_bands = extract_active_bands_1d(
                        sub_hp.astype(np.float64),
                        min_value=1.0,
                        merge_gap=config.line_merge_gap_px,
                        min_band_length=1,
                    )
                    if not sub_bands:
                        sub_bands = ((sy0, sy1),)
                    sub_buckets: list[list[ConnectedComponent]] = [[] for _ in sub_bands]
                    for sc in sub_comps:
                        b_idx = 0
                        best_ov = -1
                        for k_idx, (by0_s, by1_s) in enumerate(sub_bands):
                            ov = min(sc.bbox.y_max, by1_s) - max(sc.bbox.y_min, by0_s)
                            if ov > best_ov:
                                best_ov = ov
                                b_idx = k_idx
                        sub_buckets[b_idx].append(sc)
                    for sb_band, sb_list in zip(sub_bands, sub_buckets):
                        if sb_list:
                            active_entries.append((sb_band, (False, []), sb_list))
                else:
                    active_entries.append(((sy0, sy1), (False, []), sub_comps))

        active_entries.sort(key=lambda item: (item[0][0], item[0][1]))

        # Prune isolated sub-character decorative ornament crumbs (e.g. standalone tiny stars)
        # that shared a region's bounding box with a paragraph above them.
        if len(active_entries) >= 2 and body_h_med >= 16.0:
            filtered_active: list[tuple[tuple[int, int], tuple[bool, list[str]], list[ConnectedComponent]]] = []
            for entry in active_entries:
                bl = entry[2]
                e_box = bl[0].bbox
                for item in bl[1:]:
                    e_box = e_box.union(item.bbox)
                e_area = sum(item.area for item in bl)
                is_tiny_ornament = (
                    len(bl) <= 2
                    and e_box.height < 0.55 * body_h_med
                    and e_box.width < 0.90 * body_h_med
                    and e_area <= 0.45 * body_h_med * body_h_med
                )
                if not is_tiny_ornament:
                    filtered_active.append(entry)
            if filtered_active:
                active_entries = filtered_active

        # Assign every DIACRITIC_OR_DOT component to its best parent line (scale-aware)
        line_diacritics: list[list[ConnectedComponent]] = [[] for _ in active_entries]
        diacritic_warnings: list[list[str]] = [[] for _ in active_entries]
        line_y_spans = [
            (
                min(c.bbox.y_min for c in blist),
                max(c.bbox.y_max for c in blist),
            )
            for _, _, blist in active_entries
        ]

        for diac in diacritics:
            prox_candidates: list[tuple[float, int]] = []
            fallback_candidates: list[tuple[float, int]] = []
            for idx, (_, _, blist) in enumerate(active_entries):
                ly0, ly1 = line_y_spans[idx]
                line_h = float(max(1, ly1 - ly0))
                v_ov = float(max(0, min(diac.bbox.y_max, ly1) - max(diac.bbox.y_min, ly0)))
                dy = _dy_gap_span(diac.bbox, ly0, ly1)
                min_dx = min(_dx_gap(diac.bbox, b.bbox) for b in blist)
                if min_dx <= max(8.0, 0.25 * line_h) and dy <= 0.60 * line_h:
                    scale_ratio = max(1.0, line_h / max(body_h_med, 12.0))
                    eff_dy = dy / scale_ratio
                else:
                    eff_dy = dy
                score = eff_dy + 0.35 * min_dx - 2.0 * v_ov
                fallback_candidates.append((score, idx))
                line_max_dx = max(max_diac_x, 0.45 * line_h)
                if min_dx <= line_max_dx:
                    prox_candidates.append((score, idx))
            if prox_candidates:
                _, chosen_idx = min(prox_candidates, key=lambda item: item[0])
            else:
                _, chosen_idx = min(fallback_candidates, key=lambda item: item[0])
                diacritic_warnings[chosen_idx].append("ambiguous_diacritic_assignment")
            line_diacritics[chosen_idx].append(diac)

        # Build core_ink_bbox (union of ALL assigned bodies + diacritics) and padded working_bbox
        core_boxes: list[BoundingBox] = []
        padded_boxes: list[BoundingBox] = []
        for idx, (_band, _flags, blist) in enumerate(active_entries):
            all_line_comps = blist + line_diacritics[idx]
            core = all_line_comps[0].bbox
            for c in all_line_comps[1:]:
                core = core.union(c.bbox)
            core_boxes.append(core)
            eff_pad_left = max(config.pad_left_px, int(round(config.pad_x_body_scale * core.height)))
            eff_pad_right = max(config.pad_right_px, int(round(config.pad_x_body_scale * core.height)))
            eff_pad_top = max(config.pad_top_px, int(round(config.pad_y_body_scale * core.height)))
            eff_pad_bottom = max(config.pad_bottom_px, int(round(config.pad_y_body_scale * core.height)))
            exp_box = core.expand(
                eff_pad_left,
                eff_pad_top,
                eff_pad_right,
                eff_pad_bottom,
                max_width=page_w,
                max_height=page_h,
            )

            px0, py0, px1, py1 = exp_box.x_min, exp_box.y_min, exp_box.x_max, exp_box.y_max
            if draft.clip_bbox is not None:
                safe_clip = draft.clip_bbox.union(core)
                px0 = max(px0, safe_clip.x_min)
                py0 = max(py0, safe_clip.y_min)
                px1 = min(px1, safe_clip.x_max)
                py1 = min(py1, safe_clip.y_max)
            for sbox in draft.separator_bboxes:
                ov_y = (min(py1, sbox.y_max) - max(py0, sbox.y_min)) > 0
                ov_x = (min(px1, sbox.x_max) - max(px0, sbox.x_min)) > 0
                if not (ov_x and ov_y):
                    continue
                if sbox.x_max <= core.x_min and sbox.x_max + 1 <= core.x_min:
                    px0 = max(px0, sbox.x_max + 1)
                if sbox.x_min >= core.x_max and sbox.x_min - 1 >= core.x_max:
                    px1 = min(px1, sbox.x_min - 1)
                if sbox.y_max <= core.y_min and sbox.y_max + 1 <= core.y_min:
                    py0 = max(py0, sbox.y_max + 1)
                if sbox.y_min >= core.y_max and sbox.y_min - 1 >= core.y_max:
                    py1 = min(py1, sbox.y_min - 1)
            px0 = min(px0, core.x_min)
            py0 = min(py0, core.y_min)
            px1 = max(px1, core.x_max)
            py1 = max(py1, core.y_max)
            padded_boxes.append(
                BoundingBox(
                    x_min=px0,
                    y_min=py0,
                    x_max=px1,
                    y_max=py1,
                    coordinate_frame=working_frame,
                )
            )

        # Neighbor-line intrusion guard: avoid grabbing neighbor core ink while NEVER clipping own core_ink_bbox
        intrusion_flags = [False] * len(active_entries)
        for idx in range(len(active_entries)):
            cur_pad = padded_boxes[idx]
            cur_core = core_boxes[idx]
            ny0 = cur_pad.y_min
            ny1 = cur_pad.y_max

            if idx > 0:
                prev_core = core_boxes[idx - 1]
                if ny0 < prev_core.y_max:
                    if cur_core.y_min >= prev_core.y_max:
                        ny0 = min(cur_core.y_min, (prev_core.y_max + cur_core.y_min) // 2)
                    else:
                        intrusion_flags[idx] = True
            if idx + 1 < len(active_entries):
                next_core = core_boxes[idx + 1]
                if ny1 > next_core.y_min:
                    if cur_core.y_max <= next_core.y_min:
                        ny1 = max(cur_core.y_max, (cur_core.y_max + next_core.y_min) // 2)
                    else:
                        intrusion_flags[idx] = True

            if ny0 >= ny1:
                ny0 = cur_core.y_min
                ny1 = cur_core.y_max
            padded_boxes[idx] = BoundingBox(
                x_min=cur_pad.x_min,
                y_min=ny0,
                x_max=cur_pad.x_max,
                y_max=ny1,
                coordinate_frame=working_frame,
            )

        region_line_ids: list[str] = []
        region_has_merged = False

        for idx, (_band, (possibly_merged, b_warns), blist) in enumerate(active_entries):
            line_id = f"line_{line_counter:04d}"
            line_counter += 1
            region_line_ids.append(line_id)
            if possibly_merged:
                region_has_merged = True

            w_box = padded_boxes[idx]
            core = core_boxes[idx]
            dlist = line_diacritics[idx]

            line_warns = list(b_warns) + list(diacritic_warnings[idx])
            has_intrusion = intrusion_flags[idx]
            if has_intrusion:
                line_warns.append("neighbor_line_ink_intrusion")

            touches_border = (
                core.x_min <= 1
                or core.y_min <= 1
                or core.x_max >= page_w - 1
                or core.y_max >= page_h - 1
            )
            if touches_border:
                line_warns.append("line_touches_page_boundary")

            orig_poly = transform.working_bbox_to_original_polygon(w_box)
            orig_bbox, was_clipped = transform.working_bbox_to_original_bbox(w_box)
            if was_clipped:
                line_warns.append("rotated_polygon_clipped_at_page_edge")

            # Slice unmirrored horizontal crop image
            crop_arr = crop_source_image.data[w_box.y_min : w_box.y_max, w_box.x_min : w_box.x_max].copy()
            crop_img = PreprocessingImage(
                data=crop_arr,
                mode=crop_source_image.mode,
                color_space=crop_source_image.color_space,
                polarity=crop_source_image.polarity,
                source_file_name=crop_source_image.source_file_name,
                source_sha256=crop_source_image.source_sha256,
                page_index=reg.page_index,
                warnings=tuple(dict.fromkeys(line_warns)),
            )

            line_fg = fg_mask[w_box.y_min : w_box.y_max, w_box.x_min : w_box.x_max]
            ink_ratio = float(np.count_nonzero(line_fg)) / float(max(1, line_fg.size))
            baseline_y = float(np.median([c.bbox.y_max for c in blist]))

            conf = 0.94
            if possibly_merged:
                conf -= 0.25
            if has_intrusion:
                conf -= 0.12
            if touches_border:
                conf -= 0.08
            if diacritic_warnings[idx]:
                conf -= 0.05
            conf = float(max(0.10, min(1.0, conf)))

            needs_review = possibly_merged or has_intrusion or reg.quality.requires_manual_review

            line_seg = LineSegment(
                line_id=line_id,
                page_index=reg.page_index,
                region_id=reg.region_id,
                column_id=reg.region_id,
                stream=reg.stream,
                order_index=len(all_lines),
                direction=reg.direction,
                original_bbox=orig_bbox,
                original_polygon=orig_poly,
                working_bbox=w_box,
                core_ink_bbox=core,
                baseline_y=baseline_y,
                quality=QualityIndicators(
                    confidence=conf,
                    ink_ratio=ink_ratio,
                    component_count=len(blist) + len(dlist),
                    diacritic_component_count=len(dlist),
                    touches_page_border=touches_border,
                    has_neighbor_intrusion=has_intrusion,
                    possibly_merged=possibly_merged,
                    requires_manual_review=needs_review,
                    warnings=tuple(dict.fromkeys(line_warns)),
                ),
                crop_image=crop_img,
            )
            all_lines.append(line_seg)

        # Update region line_ids and rolled-up warnings/review flags
        reg_warns = list(reg.quality.warnings)
        if region_has_merged:
            reg_warns.append("contains_possibly_merged_lines")
        updated_quality = replace(
            reg.quality,
            possibly_merged=region_has_merged,
            requires_manual_review=reg.quality.requires_manual_review or region_has_merged,
            warnings=tuple(dict.fromkeys(reg_warns)),
        )
        updated_regions.append(
            replace(
                reg,
                line_ids=tuple(region_line_ids),
                quality=updated_quality,
            )
        )

    return tuple(updated_regions), tuple(all_lines)
