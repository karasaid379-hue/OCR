"""From-scratch IoU, line detection Precision/Recall/F1, diacritic coverage, and reading-order metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from src.layout_analysis.models import BoundingBox, PageLayoutResult, Polygon, StreamKind
from src.layout_analysis.synthetic import SyntheticLayoutFixture


@dataclass(frozen=True)
class LayoutEvaluationReport:
    """Quantitative segmentation and reading-order evaluation report against ground truth."""

    fixture_name: str
    gt_line_count: int
    pred_line_count: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mean_matched_iou: float
    ink_coverage_recall: float
    diacritic_coverage_recall: float
    reading_order_pairwise_concordance: float
    reading_order_exact_match: bool
    manual_review_expected: bool
    manual_review_predicted: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation metrics to JSON-compatible dictionary."""
        return {
            "fixture_name": self.fixture_name,
            "gt_line_count": self.gt_line_count,
            "pred_line_count": self.pred_line_count,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "mean_matched_iou": round(self.mean_matched_iou, 4),
            "ink_coverage_recall": round(self.ink_coverage_recall, 4),
            "diacritic_coverage_recall": round(self.diacritic_coverage_recall, 4),
            "reading_order_pairwise_concordance": round(self.reading_order_pairwise_concordance, 4),
            "reading_order_exact_match": self.reading_order_exact_match,
            "manual_review_expected": self.manual_review_expected,
            "manual_review_predicted": self.manual_review_predicted,
        }


def compute_bbox_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute axis-aligned Intersection-over-Union in ``[0.0, 1.0]``."""
    ix0 = max(box_a.x_min, box_b.x_min)
    iy0 = max(box_a.y_min, box_b.y_min)
    ix1 = min(box_a.x_max, box_b.x_max)
    iy1 = min(box_a.y_max, box_b.y_max)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter == 0:
        return 0.0
    union = box_a.area + box_b.area - inter
    return float(inter) / float(max(1, union))


def rasterize_polygon_mask(polygon: Polygon, page_shape: tuple[int, int]) -> np.ndarray:
    """Rasterize any 2D polygon onto a boolean mask of ``page_shape`` using vectorized ray-casting."""
    height, width = page_shape
    mask = np.zeros((height, width), dtype=bool)
    pts = polygon.points
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]

    x0 = max(0, int(math.floor(min(xs))))
    y0 = max(0, int(math.floor(min(ys))))
    x1 = min(width, int(math.ceil(max(xs))))
    y1 = min(height, int(math.ceil(max(ys))))
    if x0 >= x1 or y0 >= y1:
        return mask

    gx, gy = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64) + 0.5,
        np.arange(y0, y1, dtype=np.float64) + 0.5,
    )
    inside = np.zeros(gx.shape, dtype=bool)
    n = len(pts)
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        cond_y = (yi > gy) != (yj > gy)
        denom = (yj - yi) if abs(yj - yi) > 1e-12 else 1e-12
        x_intersect = (xj - xi) * (gy - yi) / denom + xi
        inside ^= cond_y & (gx < x_intersect)
        j = i

    mask[y0:y1, x0:x1] = inside
    return mask


def compute_polygon_mask_iou(
    poly_a: Polygon,
    poly_b: Polygon,
    page_shape: tuple[int, int],
) -> float:
    """Compute exact rasterized polygon Intersection-over-Union on ``page_shape``."""
    mask_a = rasterize_polygon_mask(poly_a, page_shape)
    mask_b = rasterize_polygon_mask(poly_b, page_shape)
    inter = int(np.count_nonzero(mask_a & mask_b))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(mask_a | mask_b))
    return float(inter) / float(max(1, union))


def evaluate_line_segmentation(
    result: PageLayoutResult,
    fixture: SyntheticLayoutFixture,
    *,
    iou_threshold: float = 0.50,
) -> LayoutEvaluationReport:
    """Evaluate predicted lines against a synthetic ground-truth fixture using original_page polygons."""
    page_shape = (fixture.page_image.height, fixture.page_image.width)
    gt_lines = list(fixture.gt_lines)
    pred_lines = list(result.lines)

    gt_masks = [rasterize_polygon_mask(g.polygon, page_shape) for g in gt_lines]
    pred_masks = [rasterize_polygon_mask(p.original_polygon, page_shape) for p in pred_lines]

    # Compute pairwise IoU matrix between predicted and ground-truth polygons
    candidates: list[tuple[float, int, int]] = []
    for gi, gm in enumerate(gt_masks):
        for pi, pm in enumerate(pred_masks):
            inter = int(np.count_nonzero(gm & pm))
            if inter == 0:
                continue
            union = int(np.count_nonzero(gm | pm))
            iou = float(inter) / float(max(1, union))
            if iou >= iou_threshold:
                candidates.append((iou, gi, pi))

    candidates.sort(key=lambda item: item[0], reverse=True)
    matched_gt: dict[int, int] = {}
    matched_pred: dict[int, int] = {}
    matched_ious: list[float] = []

    for iou, gi, pi in candidates:
        if gi not in matched_gt and pi not in matched_pred:
            matched_gt[gi] = pi
            matched_pred[pi] = gi
            matched_ious.append(iou)

    tp = len(matched_gt)
    fp = len(pred_lines) - tp
    fn = len(gt_lines) - tp

    precision = float(tp) / float(len(pred_lines)) if pred_lines else (1.0 if not gt_lines else 0.0)
    recall = float(tp) / float(len(gt_lines)) if gt_lines else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    # Union of predicted line masks on original_page
    pred_union = np.zeros(page_shape, dtype=bool)
    for pm in pred_masks:
        pred_union |= pm

    gt_text_ink_union = np.zeros(page_shape, dtype=bool)
    for gm in gt_masks:
        gt_text_ink_union |= gm & fixture.ink_mask
    gt_ink_total = int(np.count_nonzero(gt_text_ink_union))
    if gt_ink_total > 0:
        ink_cov = float(np.count_nonzero(gt_text_ink_union & pred_union)) / float(gt_ink_total)
    else:
        ink_cov = 1.0

    # Diacritic coverage recall: fraction of labeled dot islands fully or majority-covered by predicted crops
    dot_ids = np.unique(fixture.dot_mask)
    dot_ids = dot_ids[dot_ids > 0]
    if dot_ids.size > 0:
        covered = 0
        for did in dot_ids:
            d_pixels = fixture.dot_mask == int(did)
            if bool(np.all(pred_union[d_pixels])):
                covered += 1
        diac_cov = float(covered) / float(dot_ids.size)
    else:
        diac_cov = 1.0

    # Reading-order concordance among matched primary+footnote lines
    matched_pairs: list[tuple[int, int]] = []
    for gi, pi in matched_gt.items():
        if gt_lines[gi].stream in (StreamKind.PRIMARY, StreamKind.FOOTNOTE):
            matched_pairs.append((gt_lines[gi].order_index, pred_lines[pi].order_index))

    if len(matched_pairs) >= 2:
        total_pairs = 0
        concordant = 0
        for i in range(len(matched_pairs)):
            for j in range(i + 1, len(matched_pairs)):
                g_i, p_i = matched_pairs[i]
                g_j, p_j = matched_pairs[j]
                total_pairs += 1
                if (g_i - g_j) * (p_i - p_j) > 0:
                    concordant += 1
        concordance = float(concordant) / float(total_pairs)
        gt_sorted_indices = [pi for _, pi in sorted((gi_ord, pi_ord) for gi_ord, pi_ord in matched_pairs)]
        exact_order = gt_sorted_indices == sorted(gt_sorted_indices)
    else:
        concordance = 1.0 if len(matched_pairs) == len([g for g in gt_lines if g.stream in (StreamKind.PRIMARY, StreamKind.FOOTNOTE)]) else 0.0
        exact_order = bool(concordance == 1.0)

    return LayoutEvaluationReport(
        fixture_name=fixture.name,
        gt_line_count=len(gt_lines),
        pred_line_count=len(pred_lines),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        mean_matched_iou=mean_iou,
        ink_coverage_recall=ink_cov,
        diacritic_coverage_recall=diac_cov,
        reading_order_pairwise_concordance=concordance,
        reading_order_exact_match=exact_order,
        manual_review_expected=fixture.expect_manual_review,
        manual_review_predicted=result.requires_manual_review,
    )
