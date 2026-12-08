"""Public API for MIRAS OCR Phase P06 evaluation metrics and error analysis."""

from __future__ import annotations

from src.evaluation.error_analysis import (
    build_error_analysis_report,
    render_error_analysis_markdown,
)
from src.evaluation.historical_comparison import (
    build_historical_error_gallery,
    classify_historical_line_against_policy,
    render_controlled_comparison_html_preview,
    render_controlled_comparison_markdown,
    render_historical_error_gallery_markdown,
    run_controlled_historical_vs_modern_comparison,
)
from src.evaluation.metrics import (
    AggregateMetrics,
    EditAlignment,
    EditOp,
    EditOperationKind,
    EvaluatedLineSample,
    LineMetricResult,
    aggregate_line_metrics,
    build_evaluated_line_sample,
    compute_edit_alignment,
    compute_error_rate,
    compute_line_metrics,
    evaluate_line_predictions,
    tokenize_words_arabic_punctuation_detached,
    tokenize_words_whitespace,
)

__all__ = [
    "AggregateMetrics",
    "EditAlignment",
    "EditOp",
    "EditOperationKind",
    "EvaluatedLineSample",
    "LineMetricResult",
    "aggregate_line_metrics",
    "build_error_analysis_report",
    "build_evaluated_line_sample",
    "build_historical_error_gallery",
    "classify_historical_line_against_policy",
    "compute_edit_alignment",
    "compute_error_rate",
    "compute_line_metrics",
    "evaluate_line_predictions",
    "render_controlled_comparison_html_preview",
    "render_controlled_comparison_markdown",
    "render_error_analysis_markdown",
    "render_historical_error_gallery_markdown",
    "run_controlled_historical_vs_modern_comparison",
    "tokenize_words_arabic_punctuation_detached",
    "tokenize_words_whitespace",
]
