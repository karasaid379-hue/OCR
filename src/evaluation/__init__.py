"""Public API for MIRAS OCR Phase P06 evaluation metrics and error analysis."""

from __future__ import annotations

from src.evaluation.error_analysis import (
    build_error_analysis_report,
    render_error_analysis_markdown,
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
    "compute_edit_alignment",
    "compute_error_rate",
    "compute_line_metrics",
    "evaluate_line_predictions",
    "render_error_analysis_markdown",
    "tokenize_words_arabic_punctuation_detached",
    "tokenize_words_whitespace",
]
