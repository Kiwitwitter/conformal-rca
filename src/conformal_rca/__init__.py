"""Conformal-RCA package."""

from __future__ import annotations

from .conformal import (
    OnlineACIConformal,
    SplitConformalCalibrator,
    conformal_quantile,
    lac_nonconformity,
    lac_predict_set,
    ordered_candidates,
    predict_top_k,
    predict_uncalibrated_softmax,
    raps_nonconformity,
    raps_predict_set,
    scores_to_probs,
)
from .report import render_audit_html, write_audit_html
from .scorers import (
    IncidentScoreResult,
    extract_trace_call_graph,
    infer_candidate_services,
    prepare_telemetry_windows,
    score_all_methods,
    score_incident,
)

__version__ = "0.1.0"

__all__ = [
    "IncidentScoreResult",
    "OnlineACIConformal",
    "SplitConformalCalibrator",
    "__version__",
    "conformal_quantile",
    "extract_trace_call_graph",
    "infer_candidate_services",
    "lac_nonconformity",
    "lac_predict_set",
    "ordered_candidates",
    "predict_top_k",
    "predict_uncalibrated_softmax",
    "prepare_telemetry_windows",
    "raps_nonconformity",
    "raps_predict_set",
    "render_audit_html",
    "score_all_methods",
    "score_incident",
    "scores_to_probs",
    "write_audit_html",
]
