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
from .hierarchical import (
    HierarchicalRiskCalibrator,
    ModalityMondrianCalibrator,
    OnlineHierarchicalACI,
    compute_joint_probs,
    hierarchical_loss,
    hierarchical_predict_set,
)
from .multimodal import (
    FAULT_FAMILIES,
    FAULT_TO_FAMILY,
    MultimodalScoreResult,
    extract_log_features,
    extract_trace_features,
    mask_log_template,
    score_multimodal_incident,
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

__version__ = "0.2.0"

__all__ = [
    "FAULT_FAMILIES",
    "FAULT_TO_FAMILY",
    "HierarchicalRiskCalibrator",
    "IncidentScoreResult",
    "ModalityMondrianCalibrator",
    "MultimodalScoreResult",
    "OnlineACIConformal",
    "OnlineHierarchicalACI",
    "SplitConformalCalibrator",
    "__version__",
    "compute_joint_probs",
    "conformal_quantile",
    "extract_log_features",
    "extract_trace_call_graph",
    "extract_trace_features",
    "hierarchical_loss",
    "hierarchical_predict_set",
    "infer_candidate_services",
    "lac_nonconformity",
    "lac_predict_set",
    "mask_log_template",
    "ordered_candidates",
    "predict_top_k",
    "predict_uncalibrated_softmax",
    "prepare_telemetry_windows",
    "raps_nonconformity",
    "raps_predict_set",
    "render_audit_html",
    "score_all_methods",
    "score_incident",
    "score_multimodal_incident",
    "scores_to_probs",
    "write_audit_html",
]
