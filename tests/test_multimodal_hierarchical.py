"""Tests for multimodal scoring, Mondrian CP, hierarchical CRC, and audit-multimodal CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from conformal_rca.cli import main as cli_main
from conformal_rca.conformal import scores_to_probs
from conformal_rca.hierarchical import (
    HierarchicalRiskCalibrator,
    ModalityMondrianCalibrator,
    OnlineHierarchicalACI,
    hierarchical_loss,
)
from conformal_rca.multimodal import (
    FAULT_FAMILIES,
    extract_log_features,
    extract_trace_features,
    mask_log_template,
    score_multimodal_incident,
)


def _synthetic_metrics(n_pre: int = 40, n_post: int = 30) -> tuple[pd.DataFrame, int]:
    rng = np.random.default_rng(7)
    t0 = 1000
    times = np.arange(t0 - n_pre, t0 + n_post)
    df = pd.DataFrame(
        {
            "time": times,
            "gateway_cpu": rng.normal(20.0, 1.0, len(times)),
            "gateway_latency": np.concatenate(
                [rng.normal(12.0, 1.0, n_pre), rng.normal(14.0, 1.0, n_post)]
            ),
            "auth_cpu": rng.normal(25.0, 1.0, len(times)),
            "auth_latency": np.concatenate([rng.normal(10.0, 1.0, n_pre), rng.normal(11.0, 1.0, n_post)]),
            "cart_cpu": rng.normal(18.0, 1.0, len(times)),
            "cart_mem": rng.normal(40.0, 1.0, len(times)),
        }
    )
    return df, t0


def test_mask_log_template_and_extraction() -> None:
    msg = "2025-01-01 12:00:01.123 ERROR 10.0.1.5 uuid=123e4567-e89b-12d3-a456-426614174000 code=500"
    masked = mask_log_template(msg)
    assert "<*>" in masked
    assert "10.0.1.5" not in masked

    t0 = 1000
    rows = []
    for t in range(900, 1000):
        rows.append({"timestamp": t, "container_name": "gateway", "message": f"INFO ok id={t}"})
        rows.append({"timestamp": t, "container_name": "auth", "message": f"INFO token ok id={t}"})
    for t in range(1000, 1040):
        rows.append({"timestamp": t, "container_name": "gateway", "message": f"INFO ok id={t}"})
        rows.append(
            {
                "timestamp": t,
                "container_name": "auth",
                "message": f"ERROR NullPointerException at AuthHandler line={t}",
            }
        )
    ldf = pd.DataFrame(rows)
    feats = extract_log_features(ldf, {"gateway", "auth", "cart"}, inject_time=t0)
    assert feats["auth"].log_score > feats["gateway"].log_score
    assert feats["auth"].novelty_rate > 0.5

    # Subsampled keep rate still deterministic
    feats_sub = extract_log_features(ldf, {"gateway", "auth", "cart"}, inject_time=t0, log_keep_rate=0.5)
    assert feats_sub["auth"].log_score > 0.0


def test_trace_child_deconfounding() -> None:
    t0 = 1000
    rows = []
    # Pre-fault: gateway (parent) calls auth (child), gateway ~15ms, auth ~10ms
    for i in range(30):
        ts_ms = (t0 - 100 + i) * 1000
        rows.append(
            {
                "traceID": f"pre-{i}",
                "spanID": f"g-pre-{i}",
                "parentSpanID": None,
                "serviceName": "gateway",
                "operationName": "GET /checkout",
                "startTimeMillis": ts_ms,
                "duration": 15000,
                "statusCode": 0,
            }
        )
        rows.append(
            {
                "traceID": f"pre-{i}",
                "spanID": f"a-pre-{i}",
                "parentSpanID": f"g-pre-{i}",
                "serviceName": "auth",
                "operationName": "VerifyToken",
                "startTimeMillis": ts_ms,
                "duration": 10000,
                "statusCode": 0,
            }
        )
    # Post-fault: auth stalls (200ms) and fails (statusCode=14); gateway inherits 205ms and fails too
    for i in range(30):
        ts_ms = (t0 + 5 + i) * 1000
        rows.append(
            {
                "traceID": f"post-{i}",
                "spanID": f"g-post-{i}",
                "parentSpanID": None,
                "serviceName": "gateway",
                "operationName": "GET /checkout",
                "startTimeMillis": ts_ms,
                "duration": 205000,
                "statusCode": 14,
            }
        )
        rows.append(
            {
                "traceID": f"post-{i}",
                "spanID": f"a-post-{i}",
                "parentSpanID": f"g-post-{i}",
                "serviceName": "auth",
                "operationName": "VerifyToken",
                "startTimeMillis": ts_ms,
                "duration": 200000,
                "statusCode": 14,
            }
        )
    tdf = pd.DataFrame(rows)
    feats, edges = extract_trace_features(tdf, {"gateway", "auth", "cart"}, inject_time=t0)
    assert ("gateway", "auth") in edges
    # Child deconfounding ensures auth gets the exclusive latency and local error credit, not gateway
    assert feats["auth"].trace_score > feats["gateway"].trace_score
    assert feats["auth"].top_operation == "VerifyToken"


def test_multimodal_missing_modality_fallback() -> None:
    mdf, t0 = _synthetic_metrics()
    res_m = score_multimodal_incident(mdf, inject_time=t0)
    assert res_m.modality_mask == "M"
    assert set(res_m.scores.keys()) == {"gateway", "auth", "cart"}
    assert all(abs(sum(res_m.family_probs[s].values()) - 1.0) < 1e-6 for s in res_m.scores)


def test_mondrian_calibrator_and_serialization() -> None:
    rng = np.random.default_rng(123)
    probs_list, ys, masks = [], [], []
    for i in range(120):
        m = "M+L+T" if i % 2 == 0 else "M"
        if m == "M+L+T":
            sc = {"s1": 10.0, "s2": 1.0, "s3": 0.5, "s4": 0.2}
        else:
            sc = {"s1": 2.5, "s2": 2.2, "s3": 1.8, "s4": 1.0}
        probs_list.append(scores_to_probs(sc))
        ys.append("s1" if rng.random() < (0.98 if m == "M+L+T" else 0.70) else "s2")
        masks.append(m)

    cal = ModalityMondrianCalibrator(alpha=0.10, method="lac").fit(probs_list, ys, masks)
    assert set(cal.stratum_q_hats.keys()) == {"M", "M+L+T"}
    assert cal.stratum_q_hats["M"] > cal.stratum_q_hats["M+L+T"]

    restored = ModalityMondrianCalibrator.from_dict(cal.to_dict())
    assert restored.stratum_q_hats == cal.stratum_q_hats
    pset = restored.predict_set(probs_list[1], "M")
    assert len(pset) >= 1


def test_hierarchical_crc_and_online_aci() -> None:
    sp_list, fp_list, ys_list, yf_list = [], [], [], []
    svcs = ["gateway", "auth", "cart"]
    for i in range(60):
        sp = scores_to_probs({"gateway": 1.0, "auth": 8.0 if i % 5 != 0 else 2.0, "cart": 1.5})
        fp = {s: {f: (0.70 if f == "Application" else 0.075) for f in FAULT_FAMILIES} for s in svcs}
        sp_list.append(sp)
        fp_list.append(fp)
        ys_list.append("auth")
        yf_list.append("Application")

    cal = HierarchicalRiskCalibrator(alpha=0.10, w_svc=0.6, w_joint=0.4).fit(
        sp_list, fp_list, ys_list, yf_list
    )
    sset, hset = cal.predict(sp_list[0], fp_list[0])
    # Parent-child projection consistency
    assert set(sset) == {s for s, _ in hset}
    losses = [
        hierarchical_loss(*cal.predict(sp, fp), ys, yf, w_svc=0.6, w_joint=0.4)
        for sp, fp, ys, yf in zip(sp_list, fp_list, ys_list, yf_list, strict=True)
    ]
    assert float(np.mean(losses)) <= 0.15

    aci = OnlineHierarchicalACI(calibrator=cal, alpha=0.10, gamma=0.05)
    for sp, fp, ys, yf in zip(sp_list[:20], fp_list[:20], ys_list[:20], yf_list[:20], strict=True):
        s_out, h_out, loss, alpha_t = aci.step(sp, fp, ys, yf)
        assert set(s_out) == {s for s, _ in h_out}
        assert 0.0 <= loss <= 1.0
        assert alpha_t <= 1.0 + 0.05 * 0.10 + 1e-9


def test_cli_audit_multimodal(tmp_path: Path) -> None:
    mdf, t0 = _synthetic_metrics()
    m_path = tmp_path / "metrics.parquet"
    mdf.to_parquet(m_path, index=False)
    html_path = tmp_path / "mm_report.html"
    json_path = tmp_path / "mm_summary.json"

    rc = cli_main(
        [
            "audit-multimodal",
            "--metrics",
            str(m_path),
            "--inject-time",
            str(t0),
            "--alpha",
            "0.10",
            "--html-report",
            str(html_path),
            "--json-output",
            str(json_path),
        ]
    )
    assert rc == 0
    assert html_path.exists()
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["scorer"] == "m2_topo_hybrid"
    assert summary["modality_mask"] == "M"
    assert len(summary["hierarchical_joint_set"]) >= 1
    assert set(summary["hierarchical_service_set"]) == {
        item["service"] for item in summary["hierarchical_joint_set"]
    }
