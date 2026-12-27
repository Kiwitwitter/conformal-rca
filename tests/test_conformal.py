"""Tests for split conformal prediction and online ACI."""

from __future__ import annotations

import math

import numpy as np
import pytest
from conformal_rca.conformal import (
    OnlineACIConformal,
    SplitConformalCalibrator,
    conformal_quantile,
    predict_top_k,
    predict_uncalibrated_softmax,
    scores_to_probs,
)


def _sample_exchangeable_incidents(
    rng: np.random.Generator, n: int, n_services: int = 16
) -> tuple[list[dict[str, float]], list[str]]:
    svcs = [f"svc-{i:02d}" for i in range(n_services)]
    probs_list: list[dict[str, float]] = []
    labels: list[str] = []
    for _ in range(n):
        logits = rng.normal(0.0, 1.4, size=n_services)
        logits[0] += 1.2
        exp_l = np.exp(logits - np.max(logits))
        true_p = exp_l / np.sum(exp_l)
        y_idx = int(rng.choice(n_services, p=true_p))
        est_scores = {
            svcs[j]: float(max(0.0, logits[j] + rng.normal(0.0, 0.7) + 3.0)) for j in range(n_services)
        }
        probs_list.append(scores_to_probs(est_scores, temperature=2.0))
        labels.append(svcs[y_idx])
    return probs_list, labels


@pytest.mark.parametrize("method", ["lac", "raps"])
@pytest.mark.parametrize("alpha", [0.10, 0.05])
def test_finite_sample_marginal_coverage(method: str, alpha: float) -> None:
    rng = np.random.default_rng(12345)
    hits: list[float] = []
    for _ in range(250):
        probs_all, labels_all = _sample_exchangeable_incidents(rng, n=80, n_services=15)
        cal = SplitConformalCalibrator(alpha=alpha, method=method).fit(probs_all[:40], labels_all[:40])
        for p, y in zip(probs_all[40:], labels_all[40:], strict=True):
            pred_set = cal.predict_set(p, ensure_nonempty=True)
            assert len(pred_set) >= 1
            hits.append(1.0 if y in pred_set else 0.0)
    assert float(np.mean(hits)) >= (1.0 - alpha) - 0.01


def test_nested_monotonicity_and_small_sample_quantile() -> None:
    rng = np.random.default_rng(7)
    probs_all, labels_all = _sample_exchangeable_incidents(rng, n=50, n_services=12)
    cal_90 = SplitConformalCalibrator(alpha=0.10, method="lac").fit(probs_all[:40], labels_all[:40])
    cal_95 = SplitConformalCalibrator(alpha=0.05, method="lac").fit(probs_all[:40], labels_all[:40])

    for p in probs_all[40:]:
        assert set(cal_90.predict_set(p)).issubset(set(cal_95.predict_set(p)))

    q_tiny = conformal_quantile([0.1, 0.2, 0.3, 0.4, 0.5], alpha=0.05)
    assert math.isinf(q_tiny)
    cal_tiny = SplitConformalCalibrator(alpha=0.05, method="lac").fit(probs_all[:5], labels_all[:5])
    roundtrip = SplitConformalCalibrator.from_dict(cal_tiny.to_dict())
    assert math.isinf(roundtrip.q_hat)
    assert len(roundtrip.predict_set(probs_all[6])) == 12


def test_online_aci_coverage_bound() -> None:
    svcs = [f"svc-{i:02d}" for i in range(20)]
    easy_cal_scores = np.linspace(0.01, 0.15, 50).tolist()
    alpha = 0.10
    gamma = 0.05
    aci = OnlineACIConformal(calibration_scores=easy_cal_scores, alpha=alpha, gamma=gamma, method="lac")

    rng = np.random.default_rng(99)
    horizon = 200
    hits: list[float] = []
    for _ in range(horizon):
        raw = {s: float(rng.uniform(0.1, 2.0)) for s in svcs}
        true_y = svcs[int(rng.integers(0, 12))]
        raw[true_y] += 1.1
        p = scores_to_probs(raw, temperature=1.8)
        pred_set, covered, next_alpha = aci.step(p, true_y)
        assert len(pred_set) >= 1
        assert next_alpha >= -gamma * (1.0 - alpha) - 1e-12
        assert next_alpha <= 1.0 + gamma * alpha + 1e-12
        hits.append(1.0 if covered else 0.0)

    emp_cov = float(np.mean(hits))
    lower_bound = (1.0 - alpha) - (alpha + gamma * (1.0 - alpha)) / (gamma * horizon)
    assert emp_cov >= lower_bound - 1e-9


def test_delayed_feedback_online_aci() -> None:
    svcs = [f"svc-{i:02d}" for i in range(18)]
    easy_cal_scores = np.linspace(0.01, 0.14, 40).tolist()
    aci_delayed = OnlineACIConformal(
        calibration_scores=easy_cal_scores, alpha=0.10, gamma=0.04, feedback_delay=5
    )
    rng = np.random.default_rng(2027)
    hits: list[float] = []
    for t in range(250):
        raw = {s: float(rng.uniform(0.1, 1.8)) for s in svcs}
        true_y = svcs[int(rng.integers(0, 10))]
        raw[true_y] += 1.2
        p = scores_to_probs(raw, temperature=1.9)
        _, covered, next_alpha = aci_delayed.step(p, true_y)
        if t < 5:
            assert abs(next_alpha - 0.10) < 1e-12
        hits.append(1.0 if covered else 0.0)
    assert float(np.mean(hits)) >= 0.84


def test_baseline_helpers() -> None:
    probs = {"a": 0.6, "b": 0.25, "c": 0.15}
    assert predict_top_k(probs, 1) == ["a"]
    assert predict_top_k(probs, 2) == ["a", "b"]
    assert predict_uncalibrated_softmax(probs, alpha=0.20) == ["a", "b"]
    with pytest.raises(ValueError):
        predict_top_k(probs, 0)
    with pytest.raises(ValueError):
        predict_uncalibrated_softmax(probs, alpha=1.0)
