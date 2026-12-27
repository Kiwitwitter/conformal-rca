"""Tests for telemetry anomaly scorers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conformal_rca.scorers import score_all_methods, score_incident


def _make_synthetic_telemetry(scale_factor: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 120
    df = pd.DataFrame({"time": np.arange(1000, 1000 + n)})

    df["auth_cpu"] = rng.normal(10.0, 0.5, size=n) * scale_factor
    df["auth_mem"] = np.full(n, 256.0 * scale_factor)
    df["auth_error"] = np.zeros(n)

    order_cpu = rng.normal(15.0, 0.6, size=n)
    order_cpu[60:] += 25.0
    order_lat = rng.normal(20.0, 1.0, size=n)
    order_lat[60:] += 40.0
    df["order_cpu"] = order_cpu * scale_factor
    df["order_latency-90"] = order_lat * scale_factor

    fe_cpu = rng.normal(12.0, 0.6, size=n)
    fe_cpu[5] = np.nan
    fe_cpu[10] = np.inf
    fe_lat = rng.normal(25.0, 1.0, size=n)
    fe_lat[64:] += 41.0
    df["frontend_cpu"] = fe_cpu * scale_factor
    df["frontend_mem"] = np.full(n, 512.0 * scale_factor)
    df["frontend_latency-90"] = fe_lat * scale_factor
    return df


def test_zero_variance_and_nan_inf_handling() -> None:
    df = _make_synthetic_telemetry(1.0)
    all_res = score_all_methods(df, inject_time=1060)
    for name, res in all_res.items():
        assert set(res.scores.keys()) == {"auth", "order", "frontend"}, f"unexpected keys for {name}"
        for val in res.scores.values():
            assert np.isfinite(val)
            assert val >= 0.0


def test_scale_invariance() -> None:
    df_base = _make_synthetic_telemetry(1.0)
    df_scaled = _make_synthetic_telemetry(1e6)

    for scorer in ("nsigma", "baro", "microrca", "topo_hybrid"):
        r1 = score_incident(df_base, inject_time=1060, scorer=scorer)
        r2 = score_incident(df_scaled, inject_time=1060, scorer=scorer)
        rank1 = [s for s, _ in sorted(r1.scores.items(), key=lambda kv: (-kv[1], kv[0]))]
        rank2 = [s for s, _ in sorted(r2.scores.items(), key=lambda kv: (-kv[1], kv[0]))]
        assert rank1 == rank2


def test_symptom_vs_resource_deconfounding() -> None:
    df = _make_synthetic_telemetry(1.0)
    trace_edges = {("frontendservice", "orderservice"): 1.0}
    res = score_incident(df, inject_time=1060, scorer="topo_hybrid", trace_edges=trace_edges)
    ranked = [s for s, _ in sorted(res.scores.items(), key=lambda kv: (-kv[1], kv[0]))]
    assert ranked[0] == "order"
    assert res.symptom_ratio["frontend"] > 0.85
    assert res.symptom_ratio["order"] < 0.65


def test_invalid_dataframe_raises() -> None:
    bad_df = pd.DataFrame({"time": [1, 2, 3], "unstructuredcol": [0.1, 0.2, 0.3]})
    with pytest.raises(ValueError):
        score_incident(bad_df, inject_time=2)
