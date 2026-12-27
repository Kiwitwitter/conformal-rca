"""Anomaly scorers for exported microservice metric and trace tables."""

from __future__ import annotations

import time
from collections.abc import Mapping, Set
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RESOURCE_SUFFIXES = frozenset({"cpu", "mem", "disk", "diskio", "load", "socket"})
IGNORED_PREFIXES = ("main", "PassthroughCluster", "istio-proxy")
TIME_COLUMNS = frozenset({"time", "time.1", "Time", "timestamp"})


@dataclass
class IncidentScoreResult:
    scores: dict[str, float]
    top_metric: dict[str, str]
    symptom_ratio: dict[str, float]
    latency_ms: float


def infer_candidate_services(
    df: pd.DataFrame,
    known_services: Set[str] | None = None,
) -> set[str]:
    """Extract candidate component names from `{service}_{metric}` column headers."""
    services: set[str] = set(known_services) if known_services else set()
    for col in df.columns:
        if col in TIME_COLUMNS or "_" not in col:
            continue
        cand = col.rsplit("_", 1)[0]
        if cand in IGNORED_PREFIXES or any(cand.startswith(p + "_") or cand == p for p in IGNORED_PREFIXES):
            continue
        if "frontend-external" in cand:
            continue
        services.add(cand)
    return services


def parse_service_and_metric(col: str, candidate_services: Set[str]) -> tuple[str | None, str]:
    if col in TIME_COLUMNS:
        return None, ""
    best: str | None = None
    for svc in candidate_services:
        if col == svc or col.startswith(svc + "_"):
            if best is None or len(svc) > len(best):
                best = svc
    if best is not None:
        suffix = col[len(best) + 1 :] if len(col) > len(best) else ""
        return best, suffix
    if "_" in col:
        s, m = col.rsplit("_", 1)
        if s in candidate_services:
            return s, m
    return None, ""


def normalize_service_name(name: str, candidate_services: Set[str]) -> str:
    if name in candidate_services:
        return name
    if name.endswith("service") and name[:-7] in candidate_services:
        return name[:-7]
    if (name + "service") in candidate_services:
        return name + "service"
    return name


def extract_trace_call_graph(
    trace_paths: list[Path],
    max_rows_per_file: int = 300_000,
) -> dict[tuple[str, str], float]:
    """Compute normalized caller-to-callee edge weights from OpenTelemetry trace tables."""
    edges: dict[tuple[str, str], int] = {}
    for tf in trace_paths:
        if not tf.exists():
            continue
        tr = pd.read_parquet(tf, columns=["spanID", "parentSpanID", "serviceName"])
        if len(tr) > max_rows_per_file:
            tr = tr.iloc[:max_rows_per_file]
        span_to_svc = dict(zip(tr["spanID"], tr["serviceName"], strict=False))
        valid = tr[tr["parentSpanID"].isin(span_to_svc)]
        for p_id, c_svc in zip(valid["parentSpanID"], valid["serviceName"], strict=False):
            p_svc = span_to_svc[p_id]
            if p_svc != c_svc:
                edges[(p_svc, c_svc)] = edges.get((p_svc, c_svc), 0) + 1
    total_out: dict[str, int] = {}
    for (u, _), cnt in edges.items():
        total_out[u] = total_out.get(u, 0) + cnt
    return {(u, v): cnt / max(total_out[u], 1) for (u, v), cnt in edges.items()}


def prepare_telemetry_windows(
    df: pd.DataFrame,
    inject_time: int | None = None,
    window_seconds: int = 300,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Fill sparse timestamps and split telemetry around incident onset."""
    time_col = next((c for c in ("time", "timestamp", "Time") if c in df.columns), None)
    clean = df.copy()
    if "time.1" in clean.columns:
        clean = clean.drop(columns=["time.1"])
    numeric_cols = [c for c in clean.columns if c != time_col]
    clean[numeric_cols] = (
        clean[numeric_cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .ffill()
        .bfill()
        .fillna(0.0)
    )

    if time_col is not None:
        t_vals = pd.to_numeric(clean[time_col], errors="coerce").ffill().bfill().fillna(0).to_numpy()
        resolved_inject = int(t_vals[len(t_vals) // 2]) if inject_time is None else int(inject_time)
        if len(t_vals) > 1 and (float(np.max(t_vals)) - float(np.min(t_vals))) >= 60.0:
            pre = clean[(t_vals >= resolved_inject - 3 * window_seconds) & (t_vals < resolved_inject)]
            post = clean[(t_vals >= resolved_inject) & (t_vals <= resolved_inject + window_seconds)]
            if len(pre) < 20:
                pre = clean[t_vals < resolved_inject]
            if len(post) < 10:
                post = clean[t_vals >= resolved_inject].head(window_seconds)
        else:
            pre = clean[t_vals < resolved_inject]
            post = clean[t_vals >= resolved_inject].head(window_seconds)
    else:
        mid = max(1, len(clean) // 2)
        resolved_inject = mid if inject_time is None else int(inject_time)
        pre = clean.iloc[max(0, mid - window_seconds) : mid]
        post = clean.iloc[mid : mid + window_seconds]

    if len(pre) < 10 or len(post) < 5:
        mid = max(1, len(clean) // 2)
        pre = clean.iloc[max(0, mid - window_seconds) : mid]
        post = clean.iloc[mid : mid + window_seconds]

    return pre, post, resolved_inject


def _compute_microrca_ppr(
    services: Set[str],
    ns_res: Mapping[str, float],
    ns_rpc: Mapping[str, float],
    ns_scores: Mapping[str, float],
    raw_rpc_series: Mapping[str, np.ndarray],
    raw_res_series: Mapping[str, np.ndarray],
    trace_edges: Mapping[tuple[str, str], float] | None,
    damping: float = 0.85,
    n_iter: int = 20,
) -> dict[str, float]:
    """Attributed-graph Personalized PageRank baseline (Wu et al., NOMS 2020)."""
    ordered_svcs = sorted(services)
    k = len(ordered_svcs)
    if k == 0:
        return {}
    idx_map = {s: i for i, s in enumerate(ordered_svcs)}

    adj = np.zeros((k, k), dtype=float)
    if trace_edges:
        for (u, v), w in trace_edges.items():
            un = normalize_service_name(u, services)
            vn = normalize_service_name(v, services)
            if un in idx_map and vn in idx_map and un != vn:
                iu, iv = idx_map[un], idx_map[vn]
                adj[iu, iv] = max(adj[iu, iv], float(w) * max(ns_scores[vn], 0.1))
    else:
        active = [s for s in ordered_svcs if ns_scores[s] > 2.0]
        for u in active:
            su = raw_rpc_series.get(u)
            if su is None or len(su) < 8 or float(np.std(su)) <= 1e-6:
                continue
            iu = idx_map[u]
            for v in active:
                if u == v:
                    continue
                sv = raw_res_series.get(v)
                if sv is None or len(sv) < 8:
                    continue
                m_len = min(len(su), len(sv))
                if float(np.std(sv[:m_len])) <= 1e-6 or float(np.std(su[:m_len])) <= 1e-6:
                    continue
                corr = abs(float(np.corrcoef(su[:m_len], sv[:m_len])[0, 1]))
                if np.isfinite(corr) and corr > 0.50:
                    adj[iu, idx_map[v]] = max(adj[iu, idx_map[v]], corr)

    for s, i in idx_map.items():
        adj[i, i] = max(ns_res[s], 0.15 * ns_rpc[s], 1e-3)

    row_sums = adj.sum(axis=1, keepdims=True)
    trans = adj / np.maximum(row_sums, 1e-9)

    seed = np.array([max(ns_rpc[s] + 0.25 * ns_res[s], 1e-4) for s in ordered_svcs], dtype=float)
    seed /= float(np.sum(seed))

    rank_vec = seed.copy()
    for _ in range(n_iter):
        rank_vec = damping * (trans.T @ rank_vec) + (1.0 - damping) * seed

    max_ppr = max(float(np.max(rank_vec)), 1e-9)
    peak_scale = max(float(max(ns_scores.values(), default=1.0)), 1.0)
    return {s: float((rank_vec[idx_map[s]] / max_ppr) * peak_scale) for s in ordered_svcs}


def score_all_methods(
    df: pd.DataFrame,
    inject_time: int | None = None,
    known_services: Set[str] | None = None,
    trace_edges: Mapping[tuple[str, str], float] | None = None,
    window_seconds: int = 300,
) -> dict[str, IncidentScoreResult]:
    """Evaluate NSigma, BARO, MicroRCA, and Topo-Hybrid component scores."""
    t_start = time.perf_counter()
    services = infer_candidate_services(df, known_services)
    if not services:
        raise ValueError("No `{service}_{metric}` columns found in input DataFrame.")

    pre, post, _ = prepare_telemetry_windows(df, inject_time=inject_time, window_seconds=window_seconds)

    ns_scores: dict[str, float] = {s: 0.0 for s in services}
    ns_res: dict[str, float] = {s: 0.0 for s in services}
    ns_rpc: dict[str, float] = {s: 0.0 for s in services}
    raw_rpc_series: dict[str, np.ndarray] = {}
    raw_res_series: dict[str, np.ndarray] = {}
    ba_scores: dict[str, float] = {s: 0.0 for s in services}
    ns_top_m: dict[str, str] = {s: "-" for s in services}
    ba_top_m: dict[str, str] = {s: "-" for s in services}
    hyb_top_m: dict[str, str] = {s: "-" for s in services}
    hyb_best_val: dict[str, float] = {s: -1.0 for s in services}

    hyb_all: dict[str, list[float]] = {s: [] for s in services}
    hyb_res: dict[str, list[float]] = {s: [] for s in services}
    hyb_rpc: dict[str, list[float]] = {s: [] for s in services}
    svc_onset: dict[str, int] = {s: 10**9 for s in services}
    svc_rpc_series: dict[str, np.ndarray] = {}
    svc_max_series: dict[str, np.ndarray] = {}

    for col in pre.columns:
        svc, mtype = parse_service_and_metric(col, services)
        if svc is None or svc not in services:
            continue
        xp = pre[col].to_numpy(dtype=float)
        xq = post[col].to_numpy(dtype=float)
        if len(xp) == 0 or len(xq) == 0:
            continue
        xp_const = float(np.max(xp)) == float(np.min(xp))
        xq_const = float(np.max(xq)) == float(np.min(xq))
        if xp_const and xq_const and float(xp[0]) == float(xq[0]):
            continue

        mu = float(np.mean(xp))
        sd = float(np.std(xp))
        q90, q75, q50, q25, q10 = np.percentile(xp, [90, 75, 50, 25, 10])
        iqr = float(q75 - q25)

        scale_ns = max(sd, 1e-3 * abs(mu) + 1e-6)
        z_ns = float(np.clip(abs(float(np.mean(xq)) - mu) / scale_ns, 0.0, 500.0))
        if z_ns > ns_scores[svc]:
            ns_scores[svc] = z_ns
            ns_top_m[svc] = col
        if mtype in RESOURCE_SUFFIXES:
            if z_ns > ns_res[svc]:
                ns_res[svc] = z_ns
                raw_res_series[svc] = xq
        else:
            if z_ns > ns_rpc[svc]:
                ns_rpc[svc] = z_ns
                raw_rpc_series[svc] = xq

        if not col.endswith("latency-50"):
            scale_ba = (iqr / 1.349) if iqr > 1e-9 else max(sd, 1e-3 * abs(float(q50)) + 1e-6)
            z_ba = float(np.clip(float(np.percentile(xq - q50, 98)) / scale_ba, 0.0, 500.0))
            if z_ba > ba_scores[svc]:
                ba_scores[svc] = z_ba
                ba_top_m[svc] = col

        idr = float(q90 - q10) / 2.563
        trimmed = xp[(xp >= q10) & (xp <= q90)]
        trimmed_sd = float(np.std(trimmed)) if (q90 > q10 and len(trimmed) > 1) else sd
        robust_scale = max(iqr / 1.349, idr, trimmed_sd, 0.5 * sd, 1e-3 * abs(mu) + 1e-6)

        mean_shift = abs(float(np.mean(xq)) - mu) / robust_scale
        tail_shift = abs(float(np.percentile(xq, 90)) - float(q90)) / robust_scale
        peak_shift = max(0.0, float(np.percentile(xq, 98)) - float(q90)) / robust_scale
        if mtype == "workload":
            z_hyb = 0.30 * mean_shift + 0.15 * tail_shift
        else:
            z_hyb = 0.45 * mean_shift + 0.35 * tail_shift + 0.20 * peak_shift
        z_hyb = float(np.clip(z_hyb, 0.0, 500.0))

        hyb_all[svc].append(z_hyb)
        if z_hyb > hyb_best_val[svc]:
            hyb_best_val[svc] = z_hyb
            hyb_top_m[svc] = col

        if mtype in RESOURCE_SUFFIXES:
            hyb_res[svc].append(z_hyb)
        else:
            hyb_rpc[svc].append(z_hyb)

        exceed = np.where(np.abs(xq - q50) > 3.0 * robust_scale)[0]
        if len(exceed) > 0:
            svc_onset[svc] = min(svc_onset[svc], int(exceed[0]))

        norm_q = np.clip((xq - mu) / robust_scale, -100.0, 100.0)
        if svc not in svc_max_series or float(np.max(np.abs(norm_q))) > float(
            np.max(np.abs(svc_max_series[svc]))
        ):
            svc_max_series[svc] = norm_q
        if mtype not in RESOURCE_SUFFIXES:
            if svc not in svc_rpc_series or float(np.max(np.abs(norm_q))) > float(
                np.max(np.abs(svc_rpc_series[svc]))
            ):
                svc_rpc_series[svc] = norm_q

    base_hyb = {
        s: float(np.max(v) + 0.15 * np.mean(sorted(v, reverse=True)[:2])) if v else 0.0
        for s, v in hyb_all.items()
    }
    topo_scores = dict(base_hyb)
    res_max = {s: float(np.max(v)) if v else 0.0 for s, v in hyb_res.items()}
    rpc_max = {s: float(np.max(v)) if v else 0.0 for s, v in hyb_rpc.items()}
    rho = {s: float(rpc_max[s] / (res_max[s] + rpc_max[s] + 1e-6)) for s in services}

    if trace_edges:
        norm_edges: dict[tuple[str, str], float] = {}
        for (u, v), w in trace_edges.items():
            un = normalize_service_name(u, services)
            vn = normalize_service_name(v, services)
            if un in services and vn in services and un != vn:
                norm_edges[(un, vn)] = max(norm_edges.get((un, vn), 0.0), float(w))
        for (u, v), w in norm_edges.items():
            if base_hyb[v] > 3.5 and base_hyb[u] > 3.5 and rho[u] > 0.65 and svc_onset[v] <= svc_onset[u]:
                att = min(0.28, 0.24 * rho[u] * w * min(base_hyb[v] / (base_hyb[u] + 1e-6), 1.5))
                topo_scores[u] *= 1.0 - att
                topo_scores[v] *= 1.0 + 0.08 * w * rho[u]

    top_active = [s for s, sc in sorted(base_hyb.items(), key=lambda kv: (-kv[1], kv[0]))[:6] if sc > 4.0]
    for u in top_active:
        if rho[u] <= 0.72:
            continue
        for v in top_active:
            if u == v or u not in svc_rpc_series or v not in svc_max_series:
                continue
            if svc_onset[v] < svc_onset[u] and res_max[v] > res_max[u]:
                su, sv = svc_rpc_series[u], svc_max_series[v]
                m_len = min(len(su), len(sv))
                if (
                    m_len > 10
                    and float(np.std(sv[: m_len - 1])) > 1e-6
                    and float(np.std(su[1:m_len])) > 1e-6
                ):
                    c_lag = float(np.corrcoef(np.abs(sv[: m_len - 1]), np.abs(su[1:m_len]))[0, 1])
                    if c_lag > 0.60:
                        topo_scores[u] *= 1.0 - 0.16 * rho[u]
                        topo_scores[v] *= 1.05

    mrca_scores = _compute_microrca_ppr(
        services=services,
        ns_res=ns_res,
        ns_rpc=ns_rpc,
        ns_scores=ns_scores,
        raw_rpc_series=raw_rpc_series,
        raw_res_series=raw_res_series,
        trace_edges=trace_edges,
    )

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    per_scorer_ms = elapsed_ms / 4.0
    return {
        "nsigma": IncidentScoreResult(ns_scores, ns_top_m, rho, per_scorer_ms),
        "baro": IncidentScoreResult(ba_scores, ba_top_m, rho, per_scorer_ms),
        "microrca": IncidentScoreResult(mrca_scores, hyb_top_m, rho, per_scorer_ms),
        "topo_hybrid": IncidentScoreResult(topo_scores, hyb_top_m, rho, elapsed_ms),
    }


def score_incident(
    df: pd.DataFrame,
    inject_time: int | None = None,
    scorer: str = "topo_hybrid",
    known_services: Set[str] | None = None,
    trace_edges: Mapping[tuple[str, str], float] | None = None,
    window_seconds: int = 300,
) -> IncidentScoreResult:
    key = scorer.lower().replace("-", "_")
    all_res = score_all_methods(
        df,
        inject_time=inject_time,
        known_services=known_services,
        trace_edges=trace_edges,
        window_seconds=window_seconds,
    )
    if key not in all_res:
        raise ValueError(f"Unknown scorer {scorer!r}. Supported: {sorted(all_res.keys())}")
    return all_res[key]
