"""Multimodal telemetry feature extraction and deconfounded scoring (Metrics + Traces + Logs)."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .scorers import (
    RESOURCE_SUFFIXES,
    infer_candidate_services,
    normalize_service_name,
    parse_service_and_metric,
    prepare_telemetry_windows,
    score_all_methods,
)

FAULT_FAMILIES: tuple[str, ...] = (
    "Compute",
    "Storage",
    "Network",
    "Socket",
    "Application",
)

FAULT_TO_FAMILY: dict[str, str] = {
    "cpu": "Compute",
    "mem": "Compute",
    "disk": "Storage",
    "diskio": "Storage",
    "delay": "Network",
    "loss": "Network",
    "socket": "Socket",
    "f1": "Application",
    "f2": "Application",
    "f3": "Application",
    "f4": "Application",
    "f5": "Application",
}

_RE_TOKEN = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?"
    r"|\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
    r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"
    r"|eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_.-]+"
    r"|\b(?:0x[0-9a-fA-F]+|[0-9a-fA-F]{8,})\b"
    r"|\b(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{8,}\b"
    r"|\b\d+(?:\.\d+)?\b"
)
_RE_ERR = re.compile(
    r"(?:error|exception|fail(?:ed|ure)?|timeout|timed out|refused|panic|traceback|"
    r"unavailable|fatal|unimplemented|deadline|caused by|manifest missing|"
    r"shutting down|stopped|50[0-4]|4\d{2})",
    re.IGNORECASE,
)

_OK_STATUS_CODES = frozenset({0, 200, 201, 202, 204})


def mask_log_template(message: str) -> str:
    """Drain-lite fast regex masking for log messages (zero external dependencies)."""
    return _RE_TOKEN.sub("<*>", message)[:320]


def _deterministic_keep_mask(ids: pd.Series, keep_rate: float, seed: int) -> np.ndarray:
    """Head-based deterministic subsampling mask by traceID using vectorized C hashing."""
    if keep_rate >= 1.0 - 1e-9:
        return np.ones(len(ids), dtype=bool)
    if keep_rate <= 0.0:
        return np.zeros(len(ids), dtype=bool)
    threshold = int(round(keep_rate * 10000))
    hashes = pd.util.hash_array(ids.astype(str).to_numpy(), hash_key=f"{seed:016d}")
    return (hashes % 10000) < threshold


@dataclass
class LogServiceFeatures:
    log_score: float = 0.0
    novelty_rate: float = 0.0
    error_burst: float = 0.0
    volume_shift: float = 0.0
    first_error_onset: float = 1e9
    top_template: str = "-"


@dataclass
class TraceServiceFeatures:
    trace_score: float = 0.0
    excl_latency_z: float = 0.0
    status_error_burst: float = 0.0
    first_error_onset: float = 1e9
    top_operation: str = "-"


@dataclass
class MultimodalScoreResult:
    scores: dict[str, float]
    metric_scores: dict[str, float]
    trace_scores: dict[str, float]
    log_scores: dict[str, float]
    modality_mask: str
    top_metric: dict[str, str]
    top_operation: dict[str, str]
    top_log_template: dict[str, str]
    symptom_ratio: dict[str, float]
    family_probs: dict[str, dict[str, float]] = field(default_factory=dict)
    latency_ms: float = 0.0


def extract_log_features(
    log_source: Path | pd.DataFrame | None,
    candidate_services: Set[str],
    inject_time: int,
    window_seconds: int = 300,
    log_keep_rate: float = 1.0,
    seed: int = 42,
) -> dict[str, LogServiceFeatures]:
    """Extract Drain-lite template novelty and error burst features per service."""
    out = {s: LogServiceFeatures() for s in candidate_services}
    if log_source is None:
        return out
    if isinstance(log_source, Path):
        if not log_source.exists():
            return out
        df = pq.read_table(log_source, columns=["timestamp", "container_name", "message"]).to_pandas()
    else:
        df = log_source

    if df.empty or log_keep_rate <= 0.0:
        return out

    if log_keep_rate < 1.0 - 1e-9:
        rng = np.random.default_rng(seed)
        mask = rng.random(len(df)) < log_keep_rate
        df = df.iloc[mask]
        if df.empty:
            return out

    ts = pd.to_numeric(df["timestamp"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
    # Handle millisecond timestamps if any
    if len(ts) > 0 and np.max(ts) > 10**11:
        ts = ts // 1000

    pre_mask = (ts >= inject_time - 3 * window_seconds) & (ts < inject_time)
    post_mask = (ts >= inject_time) & (ts <= inject_time + window_seconds)
    if int(np.sum(pre_mask)) < 5:
        pre_mask = ts < inject_time
    if int(np.sum(post_mask)) < 5:
        post_mask = ts >= inject_time

    dur_pre = max(float(inject_time - np.min(ts[pre_mask])) if np.any(pre_mask) else window_seconds, 1.0)
    dur_post = max(float(np.max(ts[post_mask]) - inject_time) if np.any(post_mask) else window_seconds, 1.0)

    containers = df["container_name"].astype(str).to_numpy()
    messages = df["message"].astype(str).to_numpy()
    is_err = np.array([bool(_RE_ERR.search(m)) for m in messages], dtype=bool)

    svc_map: dict[str, str] = {}
    for c in np.unique(containers):
        norm = normalize_service_name(c, candidate_services)
        if norm in candidate_services:
            svc_map[c] = norm

    for raw_c, norm_s in svc_map.items():
        c_mask = containers == raw_c
        c_pre = c_mask & pre_mask
        c_post = c_mask & post_mask
        n_pre = int(np.sum(c_pre))
        n_post = int(np.sum(c_post))
        if n_post == 0 and n_pre == 0:
            continue

        pre_msgs = messages[c_pre]
        post_msgs = messages[c_post]
        pre_err = int(np.sum(is_err[c_pre]))
        post_err = int(np.sum(is_err[c_post]))

        pre_templates = {mask_log_template(m) for m in pre_msgs}
        novel_counts: dict[str, int] = {}
        err_templates: dict[str, int] = {}
        n_novel = 0
        n_err_novel = 0
        post_ts = ts[c_post]
        post_err_flags = is_err[c_post]
        first_onset = 1e9

        for idx, m in enumerate(post_msgs):
            tmpl = mask_log_template(m)
            is_new = tmpl not in pre_templates
            if is_new:
                n_novel += 1
                novel_counts[tmpl] = novel_counts.get(tmpl, 0) + 1
                if post_err_flags[idx]:
                    n_err_novel += 1
            if post_err_flags[idx]:
                err_templates[tmpl] = err_templates.get(tmpl, 0) + 1
            if is_new or post_err_flags[idx]:
                t_rel = float(post_ts[idx] - inject_time)
                if t_rel < first_onset:
                    first_onset = t_rel

        novelty_rate = float(n_novel / max(n_post, 1))
        err_novel_boost = 1.0 + 1.5 * np.log1p(n_err_novel)
        novel_score = (
            novelty_rate * np.log1p(n_novel) * (1.0 + 0.35 * min(len(novel_counts), 25)) * err_novel_boost
        )

        rate_pre_err = pre_err / dur_pre
        rate_post_err = post_err / dur_post
        err_ratio = (rate_post_err + 1e-3) / (rate_pre_err + 1e-3)
        excess_err = max(0.0, post_err - pre_err * (dur_post / dur_pre))
        err_burst = float(np.log1p(err_ratio) * np.log1p(excess_err))

        vol_pre = n_pre / dur_pre
        vol_post = n_post / dur_post
        vol_shift = float(abs(vol_post - vol_pre) / max(vol_pre, 0.05))
        vol_score = float(np.clip(np.log1p(vol_shift), 0.0, 10.0))

        # Combine into bounded log anomaly score aligned with metric z-score scale
        log_score = float(np.clip(2.8 * novel_score + 2.4 * err_burst + 0.5 * vol_score, 0.0, 220.0))

        top_tmpl = "-"
        if err_templates:
            top_tmpl = max(err_templates.items(), key=lambda kv: kv[1])[0]
        elif novel_counts:
            top_tmpl = max(novel_counts.items(), key=lambda kv: kv[1])[0]

        cur = out[norm_s]
        if log_score >= cur.log_score:
            out[norm_s] = LogServiceFeatures(
                log_score=log_score,
                novelty_rate=novelty_rate,
                error_burst=err_burst,
                volume_shift=vol_shift,
                first_error_onset=first_onset,
                top_template=top_tmpl,
            )
    return out


def extract_trace_features(
    trace_source: Path | pd.DataFrame | None,
    candidate_services: Set[str],
    inject_time: int,
    window_seconds: int = 300,
    trace_sample_rate: float = 1.0,
    seed: int = 42,
) -> tuple[dict[str, TraceServiceFeatures], dict[tuple[str, str], float]]:
    """Extract child-deconfounded exclusive span duration and error bursts."""
    out = {s: TraceServiceFeatures() for s in candidate_services}
    edges: dict[tuple[str, str], float] = {}
    if trace_source is None:
        return out, edges

    cols = [
        "traceID",
        "spanID",
        "parentSpanID",
        "serviceName",
        "operationName",
        "startTimeMillis",
        "duration",
        "statusCode",
    ]
    if isinstance(trace_source, Path):
        if not trace_source.exists():
            return out, edges
        pf = pq.ParquetFile(trace_source)
        avail = [c for c in cols if c in pf.schema_arrow.names]
        df = pf.read(columns=avail).to_pandas()
    else:
        avail = [c for c in cols if c in trace_source.columns]
        df = trace_source[avail].copy()

    if df.empty or trace_sample_rate <= 0.0:
        return out, edges

    if trace_sample_rate < 1.0 - 1e-9 and "traceID" in df.columns:
        keep_mask = _deterministic_keep_mask(df["traceID"], trace_sample_rate, seed=seed)
        df = df.iloc[keep_mask]
        if df.empty:
            return out, edges

    if "startTimeMillis" in df.columns:
        t_ms = pd.to_numeric(df["startTimeMillis"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
        t_sec = t_ms // 1000
    else:
        t_sec = np.full(len(df), inject_time, dtype=np.int64)

    df = df.assign(_t_sec=t_sec)
    df["service_norm"] = (
        df["serviceName"].astype(str).map(lambda s: normalize_service_name(s, candidate_services))
    )

    # Build caller-callee edges and direct-child exclusive duration
    span_to_svc = dict(zip(df["spanID"].astype(str), df["service_norm"], strict=False))
    has_parent = df["parentSpanID"].notna() & (df["parentSpanID"].astype(str) != "")
    parent_ids = df.loc[has_parent, "parentSpanID"].astype(str)
    child_svcs = df.loc[has_parent, "service_norm"]

    edge_counts: dict[tuple[str, str], int] = {}
    out_totals: dict[str, int] = {}
    for pid, csvc in zip(parent_ids, child_svcs, strict=False):
        psvc = span_to_svc.get(pid)
        if psvc and psvc != csvc:
            edge_counts[(psvc, csvc)] = edge_counts.get((psvc, csvc), 0) + 1
            out_totals[psvc] = out_totals.get(psvc, 0) + 1
    edges = {(u, v): cnt / max(out_totals[u], 1) for (u, v), cnt in edge_counts.items()}

    # Child-deconfounded exclusive duration: duration - capped sum of direct children
    dur = pd.to_numeric(df["duration"], errors="coerce").fillna(0.0).clip(lower=0.0)
    df = df.assign(_dur=dur)
    child_sum = df.loc[has_parent].groupby(df.loc[has_parent, "parentSpanID"].astype(str))["_dur"].sum()
    df["_child_dur"] = df["spanID"].astype(str).map(child_sum).fillna(0.0)
    df["_excl_dur"] = np.maximum(0.0, df["_dur"] - np.minimum(df["_dur"], df["_child_dur"]))

    # Status error flag and child-error propagation deconfounding
    if "statusCode" in df.columns:
        sc = pd.to_numeric(df["statusCode"], errors="coerce")
        is_bad = sc.notna() & (~sc.isin(list(_OK_STATUS_CODES)))
    else:
        is_bad = pd.Series(False, index=df.index)
    df["_is_bad"] = is_bad
    child_bad = df.loc[has_parent].groupby(df.loc[has_parent, "parentSpanID"].astype(str))["_is_bad"].any()
    df["_child_bad"] = (
        df["spanID"].astype(str).map(child_bad).astype("boolean").fillna(False).to_numpy(dtype=bool)
    )
    # Local error = span failed AND no direct child failed (eliminates upstream cascade)
    df["_local_bad"] = df["_is_bad"] & (~df["_child_bad"])

    pre_df = df[(df["_t_sec"] >= inject_time - 3 * window_seconds) & (df["_t_sec"] < inject_time)]
    post_df = df[(df["_t_sec"] >= inject_time) & (df["_t_sec"] <= inject_time + window_seconds)]
    if len(pre_df) < 10:
        pre_df = df[df["_t_sec"] < inject_time]
    if len(post_df) < 10:
        post_df = df[df["_t_sec"] >= inject_time]

    dur_pre = max(float(inject_time - pre_df["_t_sec"].min()) if len(pre_df) else window_seconds, 1.0)
    dur_post = max(float(post_df["_t_sec"].max() - inject_time) if len(post_df) else window_seconds, 1.0)

    has_op = "operationName" in df.columns
    for svc in candidate_services:
        s_pre = pre_df[pre_df["service_norm"] == svc]
        s_post = post_df[post_df["service_norm"] == svc]
        if len(s_post) == 0:
            continue

        # Operation-level exclusive latency shift (falls back to service-level if op missing)
        max_op_z = 0.0
        top_op = "-"
        if has_op and len(s_pre) >= 5:
            pre_groups = dict(tuple(s_pre.groupby("operationName")))
            for op, op_post in s_post.groupby("operationName"):
                op_pre = pre_groups.get(op)
                if op_pre is None or len(op_pre) < 3 or len(op_post) < 2:
                    continue
                p_vals = op_pre["_excl_dur"].to_numpy(dtype=float)
                q_vals = op_post["_excl_dur"].to_numpy(dtype=float)
                q10, q25, q50, q75, q90 = np.percentile(p_vals, [10, 25, 50, 75, 90])
                trimmed = p_vals[(p_vals >= q10) & (p_vals <= q90)]
                trim_sd = float(np.std(trimmed)) if (q90 > q10 and len(trimmed) > 1) else 0.0
                scale = max(
                    (q75 - q25) / 1.349,
                    (q90 - q10) / 2.563,
                    trim_sd,
                    0.15 * abs(float(q50)),
                    200.0,
                )
                q50_post, q90_post = np.percentile(q_vals, [50, 90])
                z_op = (
                    0.5 * max(0.0, float(q50_post - q50)) / scale
                    + 0.5 * max(0.0, float(q90_post - q90)) / scale
                )
                if z_op > max_op_z:
                    max_op_z = float(z_op)
                    top_op = str(op)
        elif len(s_pre) >= 5:
            p_vals = s_pre["_excl_dur"].to_numpy(dtype=float)
            q_vals = s_post["_excl_dur"].to_numpy(dtype=float)
            q10, q25, q50, q75, q90 = np.percentile(p_vals, [10, 25, 50, 75, 90])
            trimmed = p_vals[(p_vals >= q10) & (p_vals <= q90)]
            trim_sd = float(np.std(trimmed)) if (q90 > q10 and len(trimmed) > 1) else 0.0
            scale = max(
                (q75 - q25) / 1.349,
                (q90 - q10) / 2.563,
                trim_sd,
                0.15 * abs(float(q50)),
                200.0,
            )
            q50_post, q90_post = np.percentile(q_vals, [50, 90])
            max_op_z = float(
                0.5 * max(0.0, float(q50_post - q50)) / scale
                + 0.5 * max(0.0, float(q90_post - q90)) / scale
            )

        max_op_z = float(np.clip(max_op_z, 0.0, 120.0))

        # Local (child-deconfounded) status error burst
        pre_bad = int(s_pre["_local_bad"].sum())
        post_bad = int(s_post["_local_bad"].sum())
        rate_pre_bad = pre_bad / dur_pre
        rate_post_bad = post_bad / dur_post
        err_ratio = (rate_post_bad + 1e-3) / (rate_pre_bad + 1e-3)
        excess_bad = max(0.0, post_bad - pre_bad * (dur_post / dur_pre))
        err_burst = float(np.clip(np.log1p(err_ratio) * np.log1p(excess_bad), 0.0, 60.0))

        bad_rows = s_post[s_post["_local_bad"]]
        first_onset = float(bad_rows["_t_sec"].min() - inject_time) if len(bad_rows) > 0 else 1e9
        if top_op == "-" and len(bad_rows) > 0 and has_op:
            top_op = str(bad_rows["operationName"].mode().iloc[0])

        trace_score = float(np.clip(1.6 * max_op_z + 2.6 * err_burst, 0.0, 220.0))
        out[svc] = TraceServiceFeatures(
            trace_score=trace_score,
            excl_latency_z=max_op_z,
            status_error_burst=err_burst,
            first_error_onset=first_onset,
            top_operation=top_op,
        )

    return out, edges


def estimate_fault_family_probs(
    metrics_df: pd.DataFrame,
    services: Set[str],
    inject_time: int,
    trace_feats: Mapping[str, TraceServiceFeatures],
    log_feats: Mapping[str, LogServiceFeatures],
    window_seconds: int = 300,
) -> dict[str, dict[str, float]]:
    """Estimate P(fault_family | X, service) from modality & resource signatures."""
    pre, post, _ = prepare_telemetry_windows(
        metrics_df, inject_time=inject_time, window_seconds=window_seconds
    )

    # Per-service max z-score by resource category
    cat_z: dict[str, dict[str, float]] = {
        s: {"Compute": 0.0, "Storage": 0.0, "Network": 0.0, "Socket": 0.0, "Application": 0.0}
        for s in services
    }

    for col in pre.columns:
        svc, mtype = parse_service_and_metric(col, services)
        if svc is None or svc not in services:
            continue
        xp = pre[col].to_numpy(dtype=float)
        xq = post[col].to_numpy(dtype=float)
        if len(xp) == 0 or len(xq) == 0:
            continue
        if float(np.max(xp)) == float(np.min(xp)) and float(np.max(xq)) == float(np.min(xq)):
            continue
        mu = float(np.mean(xp))
        sd = float(np.std(xp))
        q90, q75, q25, q10 = np.percentile(xp, [90, 75, 25, 10])
        scale = max((q75 - q25) / 1.349, (q90 - q10) / 2.563, 0.5 * sd, 1e-3 * abs(mu) + 1e-6)
        z = float(
            np.clip(
                (0.5 * abs(float(np.mean(xq)) - mu) + 0.5 * abs(float(np.percentile(xq, 90)) - q90))
                / scale,
                0.0,
                100.0,
            )
        )
        m_low = mtype.lower()
        if m_low in {"cpu", "mem", "load"}:
            cat_z[svc]["Compute"] = max(cat_z[svc]["Compute"], z)
        elif m_low in {"disk", "diskio"}:
            cat_z[svc]["Storage"] = max(cat_z[svc]["Storage"], z)
        elif m_low == "socket":
            cat_z[svc]["Socket"] = max(cat_z[svc]["Socket"], z)
        elif m_low in {"latency", "latency-50", "latency-90", "error"} or m_low not in RESOURCE_SUFFIXES:
            cat_z[svc]["Network"] = max(cat_z[svc]["Network"], 0.7 * z)

    out_probs: dict[str, dict[str, float]] = {}
    for svc in services:
        cz = cat_z[svc]
        tf = trace_feats.get(svc, TraceServiceFeatures())
        lf = log_feats.get(svc, LogServiceFeatures())

        # Application / code-bug signal: log novelty + local trace error + exclusive latency
        res_peak = max(cz["Compute"], cz["Storage"], cz["Socket"])
        app_raw = 1.4 * lf.log_score + 1.2 * tf.status_error_burst + 0.6 * tf.excl_latency_z
        if res_peak < 4.0 and (lf.novelty_rate > 0.05 or tf.status_error_burst > 0.5):
            app_raw *= 1.35
        cz["Application"] = float(app_raw)

        # Softmax over 5 fault families
        logits = np.array([np.log1p(max(cz[f], 0.0)) for f in FAULT_FAMILIES], dtype=float)
        logits = np.clip(1.6 * (logits - float(np.max(logits))), -30.0, 0.0)
        exp_l = np.exp(logits)
        probs = exp_l / float(np.sum(exp_l))
        out_probs[svc] = dict(zip(FAULT_FAMILIES, (float(p) for p in probs), strict=True))
    return out_probs


def score_multimodal_incident(
    metrics_df: pd.DataFrame,
    inject_time: int | None = None,
    traces_source: Path | pd.DataFrame | None = None,
    logs_source: Path | pd.DataFrame | None = None,
    known_services: Set[str] | None = None,
    window_seconds: int = 300,
    trace_sample_rate: float = 1.0,
    log_keep_rate: float = 1.0,
    seed: int = 42,
) -> MultimodalScoreResult:
    """Compute M2-Topo-Hybrid scores fusing metrics, deconfounded traces, and Drain-lite logs."""
    t0 = time.perf_counter()
    services = infer_candidate_services(metrics_df, known_services)
    _, _, resolved_inj = prepare_telemetry_windows(
        metrics_df, inject_time=inject_time, window_seconds=window_seconds
    )

    has_traces = traces_source is not None and (
        (isinstance(traces_source, Path) and traces_source.exists())
        or (isinstance(traces_source, pd.DataFrame) and not traces_source.empty)
    )
    has_logs = logs_source is not None and (
        (isinstance(logs_source, Path) and logs_source.exists())
        or (isinstance(logs_source, pd.DataFrame) and not logs_source.empty)
    )

    trace_feats, trace_edges = extract_trace_features(
        traces_source if has_traces else None,
        services,
        inject_time=resolved_inj,
        window_seconds=window_seconds,
        trace_sample_rate=trace_sample_rate,
        seed=seed,
    )
    log_feats = extract_log_features(
        logs_source if has_logs else None,
        services,
        inject_time=resolved_inj,
        window_seconds=window_seconds,
        log_keep_rate=log_keep_rate,
        seed=seed,
    )

    metric_res = score_all_methods(
        metrics_df,
        inject_time=resolved_inj,
        known_services=services,
        trace_edges=trace_edges if trace_edges else None,
        window_seconds=window_seconds,
    )["topo_hybrid"]

    m_scores = metric_res.scores
    t_scores = {s: trace_feats[s].trace_score for s in services}
    l_scores = {s: log_feats[s].log_score for s in services}

    # Determine observed modality availability mask from stream presence
    has_t_stream = has_traces and trace_sample_rate > 0.0
    has_l_stream = has_logs and log_keep_rate > 0.0
    if has_t_stream and has_l_stream:
        modality_mask = "M+L+T"
    elif has_l_stream:
        modality_mask = "M+L"
    elif has_t_stream:
        modality_mask = "M+T"
    else:
        modality_mask = "M"

    # Normalize auxiliary modalities relative to metric scale so fusion is scale-consistent
    m_peak = max(max(m_scores.values(), default=1.0), 1.0)
    fused: dict[str, float] = {}
    for s in services:
        # When metric signal is muted (common in RE3 code-level faults), trace/log signals dominate
        fused[s] = float(m_scores[s] + 0.55 * t_scores[s] + 0.50 * l_scores[s])

    # Cross-modal caller-callee attenuation using trace_edges and onset precedence
    if trace_edges:
        for (u, v), w in trace_edges.items():
            if u in services and v in services and u != v:
                rho_u = metric_res.symptom_ratio.get(u, 0.0)
                if rho_u > 0.60 and fused[v] > 4.0 and fused[u] > 4.0:
                    if trace_feats[v].trace_score > trace_feats[u].trace_score or (
                        log_feats[v].log_score > log_feats[u].log_score
                    ):
                        att = min(0.25, 0.20 * w * rho_u)
                        fused[u] *= 1.0 - att
                        fused[v] *= 1.0 + 0.08 * w

    # Ensure positive baseline if metric peak was small
    if m_peak < 1.0 and max(fused.values(), default=0.0) == 0.0:
        fused = dict(m_scores)

    family_probs = estimate_fault_family_probs(
        metrics_df,
        services,
        inject_time=resolved_inj,
        trace_feats=trace_feats,
        log_feats=log_feats,
        window_seconds=window_seconds,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return MultimodalScoreResult(
        scores=fused,
        metric_scores=dict(m_scores),
        trace_scores=t_scores,
        log_scores=l_scores,
        modality_mask=modality_mask,
        top_metric=dict(metric_res.top_metric),
        top_operation={s: trace_feats[s].top_operation for s in services},
        top_log_template={s: log_feats[s].top_template for s in services},
        symptom_ratio=dict(metric_res.symptom_ratio),
        family_probs=family_probs,
        latency_ms=elapsed_ms,
    )
