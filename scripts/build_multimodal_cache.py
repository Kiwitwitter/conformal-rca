"""Stream-extract compact multimodal features across all 735 RCAEval cases (parallelized)."""

from __future__ import annotations

import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from conformal_rca.multimodal import (  # noqa: E402
    FAULT_TO_FAMILY,
    extract_log_features,
    extract_trace_features,
    score_multimodal_incident,
)
from conformal_rca.scorers import (  # noqa: E402
    infer_candidate_services,
    prepare_telemetry_windows,
    score_all_methods,
)

DATA_DIR = Path(os.environ.get("RCAEVAL_DATA_DIR", ROOT / "data" / "rcaeval"))
OUT_PATH = ROOT / "results" / "multimodal_features_735.json.gz"

TRACE_RATES = (0.01, 0.05, 0.10, 0.25)
LOG_RATES = (0.05, 0.20, 0.50)


def process_one_case(row_dict: dict[str, object]) -> dict[str, object]:
    case_name = str(row_dict["case"])
    cdir = DATA_DIR / case_name
    metrics_path = cdir / "metrics.parquet"
    traces_path = cdir / "traces.parquet"
    logs_path = cdir / "logs.parquet"
    inj_path = cdir / "inject_time.txt"

    inj = (
        int(inj_path.read_text(encoding="utf-8").strip())
        if inj_path.exists()
        else int(str(row_dict["inject_time"]))
    )
    mdf = pq.read_table(metrics_path).to_pandas()
    services = infer_candidate_services(mdf)
    _, _, resolved_inj = prepare_telemetry_windows(mdf, inject_time=inj)

    trace_cols = [
        "traceID",
        "spanID",
        "parentSpanID",
        "serviceName",
        "operationName",
        "startTimeMillis",
        "duration",
        "statusCode",
    ]
    trace_df = None
    if traces_path.exists():
        pf = pq.ParquetFile(traces_path)
        avail = [c for c in trace_cols if c in pf.schema_arrow.names]
        t_raw = pf.read(columns=avail).to_pandas()
        if "startTimeMillis" in t_raw.columns and len(t_raw) > 500:
            t_sec = pd.to_numeric(t_raw["startTimeMillis"], errors="coerce").fillna(0) // 1000
            win = (t_sec >= resolved_inj - 900) & (t_sec <= resolved_inj + 300)
            if int(win.sum()) >= 50:
                t_raw = t_raw.loc[win].reset_index(drop=True)
        trace_df = t_raw

    log_df = None
    if logs_path.exists():
        l_raw = pq.read_table(logs_path, columns=["timestamp", "container_name", "message"]).to_pandas()
        if len(l_raw) > 500:
            ts = pd.to_numeric(l_raw["timestamp"], errors="coerce").fillna(0)
            if len(ts) > 0 and ts.max() > 10**11:
                ts = ts // 1000
            win = (ts >= resolved_inj - 900) & (ts <= resolved_inj + 300)
            if int(win.sum()) >= 50:
                l_raw = l_raw.loc[win].reset_index(drop=True)
        log_df = l_raw

    mm_res = score_multimodal_incident(
        mdf,
        inject_time=resolved_inj,
        traces_source=trace_df,
        logs_source=log_df,
        known_services=services,
    )
    base_res = score_all_methods(mdf, inject_time=resolved_inj, known_services=services)

    # Pre-extract full log_feats once so trace-rate sweep doesn't re-parse logs 4 times
    full_lf = (
        extract_log_features(log_df, services, inject_time=resolved_inj, log_keep_rate=1.0, seed=2026)
        if log_df is not None
        else None
    )

    def _fuse_scores(
        m_sc: dict[str, float],
        rho_map: dict[str, float],
        tf_map: dict[str, object],
        lf_map: dict[str, object] | None,
        edges: dict[tuple[str, str], float],
    ) -> dict[str, float]:
        fused_sub: dict[str, float] = {}
        for s in services:
            t_val = getattr(tf_map[s], "trace_score", 0.0) if s in tf_map else 0.0
            l_val = getattr(lf_map[s], "log_score", 0.0) if (lf_map and s in lf_map) else 0.0
            fused_sub[s] = float(m_sc[s] + 0.55 * t_val + 0.50 * l_val)
        if edges:
            for (u, v), w in edges.items():
                if u in services and v in services and u != v:
                    rho_u = rho_map.get(u, 0.0)
                    if rho_u > 0.60 and fused_sub[v] > 4.0 and fused_sub[u] > 4.0:
                        tu = getattr(tf_map[u], "trace_score", 0.0)
                        tv = getattr(tf_map[v], "trace_score", 0.0)
                        lu = getattr(lf_map[u], "log_score", 0.0) if lf_map else 0.0
                        lv = getattr(lf_map[v], "log_score", 0.0) if lf_map else 0.0
                        if tv > tu or lv > lu:
                            att = min(0.25, 0.20 * w * rho_u)
                            fused_sub[u] *= 1.0 - att
                            fused_sub[v] *= 1.0 + 0.08 * w
        return {s: round(fused_sub[s], 4) for s in services}

    trace_rate_scores: dict[str, dict[str, float]] = {}
    if trace_df is not None:
        for rate in TRACE_RATES:
            tf, edges_sub = extract_trace_features(
                trace_df,
                services,
                inject_time=resolved_inj,
                trace_sample_rate=rate,
                seed=2026,
            )
            m_sub = score_all_methods(
                mdf,
                inject_time=resolved_inj,
                known_services=services,
                trace_edges=edges_sub if edges_sub else None,
            )["topo_hybrid"]
            trace_rate_scores[str(rate)] = _fuse_scores(
                m_sub.scores, m_sub.symptom_ratio, tf, full_lf, edges_sub
            )

    log_rate_scores: dict[str, dict[str, float]] = {}
    if log_df is not None:
        full_tf, full_edges = (
            extract_trace_features(
                trace_df, services, inject_time=resolved_inj, trace_sample_rate=1.0, seed=2026
            )
            if trace_df is not None
            else ({s: None for s in services}, {})
        )
        for rate in LOG_RATES:
            lf = extract_log_features(
                log_df,
                services,
                inject_time=resolved_inj,
                log_keep_rate=rate,
                seed=2026,
            )
            log_rate_scores[str(rate)] = _fuse_scores(
                mm_res.metric_scores, mm_res.symptom_ratio, full_tf, lf, full_edges
            )

    fault = str(row_dict["fault"])
    return {
        "case": case_name,
        "dataset": str(row_dict["dataset"]),
        "suite": str(row_dict["suite"]),
        "system": str(row_dict["system"]),
        "root_cause": str(row_dict["root_cause_service"]),
        "fault": fault,
        "fault_family": FAULT_TO_FAMILY.get(fault, "Application"),
        "inject_time": resolved_inj,
        "n_services": len(services),
        "modality_mask": mm_res.modality_mask,
        "has_logs": bool(logs_path.exists()),
        "has_traces": bool(traces_path.exists()),
        "scores": {
            "nsigma": {s: round(v, 4) for s, v in base_res["nsigma"].scores.items()},
            "baro": {s: round(v, 4) for s, v in base_res["baro"].scores.items()},
            "microrca": {s: round(v, 4) for s, v in base_res["microrca"].scores.items()},
            "topo_hybrid": {s: round(v, 4) for s, v in base_res["topo_hybrid"].scores.items()},
            "topo_hybrid_graph": {s: round(v, 4) for s, v in mm_res.metric_scores.items()},
            "m2_topo_hybrid": {s: round(v, 4) for s, v in mm_res.scores.items()},
            "trace_only": {s: round(v, 4) for s, v in mm_res.trace_scores.items()},
            "log_only": {s: round(v, 4) for s, v in mm_res.log_scores.items()},
        },
        "trace_rate_scores": trace_rate_scores,
        "log_rate_scores": log_rate_scores,
        "family_probs": {
            s: {f: round(p, 5) for f, p in fp.items()} for s, fp in mm_res.family_probs.items()
        },
        "latency_ms": round(mm_res.latency_ms, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    cases_df = pd.read_parquet(DATA_DIR / "cases.parquet")
    rows = cases_df.to_dict(orient="records")
    records: list[dict[str, object]] = []

    with ProcessPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(process_one_case, r): i for i, r in enumerate(rows)}
        done = 0
        for fut in as_completed(futures):
            records.append(fut.result())
            done += 1
            if done % 75 == 0 or done == len(rows):
                print(f"[{done}/{len(rows)}] elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    records.sort(key=lambda r: str(r["case"]))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT_PATH, "wt", encoding="utf-8") as fh:
        json.dump(records, fh)

    size_mb = OUT_PATH.stat().st_size / (1024**2)
    print(
        f"Saved {len(records)} cases to {OUT_PATH} ({size_mb:.2f} MiB) in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
