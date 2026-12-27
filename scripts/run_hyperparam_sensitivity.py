"""Hyperparameter sensitivity audit for Topo-Hybrid and Split Conformal-RCA across 645 RCAEval cases."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from conformal_rca.conformal import SplitConformalCalibrator, scores_to_probs  # noqa: E402
from conformal_rca.scorers import (  # noqa: E402
    RESOURCE_SUFFIXES,
    extract_trace_call_graph,
    infer_candidate_services,
    normalize_service_name,
    parse_service_and_metric,
    prepare_telemetry_windows,
)

DATA_DIR = Path(os.environ.get("RCAEVAL_DATA_DIR", ROOT / "data" / "rcaeval"))
OUT_PATH = ROOT / "results" / "hyperparam_sensitivity.json"
SUITES = ["RE1-OB", "RE1-SS", "RE1-TT", "RE2-OB", "RE2-SS", "RE2-TT"]


def precompute_case_features() -> list[dict[str, Any]]:
    cases_df = pd.read_parquet(DATA_DIR / "cases.parquet")
    sub_cases = cases_df[cases_df["dataset"].isin(SUITES)].copy()

    ds_services: dict[str, set[str]] = {}
    for ds in SUITES:
        ds_rows = sub_cases[sub_cases["dataset"] == ds]
        known_rc = set(ds_rows["root_cause_service"].unique())
        sample_df = pd.read_parquet(DATA_DIR / ds_rows.iloc[0]["case"] / "metrics.parquet")
        ds_services[ds] = infer_candidate_services(sample_df, known_rc)

    trace_ob = extract_trace_call_graph(sorted(DATA_DIR.glob("re2ob_*/traces.parquet"))[:12])
    trace_tt = extract_trace_call_graph(sorted(DATA_DIR.glob("re2tt_*/traces.parquet"))[:10])

    cached: list[dict[str, Any]] = []
    for _, row in sub_cases.iterrows():
        c_name = str(row["case"])
        ds = str(row["dataset"])
        services = ds_services[ds]
        df = pd.read_parquet(DATA_DIR / c_name / "metrics.parquet")
        inj = int(row["inject_time"])
        t_graph = trace_ob if ds == "RE2-OB" else (trace_tt if ds == "RE2-TT" else None)

        pre, post, _ = prepare_telemetry_windows(df, inject_time=inj, window_seconds=300)
        col_shifts: list[tuple[str, str, float, float, float]] = []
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
            if (
                float(np.max(xp)) == float(np.min(xp))
                and float(np.max(xq)) == float(np.min(xq))
                and float(xp[0]) == float(xq[0])
            ):
                continue

            mu = float(np.mean(xp))
            sd = float(np.std(xp))
            q90, q75, q50, q25, q10 = np.percentile(xp, [90, 75, 50, 25, 10])
            iqr = float(q75 - q25)
            idr = float(q90 - q10) / 2.563
            trimmed = xp[(xp >= q10) & (xp <= q90)]
            trimmed_sd = float(np.std(trimmed)) if (q90 > q10 and len(trimmed) > 1) else sd
            robust_scale = max(iqr / 1.349, idr, trimmed_sd, 0.5 * sd, 1e-3 * abs(mu) + 1e-6)

            mean_shift = abs(float(np.mean(xq)) - mu) / robust_scale
            tail_shift = abs(float(np.percentile(xq, 90)) - float(q90)) / robust_scale
            peak_shift = max(0.0, float(np.percentile(xq, 98)) - float(q90)) / robust_scale
            col_shifts.append((svc, mtype, mean_shift, tail_shift, peak_shift))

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

        norm_edges: dict[tuple[str, str], float] = {}
        if t_graph:
            for (u, v), w in t_graph.items():
                un = normalize_service_name(u, services)
                vn = normalize_service_name(v, services)
                if un in services and vn in services and un != vn:
                    norm_edges[(un, vn)] = max(norm_edges.get((un, vn), 0.0), float(w))

        lag_corrs: dict[tuple[str, str], float] = {}
        for u, su in svc_rpc_series.items():
            for v, sv in svc_max_series.items():
                if u == v or svc_onset[v] >= svc_onset[u]:
                    continue
                m_len = min(len(su), len(sv))
                if (
                    m_len > 10
                    and float(np.std(sv[: m_len - 1])) > 1e-6
                    and float(np.std(su[1:m_len])) > 1e-6
                ):
                    c_lag = float(np.corrcoef(np.abs(sv[: m_len - 1]), np.abs(su[1:m_len]))[0, 1])
                    if c_lag > 0.60:
                        lag_corrs[(u, v)] = c_lag

        cached.append(
            {
                "case": c_name,
                "dataset": ds,
                "services": sorted(services),
                "n_services": len(services),
                "root_cause": str(row["root_cause_service"]),
                "col_shifts": col_shifts,
                "svc_onset": svc_onset,
                "norm_edges": norm_edges,
                "lag_corrs": lag_corrs,
            }
        )
    return cached


def score_case_with_params(
    item: dict[str, Any],
    w_mean: float,
    w_tail: float,
    w_peak: float,
    eta_max: float,
    eta_scale: float,
    beta: float,
) -> tuple[dict[str, float], dict[str, float]]:
    services = item["services"]
    hyb_all: dict[str, list[float]] = {s: [] for s in services}
    hyb_res: dict[str, list[float]] = {s: [] for s in services}
    hyb_rpc: dict[str, list[float]] = {s: [] for s in services}

    wl_mean = w_mean * (0.30 / 0.45)
    wl_tail = w_tail * (0.15 / 0.35)

    for svc, mtype, mean_s, tail_s, peak_s in item["col_shifts"]:
        if mtype == "workload":
            z_hyb = wl_mean * mean_s + wl_tail * tail_s
        else:
            z_hyb = w_mean * mean_s + w_tail * tail_s + w_peak * peak_s
        z_hyb = float(np.clip(z_hyb, 0.0, 500.0))
        hyb_all[svc].append(z_hyb)
        if mtype in RESOURCE_SUFFIXES:
            hyb_res[svc].append(z_hyb)
        else:
            hyb_rpc[svc].append(z_hyb)

    base_hyb = {
        s: float(np.max(v) + 0.15 * np.mean(sorted(v, reverse=True)[:2])) if v else 0.0
        for s, v in hyb_all.items()
    }
    topo_scores = dict(base_hyb)
    res_max = {s: float(np.max(v)) if v else 0.0 for s, v in hyb_res.items()}
    rpc_max = {s: float(np.max(v)) if v else 0.0 for s, v in hyb_rpc.items()}
    rho = {s: float(rpc_max[s] / (res_max[s] + rpc_max[s] + 1e-6)) for s in services}
    svc_onset = item["svc_onset"]

    slope = 0.24 * eta_scale
    fallback_att = 0.16 * eta_scale

    if item["norm_edges"]:
        for (u, v), w in item["norm_edges"].items():
            if base_hyb[v] > 3.5 and base_hyb[u] > 3.5 and rho[u] > 0.65 and svc_onset[v] <= svc_onset[u]:
                att = min(eta_max, slope * rho[u] * w * min(base_hyb[v] / (base_hyb[u] + 1e-6), 1.5))
                topo_scores[u] *= 1.0 - att
                topo_scores[v] *= 1.0 + 0.08 * eta_scale * w * rho[u]

    top_active = [s for s, sc in sorted(base_hyb.items(), key=lambda kv: (-kv[1], kv[0]))[:6] if sc > 4.0]
    for u in top_active:
        if rho[u] <= 0.72:
            continue
        for v in top_active:
            if u == v:
                continue
            if (u, v) in item["lag_corrs"] and res_max[v] > res_max[u]:
                topo_scores[u] *= 1.0 - min(eta_max, fallback_att * rho[u])
                topo_scores[v] *= 1.0 + 0.05 * eta_scale

    probs = scores_to_probs(topo_scores, temperature=beta)
    return topo_scores, probs


def evaluate_configuration(
    cached: list[dict[str, Any]],
    cfg: dict[str, Any],
    n_trials: int = 50,
    seed: int = 2026,
) -> dict[str, Any]:
    scored_recs: list[dict[str, Any]] = []
    ac1_hits: list[float] = []
    ac3_hits: list[float] = []

    for item in cached:
        sc, pr = score_case_with_params(
            item,
            w_mean=cfg["w_mean"],
            w_tail=cfg["w_tail"],
            w_peak=cfg["w_peak"],
            eta_max=cfg["eta_max"],
            eta_scale=cfg["eta_scale"],
            beta=cfg["beta"],
        )
        ordered = [s for s, _ in sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))]
        rc = item["root_cause"]
        rank = ordered.index(rc) + 1 if rc in ordered else 999
        ac1_hits.append(1.0 if rank <= 1 else 0.0)
        ac3_hits.append(1.0 if rank <= 3 else 0.0)
        scored_recs.append(
            {
                "dataset": item["dataset"],
                "n_services": item["n_services"],
                "root_cause": rc,
                "probs": pr,
            }
        )

    alpha_results: dict[str, Any] = {}
    for alpha in (0.10, 0.05):
        per_suite: dict[str, dict[str, float]] = {}
        total_n = len(scored_recs)
        for ds in SUITES:
            sub = [r for r in scored_recs if r["dataset"] == ds]
            rng = np.random.default_rng(seed)
            n = len(sub)
            lac_cov, lac_sz, raps_cov, raps_sz = [], [], [], []
            for _ in range(n_trials):
                idx = rng.permutation(n)
                n_cal = n // 2
                cal = [sub[i] for i in idx[:n_cal]]
                tst = [sub[i] for i in idx[n_cal:]]
                cal_p = [r["probs"] for r in cal]
                cal_y = [r["root_cause"] for r in cal]
                lac_c = SplitConformalCalibrator(alpha=alpha, method="lac").fit(cal_p, cal_y)
                raps_c = SplitConformalCalibrator(alpha=alpha, method="raps", k_reg=2, lambda_reg=0.02).fit(
                    cal_p, cal_y
                )
                for r in tst:
                    sl = lac_c.predict_set(r["probs"], ensure_nonempty=True)
                    sr = raps_c.predict_set(r["probs"], ensure_nonempty=True)
                    lac_cov.append(1.0 if r["root_cause"] in sl else 0.0)
                    lac_sz.append(float(len(sl)))
                    raps_cov.append(1.0 if r["root_cause"] in sr else 0.0)
                    raps_sz.append(float(len(sr)))
            per_suite[ds] = {
                "n_cases": n,
                "lac_coverage": round(float(np.mean(lac_cov)), 4),
                "lac_set_size": round(float(np.mean(lac_sz)), 2),
                "raps_coverage": round(float(np.mean(raps_cov)), 4),
                "raps_set_size": round(float(np.mean(raps_sz)), 2),
            }

        agg_lac_cov = (
            sum(per_suite[ds]["lac_coverage"] * per_suite[ds]["n_cases"] for ds in SUITES) / total_n
        )
        agg_lac_sz = (
            sum(per_suite[ds]["lac_set_size"] * per_suite[ds]["n_cases"] for ds in SUITES) / total_n
        )
        agg_raps_cov = (
            sum(per_suite[ds]["raps_coverage"] * per_suite[ds]["n_cases"] for ds in SUITES) / total_n
        )
        agg_raps_sz = (
            sum(per_suite[ds]["raps_set_size"] * per_suite[ds]["n_cases"] for ds in SUITES) / total_n
        )
        min_suite_lac = min(per_suite[ds]["lac_coverage"] for ds in SUITES)
        min_suite_raps = min(per_suite[ds]["raps_coverage"] for ds in SUITES)

        alpha_results[f"alpha_{alpha:.2f}"] = {
            "target_coverage": round(1.0 - alpha, 4),
            "all_645_lac_coverage": round(agg_lac_cov, 4),
            "all_645_lac_set_size": round(agg_lac_sz, 2),
            "all_645_raps_coverage": round(agg_raps_cov, 4),
            "all_645_raps_set_size": round(agg_raps_sz, 2),
            "min_suite_lac_coverage": round(min_suite_lac, 4),
            "min_suite_raps_coverage": round(min_suite_raps, 4),
            "all_suites_satisfy_target": bool(
                min_suite_lac >= (1.0 - alpha) and min_suite_raps >= (1.0 - alpha)
            ),
            "per_suite": per_suite,
        }

    return {
        "name": cfg["name"],
        "params": {
            "beta": cfg["beta"],
            "w_mean": round(cfg["w_mean"], 4),
            "w_tail": round(cfg["w_tail"], 4),
            "w_peak": round(cfg["w_peak"], 4),
            "eta_max": round(cfg["eta_max"], 4),
            "eta_scale": round(cfg["eta_scale"], 4),
        },
        "AC@1": round(float(np.mean(ac1_hits)), 4),
        "AC@3": round(float(np.mean(ac3_hits)), 4),
        "conformal": alpha_results,
    }


def _renorm(wm: float, wt: float, wp: float) -> tuple[float, float, float]:
    s = wm + wt + wp
    return wm / s, wt / s, wp / s


def main() -> None:
    cached = precompute_case_features()

    w_m_low = _renorm(0.45 * 0.8, 0.35, 0.20)
    w_m_high = _renorm(0.45 * 1.2, 0.35, 0.20)
    w_t_low = _renorm(0.45, 0.35 * 0.8, 0.20)
    w_t_high = _renorm(0.45, 0.35 * 1.2, 0.20)
    w_p_low = _renorm(0.45, 0.35, 0.20 * 0.8)
    w_p_high = _renorm(0.45, 0.35, 0.20 * 1.2)

    configs: list[dict[str, Any]] = [
        {
            "name": "nominal",
            "beta": 2.2,
            "w_mean": 0.45,
            "w_tail": 0.35,
            "w_peak": 0.20,
            "eta_max": 0.28,
            "eta_scale": 1.0,
        },
        {
            "name": "beta_1.8",
            "beta": 1.8,
            "w_mean": 0.45,
            "w_tail": 0.35,
            "w_peak": 0.20,
            "eta_max": 0.28,
            "eta_scale": 1.0,
        },
        {
            "name": "beta_1.76_minus20pct",
            "beta": 1.76,
            "w_mean": 0.45,
            "w_tail": 0.35,
            "w_peak": 0.20,
            "eta_max": 0.28,
            "eta_scale": 1.0,
        },
        {
            "name": "beta_2.6",
            "beta": 2.6,
            "w_mean": 0.45,
            "w_tail": 0.35,
            "w_peak": 0.20,
            "eta_max": 0.28,
            "eta_scale": 1.0,
        },
        {
            "name": "beta_2.64_plus20pct",
            "beta": 2.64,
            "w_mean": 0.45,
            "w_tail": 0.35,
            "w_peak": 0.20,
            "eta_max": 0.28,
            "eta_scale": 1.0,
        },
        {
            "name": "w_mean_minus20pct",
            "beta": 2.2,
            "w_mean": w_m_low[0],
            "w_tail": w_m_low[1],
            "w_peak": w_m_low[2],
            "eta_max": 0.28,
            "eta_scale": 1.0,
        },
        {
            "name": "w_mean_plus20pct",
            "beta": 2.2,
            "w_mean": w_m_high[0],
            "w_tail": w_m_high[1],
            "w_peak": w_m_high[2],
            "eta_max": 0.28,
            "eta_scale": 1.0,
        },
        {
            "name": "w_tail_minus20pct",
            "beta": 2.2,
            "w_mean": w_t_low[0],
            "w_tail": w_t_low[1],
            "w_peak": w_t_low[2],
            "eta_max": 0.28,
            "eta_scale": 1.0,
        },
        {
            "name": "w_tail_plus20pct",
            "beta": 2.2,
            "w_mean": w_t_high[0],
            "w_tail": w_t_high[1],
            "w_peak": w_t_high[2],
            "eta_max": 0.28,
            "eta_scale": 1.0,
        },
        {
            "name": "w_peak_minus20pct",
            "beta": 2.2,
            "w_mean": w_p_low[0],
            "w_tail": w_p_low[1],
            "w_peak": w_p_low[2],
            "eta_max": 0.28,
            "eta_scale": 1.0,
        },
        {
            "name": "w_peak_plus20pct",
            "beta": 2.2,
            "w_mean": w_p_high[0],
            "w_tail": w_p_high[1],
            "w_peak": w_p_high[2],
            "eta_max": 0.28,
            "eta_scale": 1.0,
        },
        {
            "name": "eta_max_minus20pct",
            "beta": 2.2,
            "w_mean": 0.45,
            "w_tail": 0.35,
            "w_peak": 0.20,
            "eta_max": 0.224,
            "eta_scale": 0.8,
        },
        {
            "name": "eta_max_plus20pct",
            "beta": 2.2,
            "w_mean": 0.45,
            "w_tail": 0.35,
            "w_peak": 0.20,
            "eta_max": 0.336,
            "eta_scale": 1.2,
        },
        {
            "name": "joint_corner_low",
            "beta": 1.8,
            "w_mean": w_m_low[0],
            "w_tail": w_m_low[1],
            "w_peak": w_m_low[2],
            "eta_max": 0.224,
            "eta_scale": 0.8,
        },
        {
            "name": "joint_corner_high",
            "beta": 2.6,
            "w_mean": w_m_high[0],
            "w_tail": w_m_high[1],
            "w_peak": w_m_high[2],
            "eta_max": 0.336,
            "eta_scale": 1.2,
        },
    ]

    results = [evaluate_configuration(cached, cfg) for cfg in configs]

    ac1_vals = [r["AC@1"] for r in results]
    ac3_vals = [r["AC@3"] for r in results]
    lac_010_all = [r["conformal"]["alpha_0.10"]["all_645_lac_coverage"] for r in results]
    raps_010_all = [r["conformal"]["alpha_0.10"]["all_645_raps_coverage"] for r in results]
    lac_005_all = [r["conformal"]["alpha_0.05"]["all_645_lac_coverage"] for r in results]
    raps_005_all = [r["conformal"]["alpha_0.05"]["all_645_raps_coverage"] for r in results]
    lac_010_min_suite = [r["conformal"]["alpha_0.10"]["min_suite_lac_coverage"] for r in results]
    raps_010_min_suite = [r["conformal"]["alpha_0.10"]["min_suite_raps_coverage"] for r in results]
    lac_005_min_suite = [r["conformal"]["alpha_0.05"]["min_suite_lac_coverage"] for r in results]
    raps_005_min_suite = [r["conformal"]["alpha_0.05"]["min_suite_raps_coverage"] for r in results]
    lac_010_sz = [r["conformal"]["alpha_0.10"]["all_645_lac_set_size"] for r in results]
    raps_010_sz = [r["conformal"]["alpha_0.10"]["all_645_raps_set_size"] for r in results]

    all_valid_010 = all(r["conformal"]["alpha_0.10"]["all_suites_satisfy_target"] for r in results)
    all_valid_005 = all(r["conformal"]["alpha_0.05"]["all_suites_satisfy_target"] for r in results)

    summary = {
        "n_incidents": len(cached),
        "n_configurations": len(results),
        "n_splits_per_suite": 50,
        "exchangeability_protocol": (
            "All Topo-Hybrid coefficients are fixed domain priors chosen independently "
            "of RCAEval test folds; no hyperparameter tuning is performed on calibration "
            "or test splits, preserving Theorem 1 exchangeability."
        ),
        "ranges_across_perturbations": {
            "AC@1_range": [round(min(ac1_vals), 4), round(max(ac1_vals), 4)],
            "AC@1_max_abs_delta_pp": round(100.0 * max(abs(x - results[0]["AC@1"]) for x in ac1_vals), 2),
            "AC@3_range": [round(min(ac3_vals), 4), round(max(ac3_vals), 4)],
            "alpha_0.10_all645_lac_coverage_range": [
                round(min(lac_010_all), 4),
                round(max(lac_010_all), 4),
            ],
            "alpha_0.10_all645_raps_coverage_range": [
                round(min(raps_010_all), 4),
                round(max(raps_010_all), 4),
            ],
            "alpha_0.10_min_suite_lac_coverage": round(min(lac_010_min_suite), 4),
            "alpha_0.10_min_suite_raps_coverage": round(min(raps_010_min_suite), 4),
            "alpha_0.10_all645_lac_set_size_range": [round(min(lac_010_sz), 2), round(max(lac_010_sz), 2)],
            "alpha_0.10_all645_raps_set_size_range": [
                round(min(raps_010_sz), 2),
                round(max(raps_010_sz), 2),
            ],
            "alpha_0.05_all645_lac_coverage_range": [
                round(min(lac_005_all), 4),
                round(max(lac_005_all), 4),
            ],
            "alpha_0.05_all645_raps_coverage_range": [
                round(min(raps_005_all), 4),
                round(max(raps_005_all), 4),
            ],
            "alpha_0.05_min_suite_lac_coverage": round(min(lac_005_min_suite), 4),
            "alpha_0.05_min_suite_raps_coverage": round(min(raps_005_min_suite), 4),
            "100pct_suites_and_configs_satisfy_90pct": all_valid_010,
            "100pct_suites_and_configs_satisfy_95pct": all_valid_005,
        },
        "configurations": results,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["ranges_across_perturbations"], indent=2))


if __name__ == "__main__":
    main()
