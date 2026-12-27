"""Evaluate Conformal-RCA across 645 RCAEval RE1 and RE2 failure incidents."""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from conformal_rca.conformal import (  # noqa: E402
    OnlineACIConformal,
    SplitConformalCalibrator,
    lac_nonconformity,
    lac_predict_set,
    predict_top_k,
    predict_uncalibrated_softmax,
    scores_to_probs,
)
from conformal_rca.scorers import (  # noqa: E402
    extract_trace_call_graph,
    infer_candidate_services,
    score_all_methods,
    score_incident,
)

DATA_DIR = ROOT / "data" / "rcaeval"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SUITES = ["RE1-OB", "RE1-SS", "RE1-TT", "RE2-OB", "RE2-SS", "RE2-TT"]
SCORER_KEYS = ["nsigma", "baro", "microrca", "topo_hybrid"]


def eval_ranking(records: list[dict], scorer_key: str) -> dict[str, float]:
    ac1, ac3, ac5, avg5 = [], [], [], []
    for r in records:
        true_s = r["root_cause"]
        ordered = [s for s, _ in sorted(r["scores"][scorer_key].items(), key=lambda kv: (-kv[1], kv[0]))]
        rank = ordered.index(true_s) + 1 if true_s in ordered else 999
        ac1.append(1.0 if rank <= 1 else 0.0)
        ac3.append(1.0 if rank <= 3 else 0.0)
        ac5.append(1.0 if rank <= 5 else 0.0)
        avg5.append((6 - rank) / 5.0 if rank <= 5 else 0.0)
    return {
        "AC@1": round(float(np.mean(ac1)), 4),
        "AC@3": round(float(np.mean(ac3)), 4),
        "AC@5": round(float(np.mean(ac5)), 4),
        "Avg@5": round(float(np.mean(avg5)), 4),
    }


def eval_split_conformal_suite(
    sub_records: list[dict],
    alpha: float,
    scorer_key: str = "topo_hybrid",
    n_trials: int = 50,
    seed: int = 2026,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n = len(sub_records)
    n_services = int(sub_records[0]["n_services"])

    metrics: dict[str, dict[str, list[float]]] = {
        "Point_Top1": {"cov": [], "size": []},
        "Fixed_Top3": {"cov": [], "size": []},
        "Fixed_Top5": {"cov": [], "size": []},
        "Uncalibrated_Softmax": {"cov": [], "size": []},
        "Split_Conformal_LAC": {"cov": [], "size": [], "singleton": []},
        "Split_Conformal_RAPS": {"cov": [], "size": [], "singleton": []},
    }

    for _ in range(n_trials):
        idx = rng.permutation(n)
        n_cal = n // 2
        cal_recs = [sub_records[i] for i in idx[:n_cal]]
        test_recs = [sub_records[i] for i in idx[n_cal:]]

        cal_probs = [r["probs"][scorer_key] for r in cal_recs]
        cal_labels = [r["root_cause"] for r in cal_recs]

        lac_cal = SplitConformalCalibrator(alpha=alpha, method="lac").fit(cal_probs, cal_labels)
        raps_cal = SplitConformalCalibrator(alpha=alpha, method="raps", k_reg=2, lambda_reg=0.02).fit(
            cal_probs, cal_labels
        )

        for r in test_recs:
            p = r["probs"][scorer_key]
            y = r["root_cause"]

            for name, pred_s in (
                ("Point_Top1", predict_top_k(p, 1)),
                ("Fixed_Top3", predict_top_k(p, 3)),
                ("Fixed_Top5", predict_top_k(p, 5)),
                ("Uncalibrated_Softmax", predict_uncalibrated_softmax(p, alpha=alpha)),
            ):
                metrics[name]["cov"].append(1.0 if y in pred_s else 0.0)
                metrics[name]["size"].append(float(len(pred_s)))

            for name, pred_s in (
                ("Split_Conformal_LAC", lac_cal.predict_set(p, ensure_nonempty=True)),
                ("Split_Conformal_RAPS", raps_cal.predict_set(p, ensure_nonempty=True)),
            ):
                metrics[name]["cov"].append(1.0 if y in pred_s else 0.0)
                metrics[name]["size"].append(float(len(pred_s)))
                metrics[name]["singleton"].append(1.0 if len(pred_s) == 1 else 0.0)

    out: dict[str, object] = {
        "n_cases": n,
        "n_services": n_services,
        "alpha": alpha,
        "target_coverage": round(1.0 - alpha, 4),
    }
    for name, vals in metrics.items():
        avg_sz = float(np.mean(vals["size"]))
        entry: dict[str, float] = {
            "coverage": round(float(np.mean(vals["cov"])), 4),
            "avg_set_size": round(avg_sz, 2),
            "search_space_pruned_pct": round(100.0 * (1.0 - avg_sz / n_services), 1),
        }
        if "singleton" in vals:
            entry["singleton_rate_pct"] = round(100.0 * float(np.mean(vals["singleton"])), 1)
            entry["triage_reduction_vs_Top5_pct"] = round(100.0 * (1.0 - avg_sz / min(5, n_services)), 1)
        out[name] = entry
    return out


def eval_online_aci_shift(
    source_records: list[dict],
    target_records: list[dict],
    alpha: float = 0.10,
    gamma: float = 0.035,
    scorer_key: str = "topo_hybrid",
    n_runs: int = 50,
    seed: int = 42,
) -> dict[str, object]:
    cal_probs = [r["probs"][scorer_key] for r in source_records]
    cal_labels = [r["root_cause"] for r in source_records]
    static_cal = SplitConformalCalibrator(alpha=alpha, method="lac").fit(cal_probs, cal_labels)
    cal_scores = [lac_nonconformity(p, y) for p, y in zip(cal_probs, cal_labels, strict=True)]

    n_target = len(target_records)
    avg_n_services = float(np.mean([r["n_services"] for r in target_records]))

    top1_hits = [
        1.0 if r["root_cause"] in predict_top_k(r["probs"][scorer_key], 1) else 0.0 for r in target_records
    ]
    uncal_sets = [predict_uncalibrated_softmax(r["probs"][scorer_key], alpha=alpha) for r in target_records]
    uncal_hits = [
        1.0 if r["root_cause"] in s else 0.0 for r, s in zip(target_records, uncal_sets, strict=True)
    ]

    static_sets = [
        static_cal.predict_set(r["probs"][scorer_key], ensure_nonempty=True) for r in target_records
    ]
    static_hits = [
        1.0 if r["root_cause"] in s else 0.0 for r, s in zip(target_records, static_sets, strict=True)
    ]
    static_sizes = [float(len(s)) for s in static_sets]

    rng = np.random.default_rng(seed)
    aci_cov_runs: list[float] = []
    aci_sz_runs: list[float] = []
    step_aci_hits = np.zeros((n_runs, n_target), dtype=float)
    step_static_hits = np.zeros((n_runs, n_target), dtype=float)
    step_aci_sizes = np.zeros((n_runs, n_target), dtype=float)
    step_alpha_t = np.zeros((n_runs, n_target), dtype=float)

    for run_idx in range(n_runs):
        perm = rng.permutation(n_target)
        aci = OnlineACIConformal(calibration_scores=cal_scores, alpha=alpha, gamma=gamma, method="lac")
        for t_step, rec_i in enumerate(perm):
            r = target_records[rec_i]
            step_alpha_t[run_idx, t_step] = aci.alpha_t
            pred_s, covered, _ = aci.step(r["probs"][scorer_key], r["root_cause"])
            step_aci_hits[run_idx, t_step] = 1.0 if covered else 0.0
            step_aci_sizes[run_idx, t_step] = float(len(pred_s))
            s_stat = lac_predict_set(r["probs"][scorer_key], static_cal.q_hat, ensure_nonempty=True)
            step_static_hits[run_idx, t_step] = 1.0 if r["root_cause"] in s_stat else 0.0

        aci_cov_runs.append(float(np.mean(step_aci_hits[run_idx])))
        aci_sz_runs.append(float(np.mean(step_aci_sizes[run_idx])))

    cum_steps = np.arange(1, n_target + 1, dtype=float)
    cum_aci_cov = np.mean(np.cumsum(step_aci_hits, axis=1) / cum_steps[None, :], axis=0)
    cum_static_cov = np.mean(np.cumsum(step_static_hits, axis=1) / cum_steps[None, :], axis=0)
    mean_step_sizes = np.mean(step_aci_sizes, axis=0)
    mean_alpha_t = np.mean(step_alpha_t, axis=0)

    aci_mean_sz = float(np.mean(aci_sz_runs))
    uncal_mean_sz = float(np.mean([len(s) for s in uncal_sets]))
    static_mean_sz = float(np.mean(static_sizes))
    return {
        "n_source_incidents": len(source_records),
        "n_target_incidents": n_target,
        "avg_target_services": round(avg_n_services, 1),
        "alpha": alpha,
        "gamma": gamma,
        "target_coverage": round(1.0 - alpha, 4),
        "Point_Top1": {
            "coverage": round(float(np.mean(top1_hits)), 4),
            "avg_set_size": 1.0,
            "search_space_pruned_pct": round(100.0 * (1.0 - 1.0 / avg_n_services), 1),
        },
        "Uncalibrated_Softmax": {
            "coverage": round(float(np.mean(uncal_hits)), 4),
            "avg_set_size": round(uncal_mean_sz, 2),
            "search_space_pruned_pct": round(100.0 * (1.0 - uncal_mean_sz / avg_n_services), 1),
        },
        "Static_Split_Conformal": {
            "coverage": round(float(np.mean(static_hits)), 4),
            "avg_set_size": round(static_mean_sz, 2),
            "search_space_pruned_pct": round(100.0 * (1.0 - static_mean_sz / avg_n_services), 1),
        },
        "Online_ACI_Conformal_RCA": {
            "coverage": round(float(np.mean(aci_cov_runs)), 4),
            "coverage_std": round(float(np.std(aci_cov_runs)), 4),
            "avg_set_size": round(aci_mean_sz, 2),
            "search_space_pruned_pct": round(100.0 * (1.0 - aci_mean_sz / avg_n_services), 1),
        },
        "trajectory": {
            "steps": [int(x) for x in range(1, n_target + 1)],
            "cum_aci_coverage": [round(float(x), 4) for x in cum_aci_cov],
            "cum_static_coverage": [round(float(x), 4) for x in cum_static_cov],
            "mean_aci_set_size": [round(float(x), 3) for x in mean_step_sizes],
            "mean_alpha_t": [round(float(x), 4) for x in mean_alpha_t],
        },
    }


def _aggregate_suites(suite_dict: dict[str, dict], alpha_val: float) -> dict[str, object]:
    total_n = sum(int(suite_dict[ds]["n_cases"]) for ds in SUITES)
    agg: dict[str, object] = {
        "n_cases": total_n,
        "n_services": "11-68",
        "alpha": alpha_val,
        "target_coverage": round(1.0 - alpha_val, 4),
    }
    methods = (
        "Point_Top1",
        "Fixed_Top3",
        "Fixed_Top5",
        "Uncalibrated_Softmax",
        "Split_Conformal_LAC",
        "Split_Conformal_RAPS",
    )
    for m_name in methods:
        w_cov = sum(
            float(suite_dict[ds][m_name]["coverage"]) * int(suite_dict[ds]["n_cases"]) for ds in SUITES
        )
        w_sz = sum(
            float(suite_dict[ds][m_name]["avg_set_size"]) * int(suite_dict[ds]["n_cases"]) for ds in SUITES
        )
        w_pr = sum(
            float(suite_dict[ds][m_name]["search_space_pruned_pct"]) * int(suite_dict[ds]["n_cases"])
            for ds in SUITES
        )
        m_agg: dict[str, float] = {
            "coverage": round(w_cov / total_n, 4),
            "avg_set_size": round(w_sz / total_n, 2),
            "search_space_pruned_pct": round(w_pr / total_n, 1),
        }
        if "singleton_rate_pct" in suite_dict[SUITES[0]][m_name]:
            w_sing = sum(
                float(suite_dict[ds][m_name]["singleton_rate_pct"]) * int(suite_dict[ds]["n_cases"])
                for ds in SUITES
            )
            m_agg["singleton_rate_pct"] = round(w_sing / total_n, 1)
        agg[m_name] = m_agg
    return agg


def main() -> None:
    cases_df = pd.read_parquet(DATA_DIR / "cases.parquet")
    sub_cases = cases_df[cases_df["dataset"].isin(SUITES)].copy()

    ds_services: dict[str, set[str]] = {}
    for ds in SUITES:
        ds_rows = sub_cases[sub_cases["dataset"] == ds]
        known_rc = set(ds_rows["root_cause_service"].unique())
        sample_df = pd.read_parquet(DATA_DIR / ds_rows.iloc[0]["case"] / "metrics.parquet")
        ds_services[ds] = infer_candidate_services(sample_df, known_rc)

    trace_ob = extract_trace_call_graph(sorted(DATA_DIR.glob("re2ob_*_1/traces.parquet"))[:12])
    trace_tt = extract_trace_call_graph(
        sorted(
            [
                p
                for p in DATA_DIR.glob("re2tt_*/traces.parquet")
                if p.parent.name.endswith(("_cpu_1", "_delay_1"))
            ]
        )[:10]
    )

    records: list[dict] = []
    single_latencies_ms: list[float] = []
    peak_mem_mib_samples: list[float] = []

    for idx_case, (_, row) in enumerate(sub_cases.iterrows()):
        c_name = str(row["case"])
        ds = str(row["dataset"])
        df = pd.read_parquet(DATA_DIR / c_name / "metrics.parquet")
        inj = int(row["inject_time"])
        t_graph = trace_ob if ds == "RE2-OB" else (trace_tt if ds == "RE2-TT" else None)

        all_sc = score_all_methods(df, inject_time=inj, known_services=ds_services[ds], trace_edges=t_graph)

        t0 = time.perf_counter()
        if idx_case % 15 == 0:
            tracemalloc.start()
            res_single = score_incident(
                df,
                inject_time=inj,
                scorer="topo_hybrid",
                known_services=ds_services[ds],
                trace_edges=t_graph,
            )
            _ = lac_predict_set(scores_to_probs(res_single.scores, temperature=2.2), 0.92)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mem_mib_samples.append(peak_bytes / (1024.0 * 1024.0))
        else:
            res_single = score_incident(
                df,
                inject_time=inj,
                scorer="topo_hybrid",
                known_services=ds_services[ds],
                trace_edges=t_graph,
            )
            _ = lac_predict_set(scores_to_probs(res_single.scores, temperature=2.2), 0.92)
            single_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        records.append(
            {
                "case": c_name,
                "dataset": ds,
                "fault": str(row["fault"]),
                "n_services": len(ds_services[ds]),
                "root_cause": str(row["root_cause_service"]),
                "scores": {k: all_sc[k].scores for k in SCORER_KEYS},
                "probs": {k: scores_to_probs(all_sc[k].scores, temperature=2.2) for k in SCORER_KEYS},
            }
        )

    ranking_summary: dict[str, object] = {}
    for group_name, pred_fn in (
        *[(ds, lambda r, d=ds: r["dataset"] == d) for ds in SUITES],
        ("RE1_375", lambda r: r["dataset"].startswith("RE1-")),
        ("RE2_270", lambda r: r["dataset"].startswith("RE2-")),
        ("ALL_645", lambda r: True),
    ):
        sub = [r for r in records if pred_fn(r)]
        ranking_summary[group_name] = {
            "n_cases": len(sub),
            "n_services": sub[0]["n_services"] if group_name in SUITES else "11-68",
            "NSigma": eval_ranking(sub, "nsigma"),
            "BARO_FSE24": eval_ranking(sub, "baro"),
            "MicroRCA_PPR": eval_ranking(sub, "microrca"),
            "Topo_Hybrid_Ours": eval_ranking(sub, "topo_hybrid"),
        }

    conformal_alpha_010: dict[str, dict] = {
        ds: eval_split_conformal_suite([r for r in records if r["dataset"] == ds], alpha=0.10)
        for ds in SUITES
    }
    conformal_alpha_005: dict[str, dict] = {
        ds: eval_split_conformal_suite([r for r in records if r["dataset"] == ds], alpha=0.05)
        for ds in SUITES
    }
    conformal_alpha_010["ALL_645"] = _aggregate_suites(conformal_alpha_010, 0.10)
    conformal_alpha_005["ALL_645"] = _aggregate_suites(conformal_alpha_005, 0.05)

    model_agnostic_summary: dict[str, object] = {}
    for sc_key, sc_label in (
        ("nsigma", "NSigma"),
        ("baro", "BARO_FSE24"),
        ("microrca", "MicroRCA_PPR"),
        ("topo_hybrid", "Topo_Hybrid"),
    ):
        per_ds = {
            ds: eval_split_conformal_suite(
                [r for r in records if r["dataset"] == ds], alpha=0.10, scorer_key=sc_key
            )
            for ds in SUITES
        }
        total_n = len(records)
        w_top1 = sum(float(per_ds[d]["Point_Top1"]["coverage"]) * int(per_ds[d]["n_cases"]) for d in SUITES)
        w_lcov = sum(
            float(per_ds[d]["Split_Conformal_LAC"]["coverage"]) * int(per_ds[d]["n_cases"]) for d in SUITES
        )
        w_lsz = sum(
            float(per_ds[d]["Split_Conformal_LAC"]["avg_set_size"]) * int(per_ds[d]["n_cases"])
            for d in SUITES
        )
        w_rcov = sum(
            float(per_ds[d]["Split_Conformal_RAPS"]["coverage"]) * int(per_ds[d]["n_cases"]) for d in SUITES
        )
        w_rsz = sum(
            float(per_ds[d]["Split_Conformal_RAPS"]["avg_set_size"]) * int(per_ds[d]["n_cases"])
            for d in SUITES
        )
        tt_cov = sum(
            float(per_ds[d]["Split_Conformal_LAC"]["coverage"]) * int(per_ds[d]["n_cases"])
            for d in ("RE1-TT", "RE2-TT")
        )
        tt_sz = sum(
            float(per_ds[d]["Split_Conformal_LAC"]["avg_set_size"]) * int(per_ds[d]["n_cases"])
            for d in ("RE1-TT", "RE2-TT")
        )
        model_agnostic_summary[sc_label] = {
            "Point_Top1_coverage_all645": round(w_top1 / total_n, 4),
            "LAC_90_coverage_all645": round(w_lcov / total_n, 4),
            "LAC_90_avg_size_all645": round(w_lsz / total_n, 2),
            "RAPS_90_coverage_all645": round(w_rcov / total_n, 4),
            "RAPS_90_avg_size_all645": round(w_rsz / total_n, 2),
            "TrainTicket_215_LAC_90_coverage": round(tt_cov / 215.0, 4),
            "TrainTicket_215_LAC_90_avg_size": round(tt_sz / 215.0, 2),
        }

    ob_all = [r for r in records if r["dataset"] in {"RE1-OB", "RE2-OB"}]
    tt_all = [r for r in records if r["dataset"] in {"RE1-TT", "RE2-TT"}]
    re1_ob = [r for r in records if r["dataset"] == "RE1-OB"]
    re1_tt = [r for r in records if r["dataset"] == "RE1-TT"]
    tt_resource = [r for r in tt_all if r["fault"] in {"cpu", "mem", "disk"}]
    tt_network = [r for r in tt_all if r["fault"] in {"delay", "loss", "socket"}]
    all_resource = [r for r in records if r["fault"] in {"cpu", "mem", "disk"}]
    all_network = [r for r in records if r["fault"] in {"delay", "loss", "socket"}]

    cal_ob_scores = [lac_nonconformity(r["probs"]["topo_hybrid"], r["root_cause"]) for r in ob_all]
    delayed_feedback_summary: dict[str, object] = {}
    for delay_d in (0, 5, 10):
        rng_d = np.random.default_rng(42)
        d_covs, d_sizes = [], []
        for _ in range(50):
            perm = rng_d.permutation(len(tt_all))
            aci_d = OnlineACIConformal(
                calibration_scores=cal_ob_scores,
                alpha=0.10,
                gamma=0.035,
                method="lac",
                feedback_delay=delay_d,
            )
            hits_d, sz_d = [], []
            for idx_i in perm:
                rec = tt_all[idx_i]
                ps, cov, _ = aci_d.step(rec["probs"]["topo_hybrid"], rec["root_cause"])
                hits_d.append(1.0 if cov else 0.0)
                sz_d.append(float(len(ps)))
            d_covs.append(float(np.mean(hits_d)))
            d_sizes.append(float(np.mean(sz_d)))
        delayed_feedback_summary[f"delay_{delay_d}"] = {
            "feedback_delay_incidents": delay_d,
            "coverage": round(float(np.mean(d_covs)), 4),
            "coverage_std": round(float(np.std(d_covs)), 4),
            "avg_set_size": round(float(np.mean(d_sizes)), 2),
        }

    full_report = {
        "n_incidents_evaluated": len(records),
        "suites_evaluated": {
            ds: {
                "n_cases": len([r for r in records if r["dataset"] == ds]),
                "n_services": len(ds_services[ds]),
            }
            for ds in SUITES
        },
        "runtime_overhead": {
            "p50_latency_ms": round(float(np.percentile(single_latencies_ms, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(single_latencies_ms, 95)), 2),
            "p99_latency_ms": round(float(np.percentile(single_latencies_ms, 99)), 2),
            "mean_latency_ms": round(float(np.mean(single_latencies_ms)), 2),
            "median_peak_memory_mib": round(float(np.median(peak_mem_mib_samples)), 2),
            "p99_peak_memory_mib": round(float(np.percentile(peak_mem_mib_samples, 99)), 2),
        },
        "ranking_benchmark": ranking_summary,
        "conformal_alpha_010": conformal_alpha_010,
        "conformal_alpha_005": conformal_alpha_005,
        "model_agnostic_wrapping_alpha_010": model_agnostic_summary,
        "distribution_shift_aci": {
            "cross_arch_OB215_to_TT215_alpha010": eval_online_aci_shift(
                ob_all, tt_all, alpha=0.10, gamma=0.035
            ),
            "cross_arch_RE1OB_to_RE1TT_alpha010": eval_online_aci_shift(
                re1_ob, re1_tt, alpha=0.10, gamma=0.035
            ),
            "cross_arch_OB215_to_TT215_alpha005": eval_online_aci_shift(
                ob_all, tt_all, alpha=0.05, gamma=0.025
            ),
            "cross_fault_TT_resource_to_network_alpha010": eval_online_aci_shift(
                tt_resource, tt_network, alpha=0.10, gamma=0.035
            ),
            "cross_fault_ALL_resource_to_network_alpha010": eval_online_aci_shift(
                all_resource, all_network, alpha=0.10, gamma=0.035
            ),
            "delayed_postmortem_feedback_OB215_to_TT215_alpha010": delayed_feedback_summary,
        },
    }

    out_file = OUT_DIR / "rcaeval_645_results.json"
    out_file.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
