"""Evaluate multimodal scoring, Mondrian calibration, and hierarchical risk control on 735 RCAEval cases."""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from conformal_rca.conformal import (  # noqa: E402
    SplitConformalCalibrator,
    predict_top_k,
    predict_uncalibrated_softmax,
    scores_to_probs,
)
from conformal_rca.hierarchical import (  # noqa: E402
    HierarchicalRiskCalibrator,
    ModalityMondrianCalibrator,
    OnlineHierarchicalACI,
    hierarchical_loss,
)

CACHE_PATH = ROOT / "results" / "multimodal_features_735.json.gz"
OUT_PATH = ROOT / "results" / "multimodal_735_results.json"

SUITES = ["RE1-OB", "RE1-SS", "RE1-TT", "RE2-OB", "RE2-SS", "RE2-TT", "RE3-OB", "RE3-SS", "RE3-TT"]
MODALITIES = ["M", "M+L", "M+L+T"]


def eval_ranking(records: list[dict], scorer_key: str) -> dict[str, float]:
    ac1, ac3, ac5, avg5 = [], [], [], []
    for r in records:
        true_s = r["root_cause"]
        sc = r["scores"][scorer_key]
        ordered = [s for s, _ in sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))]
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


def eval_pooled_vs_mondrian(
    records: list[dict],
    alpha: float = 0.10,
    n_trials: int = 50,
    seed: int = 2026,
) -> dict[str, object]:
    """Compare Pooled Split CP vs Modality-Stratified Mondrian CP across all 735 cases."""
    rng = np.random.default_rng(seed)
    n = len(records)

    # Precompute probs once
    probs_all = [scores_to_probs(r["scores"]["m2_topo_hybrid"], temperature=2.2) for r in records]
    labels_all = [r["root_cause"] for r in records]
    masks_all = [r["modality_mask"] for r in records]

    results: dict[str, dict[str, dict[str, list[float]]]] = {
        method: {m: {"cov": [], "size": []} for m in [*MODALITIES, "ALL"]}
        for method in ("Uncalibrated_Softmax", "Pooled_LAC", "Mondrian_LAC", "Pooled_RAPS", "Mondrian_RAPS")
    }

    for _ in range(n_trials):
        idx = rng.permutation(n)
        cal_idx = idx[: n // 2]
        test_idx = idx[n // 2 :]

        cal_p = [probs_all[i] for i in cal_idx]
        cal_y = [labels_all[i] for i in cal_idx]
        cal_m = [masks_all[i] for i in cal_idx]

        p_lac = SplitConformalCalibrator(alpha=alpha, method="lac").fit(cal_p, cal_y)
        m_lac = ModalityMondrianCalibrator(alpha=alpha, method="lac").fit(cal_p, cal_y, cal_m)
        p_raps = SplitConformalCalibrator(alpha=alpha, method="raps", k_reg=2, lambda_reg=0.02).fit(
            cal_p, cal_y
        )
        m_raps = ModalityMondrianCalibrator(alpha=alpha, method="raps", k_reg=2, lambda_reg=0.02).fit(
            cal_p, cal_y, cal_m
        )

        trial_buf: dict[str, dict[str, list[tuple[float, float]]]] = {
            method: {m: [] for m in [*MODALITIES, "ALL"]} for method in results
        }

        for i in test_idx:
            p = probs_all[i]
            y = labels_all[i]
            m = masks_all[i]
            preds = {
                "Uncalibrated_Softmax": predict_uncalibrated_softmax(p, alpha=alpha),
                "Pooled_LAC": p_lac.predict_set(p),
                "Mondrian_LAC": m_lac.predict_set(p, m),
                "Pooled_RAPS": p_raps.predict_set(p),
                "Mondrian_RAPS": m_raps.predict_set(p, m),
            }
            for method, pset in preds.items():
                hit = 1.0 if y in pset else 0.0
                sz = float(len(pset))
                trial_buf[method]["ALL"].append((hit, sz))
                if m in trial_buf[method]:
                    trial_buf[method][m].append((hit, sz))

        for method, by_m in trial_buf.items():
            for m, pairs in by_m.items():
                if pairs:
                    results[method][m]["cov"].append(float(np.mean([x[0] for x in pairs])))
                    results[method][m]["size"].append(float(np.mean([x[1] for x in pairs])))

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for method, by_m in results.items():
        summary[method] = {}
        for m, stats in by_m.items():
            if stats["cov"]:
                summary[method][m] = {
                    "coverage_mean": round(float(np.mean(stats["cov"])), 4),
                    "coverage_std": round(float(np.std(stats["cov"])), 4),
                    "size_mean": round(float(np.mean(stats["size"])), 3),
                    "size_std": round(float(np.std(stats["size"])), 3),
                }
    return summary


def eval_sampling_degradation(
    records: list[dict],
    alpha: float = 0.10,
    n_trials: int = 50,
    seed: int = 2026,
) -> dict[str, object]:
    """Evaluate Pooled vs Mondrian CP on identical disjoint 50/50 splits under trace/log thinning."""
    rng = np.random.default_rng(seed)
    n_all = len(records)

    trace_rates = ["0.01", "0.05", "0.1", "0.25", "1.0"]
    log_rates = ["0.05", "0.2", "0.5", "1.0"]

    def get_sc(rec: dict, field: str, r_str: str) -> dict[str, float]:
        if r_str == "1.0":
            return rec["scores"]["m2_topo_hybrid"]
        return rec[field].get(r_str, rec["scores"]["m2_topo_hybrid"])

    def run_sweep(
        rates: list[str],
        field: str,
        subset_flag: str,
    ) -> dict[str, dict[str, object]]:
        out: dict[str, dict[str, object]] = {}
        # Precompute probabilities under each rate across all 735 records
        for rate in rates:
            rate_probs = [scores_to_probs(get_sc(r, field, rate), temperature=2.2) for r in records]
            p_covs, p_sizes, m_covs, m_sizes, ac1s = [], [], [], [], []

            for _ in range(n_trials):
                perm = rng.permutation(n_all)
                cal_idx = perm[: n_all // 2]
                test_idx = perm[n_all // 2 :]

                cal_p = [rate_probs[i] for i in cal_idx]
                cal_y = [records[i]["root_cause"] for i in cal_idx]
                cal_m = [records[i]["modality_mask"] for i in cal_idx]

                pooled = SplitConformalCalibrator(alpha=alpha, method="lac").fit(cal_p, cal_y)
                mondrian = ModalityMondrianCalibrator(alpha=alpha, method="lac").fit(cal_p, cal_y, cal_m)

                pc, ps, mc, ms, a1 = [], [], [], [], []
                for i in test_idx:
                    if not records[i][subset_flag]:
                        continue
                    p = rate_probs[i]
                    y = records[i]["root_cause"]
                    m = records[i]["modality_mask"]
                    top1 = predict_top_k(p, 1)[0]
                    a1.append(1.0 if top1 == y else 0.0)
                    pset_p = pooled.predict_set(p)
                    pset_m = mondrian.predict_set(p, m)
                    pc.append(1.0 if y in pset_p else 0.0)
                    ps.append(float(len(pset_p)))
                    mc.append(1.0 if y in pset_m else 0.0)
                    ms.append(float(len(pset_m)))

                p_covs.append(float(np.mean(pc)))
                p_sizes.append(float(np.mean(ps)))
                m_covs.append(float(np.mean(mc)))
                m_sizes.append(float(np.mean(ms)))
                ac1s.append(float(np.mean(a1)))

            out[rate] = {
                "AC@1": round(float(np.mean(ac1s)), 4),
                "Pooled_LAC": {
                    "coverage_mean": round(float(np.mean(p_covs)), 4),
                    "coverage_std": round(float(np.std(p_covs)), 4),
                    "size_mean": round(float(np.mean(p_sizes)), 3),
                },
                "Mondrian_LAC": {
                    "coverage_mean": round(float(np.mean(m_covs)), 4),
                    "coverage_std": round(float(np.std(m_covs)), 4),
                    "size_mean": round(float(np.mean(m_sizes)), 3),
                },
            }
        return out

    return {
        "trace_sampling": run_sweep(trace_rates, "trace_rate_scores", "has_traces"),
        "log_retention": run_sweep(log_rates, "log_rate_scores", "has_logs"),
    }


def eval_hierarchical_crc(
    records: list[dict],
    alphas: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20),
    w_svc: float = 0.6,
    w_joint: float = 0.4,
    n_trials: int = 50,
    seed: int = 2026,
) -> dict[str, object]:
    """Evaluate Hierarchical Service x Fault-Mechanism CRC (Theorem 2)."""
    rng = np.random.default_rng(seed)
    n = len(records)
    s_probs = [scores_to_probs(r["scores"]["m2_topo_hybrid"], temperature=2.2) for r in records]
    f_probs = [r["family_probs"] for r in records]
    y_svcs = [r["root_cause"] for r in records]
    y_fams = [r["fault_family"] for r in records]

    # Top-1 joint accuracy
    top1_svc = np.mean(
        [1.0 if predict_top_k(sp, 1)[0] == ys else 0.0 for sp, ys in zip(s_probs, y_svcs, strict=True)]
    )
    top1_fam = np.mean(
        [
            1.0 if max(fp[ys].items(), key=lambda kv: kv[1])[0] == yf else 0.0
            for fp, ys, yf in zip(f_probs, y_svcs, y_fams, strict=True)
        ]
    )

    by_alpha: dict[str, dict[str, float]] = {}
    for alpha in alphas:
        risks, svc_covs, joint_covs, svc_sizes, joint_sizes = [], [], [], [], []
        for _ in range(n_trials):
            idx = rng.permutation(n)
            cal_i, test_i = idx[: n // 2], idx[n // 2 :]
            cal = HierarchicalRiskCalibrator(alpha=alpha, w_svc=w_svc, w_joint=w_joint).fit(
                [s_probs[i] for i in cal_i],
                [f_probs[i] for i in cal_i],
                [y_svcs[i] for i in cal_i],
                [y_fams[i] for i in cal_i],
            )
            tr, tsc, tjc, tss, tjs = [], [], [], [], []
            for i in test_i:
                sset, hset = cal.predict(s_probs[i], f_probs[i])
                ys, yf = y_svcs[i], y_fams[i]
                tr.append(hierarchical_loss(sset, hset, ys, yf, w_svc=w_svc, w_joint=w_joint))
                tsc.append(1.0 if ys in sset else 0.0)
                tjc.append(1.0 if (ys, yf) in hset else 0.0)
                tss.append(float(len(sset)))
                tjs.append(float(len(hset)))
            risks.append(float(np.mean(tr)))
            svc_covs.append(float(np.mean(tsc)))
            joint_covs.append(float(np.mean(tjc)))
            svc_sizes.append(float(np.mean(tss)))
            joint_sizes.append(float(np.mean(tjs)))

        by_alpha[str(alpha)] = {
            "emp_risk_mean": round(float(np.mean(risks)), 4),
            "emp_risk_std": round(float(np.std(risks)), 4),
            "svc_cov_mean": round(float(np.mean(svc_covs)), 4),
            "joint_cov_mean": round(float(np.mean(joint_covs)), 4),
            "svc_size_mean": round(float(np.mean(svc_sizes)), 3),
            "joint_size_mean": round(float(np.mean(joint_sizes)), 3),
        }

    return {
        "top1_service_acc": round(float(top1_svc), 4),
        "top1_family_given_service_acc": round(float(top1_fam), 4),
        "w_svc": w_svc,
        "w_joint": w_joint,
        "by_alpha": by_alpha,
    }


def eval_regime_shift(
    src: list[dict],
    tgt: list[dict],
    scorer_key: str = "m2_topo_hybrid",
    alpha: float = 0.10,
    gamma: float = 0.05,
    w_svc: float = 0.6,
    w_joint: float = 0.4,
    n_trials: int = 30,
    seed: int = 2026,
) -> dict[str, object]:
    """Zero-shot shift from source infrastructure faults to target code-level faults."""
    rng = np.random.default_rng(seed)

    cal = HierarchicalRiskCalibrator(alpha=alpha, w_svc=w_svc, w_joint=w_joint).fit(
        [scores_to_probs(r["scores"][scorer_key], temperature=2.2) for r in src],
        [r["family_probs"] for r in src],
        [r["root_cause"] for r in src],
        [r["fault_family"] for r in src],
    )

    static_risks, static_sizes = [], []
    aci_risks_0, aci_sizes_0 = [], []
    aci_risks_5, aci_sizes_5 = [], []
    traj_static = np.zeros((n_trials, len(tgt)), dtype=float)
    traj_aci_0 = np.zeros((n_trials, len(tgt)), dtype=float)
    traj_aci_5 = np.zeros((n_trials, len(tgt)), dtype=float)

    for t_idx in range(n_trials):
        order = rng.permutation(len(tgt))
        aci_0 = OnlineHierarchicalACI(calibrator=cal, alpha=alpha, gamma=gamma, feedback_delay=0)
        aci_5 = OnlineHierarchicalACI(calibrator=cal, alpha=alpha, gamma=gamma, feedback_delay=5)

        sr, ss, ar0, as0, ar5, as5 = [], [], [], [], [], []
        for step_i, idx in enumerate(order):
            r = tgt[idx]
            sp = scores_to_probs(r["scores"][scorer_key], temperature=2.2)
            fp = r["family_probs"]
            ys, yf = r["root_cause"], r["fault_family"]

            s_st, h_st = cal.predict(sp, fp)
            l_st = hierarchical_loss(s_st, h_st, ys, yf, w_svc=w_svc, w_joint=w_joint)
            sr.append(l_st)
            ss.append(float(len(h_st)))
            traj_static[t_idx, step_i] = l_st

            _, h0, l0, _ = aci_0.step(sp, fp, ys, yf)
            ar0.append(l0)
            as0.append(float(len(h0)))
            traj_aci_0[t_idx, step_i] = l0

            _, h5, l5, _ = aci_5.step(sp, fp, ys, yf)
            ar5.append(l5)
            as5.append(float(len(h5)))
            traj_aci_5[t_idx, step_i] = l5

        static_risks.append(float(np.mean(sr)))
        static_sizes.append(float(np.mean(ss)))
        aci_risks_0.append(float(np.mean(ar0)))
        aci_sizes_0.append(float(np.mean(as0)))
        aci_risks_5.append(float(np.mean(ar5)))
        aci_sizes_5.append(float(np.mean(as5)))

    # Cumulative running average risk trajectory averaged across 30 orderings
    steps = np.arange(1, len(tgt) + 1)
    cum_static = np.mean(np.cumsum(traj_static, axis=1) / steps, axis=0)
    cum_aci_0 = np.mean(np.cumsum(traj_aci_0, axis=1) / steps, axis=0)
    cum_aci_5 = np.mean(np.cumsum(traj_aci_5, axis=1) / steps, axis=0)

    return {
        "n_source": len(src),
        "n_target_re3": len(tgt),
        "alpha": alpha,
        "gamma": gamma,
        "static_crc": {
            "risk_mean": round(float(np.mean(static_risks)), 4),
            "joint_size_mean": round(float(np.mean(static_sizes)), 3),
        },
        "online_aci_delay0": {
            "risk_mean": round(float(np.mean(aci_risks_0)), 4),
            "joint_size_mean": round(float(np.mean(aci_sizes_0)), 3),
        },
        "online_aci_delay5": {
            "risk_mean": round(float(np.mean(aci_risks_5)), 4),
            "joint_size_mean": round(float(np.mean(aci_sizes_5)), 3),
        },
        "cum_risk_trajectory": {
            "static": [round(float(x), 4) for x in cum_static],
            "aci_delay0": [round(float(x), 4) for x in cum_aci_0],
            "aci_delay5": [round(float(x), 4) for x in cum_aci_5],
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    with gzip.open(CACHE_PATH, "rt", encoding="utf-8") as fh:
        records: list[dict] = json.load(fh)
    print(f"Loaded {len(records)} cached incidents.")

    ranking_by_suite: dict[str, dict[str, dict[str, float]]] = {}
    scorers = ["nsigma", "baro", "microrca", "topo_hybrid", "m2_topo_hybrid"]
    for suite in SUITES:
        sub = [r for r in records if r["dataset"] == suite]
        ranking_by_suite[suite] = {sc: eval_ranking(sub, sc) for sc in scorers}

    for grp_name, grp_filter in [
        ("RE1_375", lambda r: r["suite"] == "RE1"),
        ("RE2_270", lambda r: r["suite"] == "RE2"),
        ("RE3_90", lambda r: r["suite"] == "RE3"),
        ("ALL_735", lambda r: True),
    ]:
        sub = [r for r in records if grp_filter(r)]
        ranking_by_suite[grp_name] = {sc: eval_ranking(sub, sc) for sc in scorers}

    # Modality ablation on RE2-OB/TT + RE3-OB/TT (239 cases that have all 3 modalities)
    tri_cases = [r for r in records if r["has_logs"] and r["has_traces"]]
    re3_tri = [r for r in tri_cases if r["suite"] == "RE3"]
    ablation = {
        "tri_modal_239": {
            "Metric_Only": eval_ranking(tri_cases, "topo_hybrid"),
            "Metric_Plus_TraceGraph": eval_ranking(tri_cases, "topo_hybrid_graph"),
            "Trace_Only": eval_ranking(tri_cases, "trace_only"),
            "Log_Only": eval_ranking(tri_cases, "log_only"),
            "M2_Full": eval_ranking(tri_cases, "m2_topo_hybrid"),
        },
        "re3_tri_modal_60": {
            "Metric_Only": eval_ranking(re3_tri, "topo_hybrid"),
            "Metric_Plus_TraceGraph": eval_ranking(re3_tri, "topo_hybrid_graph"),
            "Trace_Only": eval_ranking(re3_tri, "trace_only"),
            "Log_Only": eval_ranking(re3_tri, "log_only"),
            "M2_Full": eval_ranking(re3_tri, "m2_topo_hybrid"),
        },
    }

    mondrian_010 = eval_pooled_vs_mondrian(records, alpha=0.10, n_trials=50)
    mondrian_005 = eval_pooled_vs_mondrian(records, alpha=0.05, n_trials=50)
    sampling_deg = eval_sampling_degradation(records, alpha=0.10, n_trials=50)
    hier_crc = eval_hierarchical_crc(records, alphas=(0.05, 0.10, 0.15, 0.20), n_trials=50)
    re12_src = [r for r in records if r["suite"] in {"RE1", "RE2"}]
    re2_obss_src = [r for r in records if r["dataset"] in {"RE2-OB", "RE2-SS"}]
    re3_tgt = [r for r in records if r["suite"] == "RE3"]

    shift_metric_to_re3 = eval_regime_shift(
        re12_src, re3_tgt, scorer_key="topo_hybrid", alpha=0.10, gamma=0.05, n_trials=30
    )
    shift_re2_obss_to_re3 = eval_regime_shift(
        re2_obss_src, re3_tgt, scorer_key="m2_topo_hybrid", alpha=0.10, gamma=0.05, n_trials=30
    )
    shift_re12_to_re3 = eval_regime_shift(
        re12_src, re3_tgt, scorer_key="m2_topo_hybrid", alpha=0.10, gamma=0.05, n_trials=30
    )

    out = {
        "n_total": len(records),
        "modality_counts": {
            m: sum(1 for r in records if r["modality_mask"] == m) for m in ["M", "M+L", "M+T", "M+L+T"]
        },
        "median_latency_ms": round(float(np.median([r["latency_ms"] for r in records])), 2),
        "ranking_by_suite": ranking_by_suite,
        "modality_ablation": ablation,
        "pooled_vs_mondrian_alpha010": mondrian_010,
        "pooled_vs_mondrian_alpha005": mondrian_005,
        "sampling_degradation": sampling_deg,
        "hierarchical_crc": hier_crc,
        "regime_shift_metric_to_re3": shift_metric_to_re3,
        "regime_shift_re2_to_re3": shift_re2_obss_to_re3,
        "regime_shift_re12_to_re3": shift_re12_to_re3,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }

    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Experiments finished in {out['runtime_sec']}s -> {OUT_PATH}")
    print("ALL_735 AC@1:", {k: v["AC@1"] for k, v in ranking_by_suite["ALL_735"].items()})
    print("RE3_90 AC@1:", {k: v["AC@1"] for k, v in ranking_by_suite["RE3_90"].items()})
    print(
        "Metric->RE3 Shift:",
        {k: shift_metric_to_re3[k] for k in ("static_crc", "online_aci_delay0", "online_aci_delay5")},
    )
    print(
        "RE2-OB/SS->RE3 Shift:",
        {k: shift_re2_obss_to_re3[k] for k in ("static_crc", "online_aci_delay0", "online_aci_delay5")},
    )
    print(
        "RE1/RE2->RE3 Shift:",
        {k: shift_re12_to_re3[k] for k in ("static_crc", "online_aci_delay0", "online_aci_delay5")},
    )


if __name__ == "__main__":
    main()
