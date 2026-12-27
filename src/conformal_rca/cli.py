"""Command-line interface for conformal-rca."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from .conformal import (
    SplitConformalCalibrator,
    conformal_quantile,
    lac_predict_set,
    ordered_candidates,
    raps_predict_set,
    scores_to_probs,
)
from .hierarchical import (
    HierarchicalRiskCalibrator,
    ModalityMondrianCalibrator,
    hierarchical_predict_set,
)
from .multimodal import score_multimodal_incident
from .report import write_audit_html
from .scorers import extract_trace_call_graph, prepare_telemetry_windows, score_incident


def load_telemetry_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Telemetry file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(p)
    if suffix in {".csv", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        return pd.read_csv(p, sep=sep)
    raise ValueError(f"Unsupported input format {suffix!r}; expected .parquet, .csv, or .tsv.")


def _default_empirical_qhat(alpha: float, method: str) -> float:
    if method.lower() == "raps":
        return min(0.999, max(0.50, 1.0 - 0.55 * alpha))
    if alpha <= 0.05:
        return 0.965
    if alpha <= 0.10:
        return 0.935
    return max(0.50, 1.0 - alpha)


def cmd_calibrate(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    if manifest_path.suffix == ".json":
        manifest_df = pd.DataFrame(json.loads(manifest_path.read_text(encoding="utf-8")))
    else:
        manifest_df = load_telemetry_table(manifest_path)

    required_cols = {"metrics_path", "root_cause"}
    if not required_cols.issubset(manifest_df.columns):
        raise ValueError(
            f"Manifest must contain columns {sorted(required_cols)}, got {list(manifest_df.columns)}"
        )

    base_dir = manifest_path.parent
    probs_list: list[dict[str, float]] = []
    true_services: list[str] = []

    for _, row in manifest_df.iterrows():
        m_rel = Path(str(row["metrics_path"]))
        m_path = m_rel if m_rel.is_absolute() else (base_dir / m_rel)
        inj = int(row["inject_time"]) if "inject_time" in row and pd.notna(row["inject_time"]) else None
        df = load_telemetry_table(m_path)
        res = score_incident(df, inject_time=inj, scorer=args.scorer)
        probs_list.append(scores_to_probs(res.scores, temperature=args.temperature))
        true_services.append(str(row["root_cause"]))

    cal = SplitConformalCalibrator(
        alpha=args.alpha,
        method=args.method,
        k_reg=args.k_reg,
        lambda_reg=args.lambda_reg,
    ).fit(probs_list, true_services)

    payload = cal.to_dict()
    payload["scorer"] = args.scorer
    payload["temperature"] = args.temperature
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "calibrated",
                "n_incidents": len(probs_list),
                "alpha": args.alpha,
                "method": args.method,
                "scorer": args.scorer,
                "q_hat": payload["q_hat"],
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    input_path = Path(args.input)
    df = load_telemetry_table(input_path)

    trace_edges = extract_trace_call_graph([Path(args.traces)]) if args.traces else None
    scorer_name = args.scorer
    temperature = args.temperature
    method = args.method
    alpha = args.alpha

    if args.calibration:
        cal_payload = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
        cal = SplitConformalCalibrator.from_dict(cal_payload)
        if not args.alpha_explicit:
            alpha = cal.alpha
        if not args.method_explicit:
            method = cal.method
        scorer_name = str(cal_payload.get("scorer", scorer_name))
        temperature = float(cal_payload.get("temperature", temperature))
        res = score_incident(df, inject_time=args.inject_time, scorer=scorer_name, trace_edges=trace_edges)
        probs = scores_to_probs(res.scores, temperature=temperature)
        if args.alpha_explicit and abs(alpha - cal.alpha) > 1e-9 and cal.calibration_scores:
            cal.alpha = alpha
            cal.q_hat = conformal_quantile(cal.calibration_scores, alpha)
        conf_set = cal.predict_set(probs, ensure_nonempty=True)
        q_hat = cal.q_hat
        cal_source = f"Calibrated ({len(cal.calibration_scores)} incidents)"
    else:
        res = score_incident(df, inject_time=args.inject_time, scorer=scorer_name, trace_edges=trace_edges)
        probs = scores_to_probs(res.scores, temperature=temperature)
        q_hat = _default_empirical_qhat(alpha, method)
        if method.lower() == "raps":
            conf_set = raps_predict_set(probs, q_hat, ensure_nonempty=True)
        else:
            conf_set = lac_predict_set(probs, q_hat, ensure_nonempty=True)
        cal_source = "Default threshold"

    total_ms = (time.perf_counter() - t0) * 1000.0
    n_total = len(probs)
    pruned_pct = round(100.0 * (1.0 - len(conf_set) / max(n_total, 1)), 1)

    resolved_inj = args.inject_time if args.inject_time is not None else int(len(df) // 2)
    if args.html_report:
        inc_name = input_path.parent.name if input_path.name.startswith("metrics.") else input_path.stem
        write_audit_html(
            args.html_report,
            incident_name=inc_name,
            inject_time=int(resolved_inj),
            alpha=alpha,
            method=method,
            scorer_name=scorer_name,
            q_hat=q_hat,
            confidence_set=conf_set,
            probs=probs,
            raw_scores=res.scores,
            top_metric_per_service=res.top_metric,
            symptom_ratio=res.symptom_ratio,
            latency_ms=total_ms,
            calibration_source=cal_source,
        )

    summary = {
        "input": str(args.input),
        "inject_time": resolved_inj,
        "scorer": scorer_name,
        "method": method,
        "alpha": alpha,
        "target_coverage": round(1.0 - alpha, 4),
        "q_hat": None if q_hat > 1e6 else round(float(q_hat), 4),
        "n_monitored_components": n_total,
        "confidence_set_size": len(conf_set),
        "search_space_pruned_pct": pruned_pct,
        "confidence_set": conf_set,
        "top_5_ranked": [
            {
                "service": s,
                "prob": round(float(p), 4),
                "score": round(float(res.scores[s]), 2),
                "top_metric": res.top_metric[s],
            }
            for s, p in ordered_candidates(probs)[:5]
        ],
        "compute_latency_ms": round(total_ms, 2),
        "html_report": str(args.html_report) if args.html_report else None,
    }
    if args.json_output:
        out_j = Path(args.json_output)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


def cmd_audit_multimodal(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    metrics_path = Path(args.metrics)
    df = load_telemetry_table(metrics_path)
    traces_path = Path(args.traces) if args.traces else None
    logs_path = Path(args.logs) if args.logs else None

    res = score_multimodal_incident(
        df,
        inject_time=args.inject_time,
        traces_source=traces_path,
        logs_source=logs_path,
    )
    probs = scores_to_probs(res.scores, temperature=args.temperature)

    alpha = args.alpha if args.alpha is not None else 0.10
    method = args.method if args.method is not None else "lac"
    cal_source = "Default threshold"
    if args.calibration:
        cal_payload = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
        if "stratum_q_hats" in cal_payload:
            m_cal = ModalityMondrianCalibrator.from_dict(cal_payload)
            q_hat = m_cal.threshold_for(res.modality_mask)
            conf_set = m_cal.predict_set(probs, res.modality_mask, ensure_nonempty=True)
            cal_source = f"Mondrian ({res.modality_mask})"
        else:
            s_cal = SplitConformalCalibrator.from_dict(cal_payload)
            q_hat = s_cal.q_hat
            conf_set = s_cal.predict_set(probs, ensure_nonempty=True)
            cal_source = f"Split ({len(s_cal.calibration_scores)} incidents)"
    else:
        q_hat = _default_empirical_qhat(alpha, method)
        conf_set = (
            raps_predict_set(probs, q_hat, ensure_nonempty=True)
            if method.lower() == "raps"
            else lac_predict_set(probs, q_hat, ensure_nonempty=True)
        )

    # Hierarchical Service x Fault-Mechanism prediction set
    if args.lambda_hier is not None:
        lam_hier = args.lambda_hier
    elif args.calibration and "lambda_hat" in cal_payload:
        h_cal = HierarchicalRiskCalibrator.from_dict(cal_payload)
        lam_hier = h_cal.solve_lambda(alpha) if args.alpha is not None else h_cal.lambda_hat
    else:
        lam_hier = min(0.99, max(0.75, 1.0 - 0.25 * alpha))
    svc_hier_set, joint_hier_set = hierarchical_predict_set(
        probs, res.family_probs, lam=lam_hier, ensure_nonempty=True
    )

    total_ms = (time.perf_counter() - t0) * 1000.0
    n_total = len(probs)
    pruned_pct = round(100.0 * (1.0 - len(conf_set) / max(n_total, 1)), 1)
    _, _, resolved_inj = prepare_telemetry_windows(df, inject_time=args.inject_time)

    if args.html_report:
        inc_name = (
            metrics_path.parent.name if metrics_path.name.startswith("metrics.") else metrics_path.stem
        )
        write_audit_html(
            args.html_report,
            incident_name=inc_name,
            inject_time=int(resolved_inj),
            alpha=alpha,
            method=method,
            scorer_name="m2_topo_hybrid",
            q_hat=q_hat,
            confidence_set=conf_set,
            probs=probs,
            raw_scores=res.scores,
            top_metric_per_service=res.top_metric,
            symptom_ratio=res.symptom_ratio,
            latency_ms=total_ms,
            calibration_source=cal_source,
            modality_mask=res.modality_mask,
            hierarchical_set=joint_hier_set,
            top_operations=res.top_operation,
            top_log_templates=res.top_log_template,
        )

    summary = {
        "metrics": str(args.metrics),
        "traces": str(args.traces) if args.traces else None,
        "logs": str(args.logs) if args.logs else None,
        "inject_time": resolved_inj,
        "scorer": "m2_topo_hybrid",
        "modality_mask": res.modality_mask,
        "method": method,
        "alpha": alpha,
        "q_hat": None if q_hat > 1e6 else round(float(q_hat), 4),
        "n_monitored_components": n_total,
        "confidence_set_size": len(conf_set),
        "search_space_pruned_pct": pruned_pct,
        "confidence_set": conf_set,
        "hierarchical_service_set": svc_hier_set,
        "hierarchical_joint_set": [{"service": s, "mechanism": f} for s, f in joint_hier_set],
        "top_5_ranked": [
            {
                "service": s,
                "prob": round(float(p), 4),
                "score": round(float(res.scores[s]), 2),
                "top_metric": res.top_metric[s],
                "top_operation": res.top_operation[s],
                "top_log_template": res.top_log_template[s],
            }
            for s, p in ordered_candidates(probs)[:5]
        ],
        "compute_latency_ms": round(total_ms, 2),
        "html_report": str(args.html_report) if args.html_report else None,
    }
    if args.json_output:
        out_j = Path(args.json_output)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="conformal-rca",
        description="Offline set-valued root-cause localization for microservice telemetry.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cal = sub.add_parser("calibrate", help="Fit a split conformal calibration JSON from labeled cases.")
    p_cal.add_argument(
        "--manifest",
        required=True,
        help="CSV/Parquet/JSON table with metrics_path, inject_time, root_cause.",
    )
    p_cal.add_argument("--output", required=True, help="Output JSON calibration path.")
    p_cal.add_argument("--alpha", type=float, default=0.10, help="Target miscoverage rate in (0, 1).")
    p_cal.add_argument("--method", choices=["lac", "raps"], default="lac", help="Nonconformity score.")
    p_cal.add_argument(
        "--scorer",
        choices=["topo_hybrid", "baro", "nsigma", "microrca"],
        default="topo_hybrid",
        help="Base anomaly scorer.",
    )
    p_cal.add_argument("--temperature", type=float, default=2.2, help="Softmax temperature.")
    p_cal.add_argument("--k-reg", type=int, default=2, help="RAPS rank cutoff k_reg.")
    p_cal.add_argument("--lambda-reg", type=float, default=0.02, help="RAPS penalty weight.")

    p_aud = sub.add_parser("audit", help="Compute a root-cause confidence set on an exported metric table.")
    p_aud.add_argument("--input", required=True, help="Path to metrics.parquet or metrics.csv.")
    p_aud.add_argument("--inject-time", type=int, default=None, help="Incident onset timestamp.")
    p_aud.add_argument("--traces", default=None, help="Optional path to OpenTelemetry traces.parquet.")
    p_aud.add_argument("--calibration", default=None, help="Optional calibration JSON from `calibrate`.")
    p_aud.add_argument("--alpha", type=float, default=None, help="Target miscoverage rate (default 0.10).")
    p_aud.add_argument("--method", choices=["lac", "raps"], default=None, help="Set construction method.")
    p_aud.add_argument(
        "--scorer",
        choices=["topo_hybrid", "baro", "nsigma", "microrca"],
        default="topo_hybrid",
        help="Base telemetry scorer.",
    )
    p_aud.add_argument("--temperature", type=float, default=2.2, help="Softmax temperature.")
    p_aud.add_argument("--html-report", default=None, help="Optional path to write HTML report.")
    p_aud.add_argument("--json-output", default=None, help="Optional path to write JSON summary.")

    p_mm = sub.add_parser(
        "audit-multimodal",
        help="Run multimodal M2-Topo-Hybrid and hierarchical Service x Mechanism offline audit.",
    )
    p_mm.add_argument("--metrics", required=True, help="Path to metrics.parquet or metrics.csv.")
    p_mm.add_argument("--traces", default=None, help="Optional path to traces.parquet.")
    p_mm.add_argument("--logs", default=None, help="Optional path to logs.parquet.")
    p_mm.add_argument("--inject-time", type=int, default=None, help="Incident onset timestamp.")
    p_mm.add_argument("--calibration", default=None, help="Optional Mondrian/Split calibration JSON.")
    p_mm.add_argument("--alpha", type=float, default=None, help="Target miscoverage rate (default 0.10).")
    p_mm.add_argument("--method", choices=["lac", "raps"], default=None, help="Set construction method.")
    p_mm.add_argument("--temperature", type=float, default=2.2, help="Softmax temperature.")
    p_mm.add_argument("--lambda-hier", type=float, default=None, help="Hierarchical CRC threshold.")
    p_mm.add_argument("--html-report", default=None, help="Optional path to write HTML report.")
    p_mm.add_argument("--json-output", default=None, help="Optional path to write JSON summary.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "calibrate":
        return cmd_calibrate(args)
    if args.command == "audit":
        args.alpha_explicit = args.alpha is not None
        args.method_explicit = args.method is not None
        if args.alpha is None:
            args.alpha = 0.10
        if args.method is None:
            args.method = "lac"
        return cmd_audit(args)
    if args.command == "audit-multimodal":
        return cmd_audit_multimodal(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
