"""Offline HTML report formatter for single-incident conformal audits."""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from pathlib import Path


def render_audit_html(
    *,
    incident_name: str,
    inject_time: int,
    alpha: float,
    method: str,
    scorer_name: str,
    q_hat: float,
    confidence_set: Sequence[str],
    probs: Mapping[str, float],
    raw_scores: Mapping[str, float],
    top_metric_per_service: Mapping[str, str],
    symptom_ratio: Mapping[str, float] | None = None,
    latency_ms: float = 0.0,
    calibration_source: str = "Split Conformal",
    modality_mask: str | None = None,
    hierarchical_set: Sequence[tuple[str, str]] | None = None,
    top_operations: Mapping[str, str] | None = None,
    top_log_templates: Mapping[str, str] | None = None,
) -> str:
    n_total = len(probs)
    set_size = len(confidence_set)
    target_cov_pct = 100.0 * (1.0 - alpha)
    pruned_pct = 100.0 * (1.0 - set_size / max(n_total, 1))
    vs_top5_pct = 100.0 * (1.0 - set_size / min(5, max(n_total, 1)))
    conf_lookup = set(confidence_set)

    ordered = sorted(probs.items(), key=lambda kv: (-float(kv[1]), kv[0]))
    q_disp = "inf" if q_hat > 1e6 else f"{q_hat:.4f}"

    rows_html: list[str] = []
    for rank, (svc, prob) in enumerate(ordered, start=1):
        in_set = svc in conf_lookup
        raw_val = float(raw_scores.get(svc, 0.0))
        nonconf = 1.0 - float(prob)
        top_m = html.escape(str(top_metric_per_service.get(svc, "-")))
        rho_val = float(symptom_ratio.get(svc, 0.0)) if symptom_ratio is not None else 0.0
        extra_cells = ""
        if top_operations is not None:
            op_val = html.escape(str(top_operations.get(svc, "-")))
            extra_cells += f"<td><code>{op_val}</code></td>"
        if top_log_templates is not None:
            tmpl_val = html.escape(str(top_log_templates.get(svc, "-"))[:80])
            extra_cells += f"<td><code>{tmpl_val}</code></td>"
        bar_w = max(2.0, min(100.0, 100.0 * float(prob)))
        badge = (
            '<span class="badge badge-in">IN CONFIDENCE SET</span>'
            if in_set
            else '<span class="badge badge-out">PRUNED</span>'
        )
        row_cls = "row-in" if in_set else "row-out"
        rows_html.append(
            f'<tr class="{row_cls}">'
            f"<td>#{rank}</td>"
            f"<td><code>{html.escape(svc)}</code></td>"
            f"<td>{badge}</td>"
            f"<td>"
            f'<div class="prob-wrap"><div class="prob-bar" style="width:{bar_w:.1f}%"></div>'
            f"<span>{100.0 * float(prob):.2f}%</span></div>"
            f"</td>"
            f"<td>{nonconf:.4f}</td>"
            f"<td>{raw_val:.2f}</td>"
            f"<td>{rho_val:.2f}</td>"
            f"<td><code>{top_m}</code></td>"
            f"{extra_cells}"
            f"</tr>"
        )

    table_body = "\n".join(rows_html)
    set_chips = " ".join(f'<span class="chip">{html.escape(s)}</span>' for s in confidence_set)
    hier_panel = ""
    if hierarchical_set:
        h_chips = " ".join(
            f'<span class="chip">{html.escape(s)} &rarr; {html.escape(f)}</span>'
            for s, f in hierarchical_set
        )
        hier_panel = (
            '<div class="panel"><h2>Hierarchical Joint Set H<sub>&lambda;</sub> '
            f"(Service &times; Fault Mechanism)</h2><div>{h_chips}</div></div>"
        )
    modality_badge = (
        f" &nbsp;|&nbsp; Modality: <code>{html.escape(modality_mask)}</code>" if modality_mask else ""
    )
    extra_headers = ""
    if top_operations is not None:
        extra_headers += "<th>Top Span Op</th>"
    if top_log_templates is not None:
        extra_headers += "<th>Top Log Template</th>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Conformal-RCA Audit Report - {html.escape(incident_name)}</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --accent: #0f4c81;
    --accent-soft: #e0f2fe;
    --ok-bg: #dcfce7;
    --ok-ink: #166534;
    --prune-bg: #f1f5f9;
    --prune-ink: #64748b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px 18px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.5;
  }}
  .container {{ max-width: 1060px; margin: 0 auto; }}
  header {{
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 6px;
    padding: 18px 22px;
    margin-bottom: 16px;
  }}
  h1 {{ margin: 0 0 6px 0; font-size: 19px; }}
  .subtitle {{ margin: 0; font-size: 13px; color: var(--muted); }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 14px 16px;
  }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .kpi-value {{ font-size: 22px; font-weight: 700; color: var(--accent); margin-top: 4px; }}
  .kpi-note {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .panel {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 16px 20px;
    margin-bottom: 16px;
  }}
  .panel h2 {{ margin: 0 0 10px 0; font-size: 15px; }}
  .chip {{
    display: inline-block;
    background: var(--accent-soft);
    color: var(--accent);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    margin: 3px 6px 3px 0;
    border: 1px solid #bae6fd;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em;
    color: var(--muted); background: #f8fafc;
  }}
  .row-in {{ background: #f0f9ff; font-weight: 500; }}
  .row-out {{ color: var(--muted); }}
  .badge {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 700;
  }}
  .badge-in {{ background: var(--ok-bg); color: var(--ok-ink); }}
  .badge-out {{ background: var(--prune-bg); color: var(--prune-ink); }}
  .prob-wrap {{ position: relative; display: flex; align-items: center; gap: 8px; }}
  .prob-bar {{ height: 8px; background: var(--accent); border-radius: 4px; min-width: 2px; }}
  footer {{ font-size: 12px; color: var(--muted); text-align: center; margin-top: 18px; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>Conformal-RCA Post-Incident Diagnostic Report</h1>
    <p class="subtitle">
      Incident: <strong>{html.escape(incident_name)}</strong> &nbsp;|&nbsp;
      Onset Timestamp: <code>{inject_time}</code> &nbsp;|&nbsp;
      Scorer: <code>{html.escape(scorer_name)}</code> &nbsp;|&nbsp;
      Method: <code>{html.escape(method.upper())}</code> ({html.escape(calibration_source)}){modality_badge}
    </p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Target Coverage</div>
      <div class="kpi-value">{target_cov_pct:.1f}%</div>
      <div class="kpi-note">&alpha; = {alpha:.2f}, q&#770; = {q_disp}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Confidence Set |C|</div>
      <div class="kpi-value">{set_size} / {n_total}</div>
      <div class="kpi-note">Candidate services retained</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Services Pruned</div>
      <div class="kpi-value">{pruned_pct:.1f}%</div>
      <div class="kpi-note">{vs_top5_pct:+.1f}% vs. Top-5</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Compute Time</div>
      <div class="kpi-value">{latency_ms:.2f} ms</div>
      <div class="kpi-note">Local offline execution</div>
    </div>
  </div>

  <div class="panel">
    <h2>Confidence Set C<sub>1&minus;&alpha;</sub></h2>
    <div>{set_chips}</div>
  </div>
  {hier_panel}

  <div class="panel">
    <h2>Service Scores and Conformal Filtering</h2>
    <table>
      <thead>
        <tr>
          <th>Rank</th>
          <th>Service</th>
          <th>Status</th>
          <th>Weight p&#770;(s|X)</th>
          <th>1 &minus; p&#770;(s|X)</th>
          <th>Score</th>
          <th>RPC Ratio &rho;</th>
          <th>Top Metric</th>
          {extra_headers}
        </tr>
      </thead>
      <tbody>
        {table_body}
      </tbody>
    </table>
  </div>

  <footer>
    Generated offline by <code>conformal-rca</code>.
  </footer>
</div>
</body>
</html>
"""


def write_audit_html(
    output_path: str | Path,
    *,
    incident_name: str,
    inject_time: int,
    alpha: float,
    method: str,
    scorer_name: str,
    q_hat: float,
    confidence_set: Sequence[str],
    probs: Mapping[str, float],
    raw_scores: Mapping[str, float],
    top_metric_per_service: Mapping[str, str],
    symptom_ratio: Mapping[str, float] | None = None,
    latency_ms: float = 0.0,
    calibration_source: str = "Split Conformal",
    modality_mask: str | None = None,
    hierarchical_set: Sequence[tuple[str, str]] | None = None,
    top_operations: Mapping[str, str] | None = None,
    top_log_templates: Mapping[str, str] | None = None,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    content = render_audit_html(
        incident_name=incident_name,
        inject_time=inject_time,
        alpha=alpha,
        method=method,
        scorer_name=scorer_name,
        q_hat=q_hat,
        confidence_set=confidence_set,
        probs=probs,
        raw_scores=raw_scores,
        top_metric_per_service=top_metric_per_service,
        symptom_ratio=symptom_ratio,
        latency_ms=latency_ms,
        calibration_source=calibration_source,
        modality_mask=modality_mask,
        hierarchical_set=hierarchical_set,
        top_operations=top_operations,
        top_log_templates=top_log_templates,
    )
    out.write_text(content, encoding="utf-8")
    return out
