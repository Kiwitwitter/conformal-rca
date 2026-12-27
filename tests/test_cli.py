"""CLI integration tests on CSV and Parquet inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from conformal_rca.cli import main as cli_main


def _write_case(path: Path, root_service: str, seed: int) -> int:
    rng = np.random.default_rng(seed)
    n = 100
    inject_time = 2050
    df = pd.DataFrame({"time": np.arange(2000, 2000 + n)})
    for svc in ("cart", "payment", "shipping", "catalog", "checkout"):
        cpu = rng.normal(10.0, 0.5, size=n)
        lat = rng.normal(15.0, 0.8, size=n)
        if svc == root_service:
            cpu[50:] += 20.0
            lat[50:] += 30.0
        df[f"{svc}_cpu"] = cpu
        df[f"{svc}_latency-90"] = lat
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
    return inject_time


def test_cli_calibrate_and_audit(tmp_path: Path, capsys) -> None:
    cal_rows = []
    services = ["cart", "payment", "shipping", "catalog", "checkout"]
    for idx in range(12):
        rc = services[idx % len(services)]
        ext = ".parquet" if idx % 2 == 0 else ".csv"
        fpath = tmp_path / f"case_{idx}{ext}"
        inj = _write_case(fpath, rc, seed=100 + idx)
        cal_rows.append({"metrics_path": fpath.name, "inject_time": inj, "root_cause": rc})

    manifest_csv = tmp_path / "manifest.csv"
    pd.DataFrame(cal_rows).to_csv(manifest_csv, index=False)
    cal_json = tmp_path / "calibration.json"

    rc_cal = cli_main(
        ["calibrate", "--manifest", str(manifest_csv), "--output", str(cal_json), "--alpha", "0.10"]
    )
    assert rc_cal == 0
    assert cal_json.exists()
    capsys.readouterr()

    audit_csv = tmp_path / "incident_new.csv"
    inj_new = _write_case(audit_csv, "payment", seed=999)
    before_sha = hashlib.sha256(audit_csv.read_bytes()).hexdigest()

    html_out = tmp_path / "report.html"
    json_out = tmp_path / "audit.json"
    rc_aud = cli_main(
        [
            "audit",
            "--input",
            str(audit_csv),
            "--inject-time",
            str(inj_new),
            "--calibration",
            str(cal_json),
            "--alpha",
            "0.10",
            "--html-report",
            str(html_out),
            "--json-output",
            str(json_out),
        ]
    )
    assert rc_aud == 0
    assert before_sha == hashlib.sha256(audit_csv.read_bytes()).hexdigest()

    stdout_payload = json.loads(capsys.readouterr().out)
    assert "payment" in stdout_payload["confidence_set"]
    assert stdout_payload["n_monitored_components"] == 5
    assert json_out.exists()
    assert html_out.exists()

    html_text = html_out.read_text(encoding="utf-8")
    assert "payment" in html_text
    assert "IN CONFIDENCE SET" in html_text
    assert "http://" not in html_text
    assert "https://" not in html_text
