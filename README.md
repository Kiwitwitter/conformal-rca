# conformal-rca

`conformal-rca` wraps point-estimate microservice anomaly scorers with distribution-free conformal prediction to construct candidate root-cause sets with finite-sample coverage guarantees. It operates offline on exported CSV or Parquet metric snapshots and optional OpenTelemetry trace tables, supporting split calibration (LAC and RAPS) as well as online Adaptive Conformal Inference (ACI) under topology and fault-regime shifts.

## Installation

```bash
pip install -e .
```

To install test, benchmark, and plotting dependencies:

```bash
pip install -e ".[dev]"
```

## CLI Usage

Audit a single exported incident table (`.parquet`, `.csv`, or `.tsv`) and write an offline HTML report:

```bash
conformal-rca audit \
  --input data/rcaeval/re1tt_ts-order-service_cpu_1/metrics.parquet \
  --inject-time 1692569339 \
  --alpha 0.10 \
  --scorer topo_hybrid \
  --html-report results/sample_trainticket_audit.html
```

Fit a split-conformal threshold from a manifest of labeled historical incidents (`metrics_path`, `inject_time`, `root_cause`), then audit against that calibration file:

```bash
conformal-rca calibrate \
  --manifest historical_incidents.csv \
  --alpha 0.10 \
  --method lac \
  --scorer topo_hybrid \
  --output calibration_90.json

conformal-rca audit \
  --input exported_metrics.csv \
  --inject-time 1700000300 \
  --calibration calibration_90.json \
  --html-report report.html
```

Supported `--scorer` options: `topo_hybrid` (default), `nsigma`, `baro`, and `microrca`. Supported `--method` options: `lac` (default) and `raps`.

## Reproducing the RCAEval Experiments

1. Download the public RCAEval RE1 (375 cases) and RE2 (270 cases) telemetry tables from Hugging Face:
   ```bash
   python scripts/download_rcaeval.py
   ```
2. Run the 645-incident evaluation and write summary statistics to `results/rcaeval_645_results.json`:
   ```bash
   python scripts/run_benchmark.py
   ```
3. Regenerate the PDF figures under `paper/figures/`:
   ```bash
   python paper/generate_figures.py
   ```
4. Run the test suite:
   ```bash
   pytest
   ```

## Repository Layout

- `src/conformal_rca/`: Python package (`scorers.py`, `conformal.py`, `report.py`, `cli.py`)
- `tests/`: Unit and CLI tests
- `scripts/`: Dataset fetch and 645-case benchmark scripts
- `results/`: Benchmark output JSON and sample HTML diagnostic report
- `paper/`: LaTeX source (`main.tex`, `references.bib`), figure script, and compiled 4-page PDF (`main.pdf`)

## Citation

```bibtex
@article{zhang2026conformalrca,
  author  = {Zhang, Peng},
  title   = {Distribution-Free Root-Cause Set Localization for Cloud-Native Microservices Under Telemetry Drift},
  year    = {2026},
  note    = {Manuscript and open-source software, \url{https://github.com/Kiwitwitter/conformal-rca}}
}
```

## Author & Disclaimer

Peng Zhang (Independent Researcher, `peng.padd@gmail.com`).

This work was conducted independently outside of the author's employment without using any proprietary resources. Released under the MIT License.
