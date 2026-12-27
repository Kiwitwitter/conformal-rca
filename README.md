# conformal-rca

`conformal-rca` wraps point-estimate microservice anomaly scorers with distribution-free conformal prediction to construct candidate root-cause sets with finite-sample coverage guarantees. It operates offline on exported CSV or Parquet metric snapshots, OpenTelemetry trace tables, and container log exports, supporting split calibration (LAC and RAPS), modality-stratified Mondrian calibration, hierarchical service-by-mechanism Conformal Risk Control, and online Adaptive Conformal Inference (ACI) under topology and fault-regime shifts.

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

### Multimodal and Hierarchical Audit (`v0.2.0`)

Audit exported metrics together with optional OpenTelemetry `traces.parquet` and container `logs.parquet` using `M2-Topo-Hybrid` and hierarchical `Service x Fault-Mechanism` Conformal Risk Control:

```bash
conformal-rca audit-multimodal \
  --metrics data/rcaeval/re3ob_adservice_f3_1/metrics.parquet \
  --traces data/rcaeval/re3ob_adservice_f3_1/traces.parquet \
  --logs data/rcaeval/re3ob_adservice_f3_1/logs.parquet \
  --inject-time 1731903960 \
  --alpha 0.10 \
  --html-report results/sample_multimodal_audit.html
```

Missing modalities (`traces` or `logs` omitted) are handled with automatic modality-mask detection (`M`, `M+L`, `M+T`, or `M+L+T`) and Mondrian-stratified calibration (`ModalityMondrianCalibrator`).

## Reproducing the RCAEval Experiments

1. Download the public RCAEval RE1 (375 cases) and RE2 (270 cases) telemetry tables from Hugging Face:
   ```bash
   python scripts/download_rcaeval.py
   ```
2. Run the 645-incident evaluation and hyperparameter sensitivity audit:
   ```bash
   python scripts/run_benchmark.py
   python scripts/run_hyperparam_sensitivity.py
   ```
3. (Optional) Download full 735-case multimodal data (RE1 + RE2 + RE3), build the feature cache, and run the multimodal/hierarchical benchmark:
   ```bash
   python scripts/download_multimodal_data.py
   python scripts/build_multimodal_cache.py
   python scripts/run_multimodal_benchmark.py
   ```
4. Regenerate the PDF figures under `paper/figures/` and run the test suite:
   ```bash
   python paper/generate_figures.py
   pytest
   ```

## Repository Layout

- `src/conformal_rca/`: Python package (`scorers.py`, `conformal.py`, `multimodal.py`, `hierarchical.py`, `report.py`, `cli.py`)
- `tests/`: Unit and CLI test suites
- `scripts/`: Dataset downloaders, sensitivity audit, and 645/735-case benchmark scripts
- `results/`: Benchmark output JSON and sample HTML diagnostic reports
- `paper/`: 4-page *IEEE Networking Letters* LaTeX source (`main.tex`, `references.bib`), figure script, and compiled PDF (`main.pdf`)

## Citation

Software package (MIT License, maintained by Peng Zhang):

```bibtex
@software{zhang2026conformalrca_pkg,
  author  = {Zhang, Peng},
  title   = {conformal-rca: Distribution-Free Root-Cause Set Localization for Cloud-Native Microservices},
  version = {0.2.0},
  year    = {2026},
  url     = {https://github.com/Kiwitwitter/conformal-rca}
}
```

Companion manuscript:

```bibtex
@article{zhang2026conformalrca,
  author  = {Zhang, Peng and Liu, Chao},
  title   = {Distribution-Free Root-Cause Set Localization for Cloud-Native Microservices Under Telemetry Drift},
  year    = {2026},
  note    = {Submitted to IEEE Networking Letters}
}
```

## Software Copyright & Disclaimer

Software Copyright (c) 2026 Peng Zhang (Independent Researcher, `peng.padd@gmail.com`). Released under the MIT License.

This work was conducted independently outside of the author's employment without using any proprietary resources.
