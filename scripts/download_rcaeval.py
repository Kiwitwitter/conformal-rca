"""Download RCAEval RE1 (375 cases) and RE2 (270 cases) telemetry from Hugging Face."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = ROOT / "data" / "rcaeval"


def should_download(rel_path: str) -> bool:
    if rel_path in {"cases.parquet", "README.md"}:
        return True
    if rel_path.startswith(("re1ob_", "re1ss_", "re1tt_")):
        return True
    if rel_path.startswith(("re2ob_", "re2ss_", "re2tt_")):
        if rel_path.endswith(("inject_time.txt", "metrics.parquet")):
            return True
        if rel_path.startswith("re2ob_") and rel_path.endswith("_1/traces.parquet"):
            return True
        if rel_path.startswith("re2tt_") and (
            rel_path.endswith("_cpu_1/traces.parquet") or rel_path.endswith("_delay_1/traces.parquet")
        ):
            return True
    return False


def fetch_file(rel_path: str) -> str:
    local_file = TARGET_DIR / rel_path
    if local_file.exists() and local_file.stat().st_size > 0:
        return rel_path
    hf_hub_download(
        repo_id="phamquiluan/RCAEval",
        repo_type="dataset",
        filename=rel_path,
        local_dir=str(TARGET_DIR),
    )
    return rel_path


def main() -> None:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    all_files = api.list_repo_files(repo_id="phamquiluan/RCAEval", repo_type="dataset")
    wanted = [f for f in all_files if should_download(f)]
    missing = [f for f in wanted if not ((TARGET_DIR / f).exists() and (TARGET_DIR / f).stat().st_size > 0)]
    missing.sort(key=lambda p: (1 if p.endswith("traces.parquet") else 0, p))

    print(f"Downloading {len(missing)} missing files ({len(wanted)} total) to {TARGET_DIR}")
    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_file, f): f for f in missing}
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 50 == 0 or done == len(missing):
                print(f"  {done}/{len(missing)}", flush=True)

    n_metrics = len(list(TARGET_DIR.rglob("metrics.parquet")))
    n_traces = len(list(TARGET_DIR.rglob("traces.parquet")))
    print(f"Ready: {n_metrics} metrics.parquet cases, {n_traces} traces.parquet files.")


if __name__ == "__main__":
    main()
