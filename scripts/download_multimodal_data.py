"""Download full RCAEval RE1, RE2, and RE3 multimodal telemetry from Hugging Face."""

from __future__ import annotations

import os

os.environ["HF_HUB_DISABLE_XET"] = "1"

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = Path(os.environ.get("RCAEVAL_DATA_DIR", ROOT / "data" / "rcaeval"))


def should_download(rel_path: str) -> bool:
    if rel_path in {"cases.parquet", "README.md"}:
        return True
    return rel_path.startswith(
        (
            "re1ob_",
            "re1ss_",
            "re1tt_",
            "re2ob_",
            "re2ss_",
            "re2tt_",
            "re3ob_",
            "re3ss_",
            "re3tt_",
        )
    )


def fetch_one(rel_path: str) -> str:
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
    done_n = len(wanted) - len(missing)
    print(f"Target files: {len(wanted)}, already on disk: {done_n}, missing: {len(missing)}")

    if not missing:
        print("All 735-case files already present.")
        return

    missing.sort(key=lambda p: (1 if p.endswith("traces.parquet") else 0, p))
    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_one, f): f for f in missing}
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 50 == 0 or done == len(missing):
                print(f"Progress: {done}/{len(missing)} downloaded", flush=True)

    metrics_n = len(list(TARGET_DIR.rglob("metrics.parquet")))
    logs_n = len(list(TARGET_DIR.rglob("logs.parquet")))
    traces_n = len(list(TARGET_DIR.rglob("traces.parquet")))
    print(f"Completed: {metrics_n} metrics.parquet, {logs_n} logs.parquet, {traces_n} traces.parquet.")


if __name__ == "__main__":
    main()
