"""
Orchestrator for the local GPU replication run: waits for the local vLLM server to come up,
then drives the three arms (baseline, anthropic, mem0) against the balanced 300-condition
manifest, in budget-protecting order (cheapest and most valuable first).

Usage:
    python run_local_all.py --smoke     # 10-condition pre-flight check across all 3 arms
    python run_local_all.py             # full 900-trial run (300 x 3 arms), with --resume
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import requests

from config import LOCAL_BASE_URL, LOCAL_MODEL

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Baseline first: cheapest (one call/trial, no summarizer) and the most valuable single
# number this run adds (the no-compaction reference for the Survival Amplification Factor).
ARMS = ["baseline", "anthropic", "mem0"]


def wait_for_server(timeout_s: int = 300, poll_s: int = 5) -> None:
    """Poll the vLLM OpenAI-compatible server's /v1/models endpoint until it responds."""
    models_url = LOCAL_BASE_URL.rstrip("/") + "/models"
    start = time.time()
    while time.time() - start < timeout_s:
        try:
            r = requests.get(models_url, timeout=5)
            if r.status_code == 200:
                print(f"vLLM server is up at {LOCAL_BASE_URL}")
                return
        except requests.exceptions.RequestException:
            pass
        print(f"Waiting for vLLM server at {LOCAL_BASE_URL} ...")
        time.sleep(poll_s)
    raise RuntimeError(f"vLLM server did not come up within {timeout_s}s")


def run_arm(pipeline: str, manifest_path: Path, output_path: Path) -> int:
    cmd = [
        sys.executable, "run_experiment.py",
        "--pipeline", pipeline,
        "--summarizer-model", LOCAL_MODEL,
        "--manifest", str(manifest_path),
        "--output", str(output_path),
        "--resume",
    ]
    print(f"\n=== Running arm: {pipeline}  ->  {output_path} ===")
    result = subprocess.run(cmd, cwd=Path(__file__).resolve().parent)
    return result.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run the 10-condition pre-flight check instead of the full 300-per-arm run")
    args = parser.parse_args()

    wait_for_server()

    if args.smoke:
        manifest = ROOT / "data" / "dataset_manifest_smoke10.json"
        suffix = "smoke"
    else:
        manifest = ROOT / "data" / "dataset_manifest_balanced300.json"
        suffix = "local"

    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} not found -- run make_balanced_subset.py first")

    exit_codes = {}
    for pipeline in ARMS:
        output_path = RESULTS_DIR / f"{suffix}_{pipeline}.jsonl"
        exit_codes[pipeline] = run_arm(pipeline, manifest, output_path)

    print("\n=== Summary ===")
    for pipeline, code in exit_codes.items():
        status = "OK" if code == 0 else f"FAILED (exit {code})"
        print(f"  {pipeline}: {status}")

    if any(code != 0 for code in exit_codes.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
