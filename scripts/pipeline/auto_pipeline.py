"""Auto-pipeline that waits for CIFAR-10-C download to complete,
then automatically runs extraction + verification + smoke test.

This script is designed to run in the background alongside (or after) the
Python download process started by data_download.py. It polls for the target
file size every 60 seconds, and once the .tar reaches ~2.9 GB, it triggers
the full M1 Phase B completion chain automatically:

    1. Extract CIFAR-10-C.tar -> .npy files
    2. Verify 15 corruption files + structure
    3. Run pipeline_test.py (5 XAI methods single sample)
    4. Run run_experiment.py --test (10 samples smoke run)
    5. Write summary to auto_pipeline_result.json

The user can return to the Claude session at any time and ask for a status
check. All output is written to auto_pipeline.log, which Claude can read
to report the current state.

Usage:
    python auto_pipeline.py &
    (or via Claude background task)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "01_data" / "raw"
ARCH_ROOT = PROJECT_ROOT / "02_architecture"
TAR_PATH = DATA_ROOT / "CIFAR-10-C.tar"
TARGET_SIZE_BYTES = 2_900_000_000  # ~2.9 GB (Zenodo CIFAR-10-C.tar actual size)
POLL_INTERVAL_SEC = 60
MAX_WAIT_HOURS = 6  # safety timeout

LOG_PATH = Path(__file__).parent / "auto_pipeline.log"
RESULT_PATH = Path(__file__).parent / "auto_pipeline_result.json"


def log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def wait_for_download() -> bool:
    """Poll for the tar file to reach target size. Returns True on success."""
    log(f"Waiting for {TAR_PATH.name} to reach {TARGET_SIZE_BYTES / 1e9:.1f} GB...")

    start = time.time()
    last_size = 0
    stuck_count = 0

    while True:
        elapsed = time.time() - start
        if elapsed > MAX_WAIT_HOURS * 3600:
            log(f"TIMEOUT after {MAX_WAIT_HOURS} hours. Aborting.")
            return False

        if not TAR_PATH.exists():
            log("Tar file not yet created, waiting...")
            time.sleep(POLL_INTERVAL_SEC)
            continue

        curr_size = TAR_PATH.stat().st_size
        percent = (curr_size / TARGET_SIZE_BYTES) * 100
        speed_mb_per_min = ((curr_size - last_size) / 1e6) / (POLL_INTERVAL_SEC / 60)

        log(
            f"Progress: {curr_size / 1e6:7.1f} MB "
            f"({percent:5.1f}%)  "
            f"speed: {speed_mb_per_min:5.1f} MB/min"
        )

        if curr_size >= TARGET_SIZE_BYTES * 0.99:
            log(f"Download COMPLETE: {curr_size / 1e9:.2f} GB")
            return True

        # Detect stuck download
        if curr_size == last_size and curr_size > 0:
            stuck_count += 1
            if stuck_count >= 5:
                log(f"Download appears stuck at {curr_size / 1e6:.1f} MB. Aborting.")
                return False
        else:
            stuck_count = 0

        last_size = curr_size
        time.sleep(POLL_INTERVAL_SEC)


def run_step(name: str, cmd: list) -> dict:
    """Run a shell command and capture result."""
    log(f"--- Running: {name} ---")
    log(f"Command: {' '.join(cmd)}")
    start = time.time()
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
            timeout=3600,
        )
        elapsed = time.time() - start
        stdout_tail = "\n".join(result.stdout.splitlines()[-20:])
        stderr_tail = "\n".join(result.stderr.splitlines()[-10:])
        log(f"Exit code: {result.returncode}  elapsed: {elapsed:.1f}s")
        if stdout_tail:
            log(f"stdout (last 20 lines):\n{stdout_tail}")
        if stderr_tail and result.returncode != 0:
            log(f"stderr (last 10 lines):\n{stderr_tail}")

        return {
            "name": name,
            "returncode": result.returncode,
            "elapsed_sec": round(elapsed, 1),
            "passed": result.returncode == 0,
            "stdout_tail": stdout_tail,
            "stderr_tail": stderr_tail,
        }
    except subprocess.TimeoutExpired:
        log(f"TIMEOUT on {name}")
        return {"name": name, "passed": False, "error": "timeout"}
    except Exception as e:
        log(f"ERROR on {name}: {e}")
        return {"name": name, "passed": False, "error": str(e)}


def main():
    log("=" * 60)
    log("AUTO-PIPELINE START")
    log("=" * 60)

    # Stage 1: Wait for download
    if not wait_for_download():
        log("FAIL: Download did not complete successfully.")
        with open(RESULT_PATH, "w", encoding="utf-8") as f:
            json.dump({"status": "FAIL", "stage": "download"}, f, indent=2)
        sys.exit(1)

    # Stage 2: Extract + verify
    extract_result = run_step(
        "Extract + Verify CIFAR-10-C",
        [
            sys.executable,
            str(PROJECT_ROOT / "01_data" / "data_download.py"),
            "--dataset", "cifar10c",
            "--verify",
            "--extract",
        ],
    )

    if not extract_result["passed"]:
        log("FAIL: Extraction or verification failed.")
        with open(RESULT_PATH, "w", encoding="utf-8") as f:
            json.dump({"status": "FAIL", "stage": "extract", "details": extract_result}, f, indent=2)
        sys.exit(1)

    # Stage 3: pipeline_test.py (all 5 XAI methods, single random sample)
    pipeline_result = run_step(
        "pipeline_test.py (5 XAI methods)",
        [sys.executable, str(PROJECT_ROOT / "01_data" / "pipeline_test.py")],
    )

    # Stage 4: run_experiment.py --test (10 samples smoke run with IG on ResNet-50)
    smoke_result = run_step(
        "run_experiment.py --test (IG on ResNet-50)",
        [
            sys.executable,
            str(ARCH_ROOT / "run_experiment.py"),
            "--dataset", "cifar10c",
            "--model", "resnet50",
            "--xai", "integrated_gradients",
            "--test",
        ],
    )

    # Final result
    overall_pass = (
        extract_result["passed"]
        and pipeline_result["passed"]
        and smoke_result["passed"]
    )

    result = {
        "status": "PASS" if overall_pass else "PARTIAL",
        "timestamp": datetime.now().isoformat(),
        "stages": [extract_result, pipeline_result, smoke_result],
    }

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    log("=" * 60)
    log(f"AUTO-PIPELINE DONE: {result['status']}")
    log(f"Results: {RESULT_PATH}")
    log("=" * 60)


if __name__ == "__main__":
    # Clear previous log
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    main()
