"""Automated CIFAR-100-C pipeline: wait for download, extract, verify, run 5 XAI experiments.

Designed to run as a background task overnight. Polls CIFAR-100-C.tar until
download completes (file size stops growing), then runs the full pipeline.
"""

import os
import sys
import time
import subprocess
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "01_data" / "raw"
ARCH_DIR = PROJECT_ROOT / "02_architecture"
TAR_PATH = DATA_DIR / "CIFAR-100-C.tar"
EXTRACT_DIR = DATA_DIR / "cifar100c"
EXPECTED_SIZE = 2_900_000_000  # ~2.9 GB
LOG_PATH = PROJECT_ROOT / "01_data" / "auto_cifar100c_pipeline.log"

XAI_METHODS = ["integrated_gradients", "grad_cam", "smoothgrad", "gradient_shap", "lime"]


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def wait_for_download():
    log("=== Stage 1: Waiting for CIFAR-100-C.tar download ===")
    prev_size = -1
    stable_count = 0

    while True:
        if not TAR_PATH.exists():
            log("  File not found yet, waiting...")
            time.sleep(60)
            continue

        curr_size = TAR_PATH.stat().st_size
        curr_mb = curr_size / 1e6

        if curr_size == prev_size:
            stable_count += 1
            log(f"  Size stable: {curr_mb:.1f} MB (stable count: {stable_count}/5)")
            if stable_count >= 5 and curr_size > EXPECTED_SIZE * 0.95:
                log(f"  Download appears complete: {curr_mb:.1f} MB")
                return True
        else:
            stable_count = 0
            log(f"  Downloading: {curr_mb:.1f} MB / ~2920 MB ({curr_size*100/2920000000:.1f}%)")

        prev_size = curr_size
        time.sleep(120)


def extract_tar():
    log("=== Stage 2: Extracting CIFAR-100-C.tar ===")
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    with tarfile.open(TAR_PATH, "r") as tar:
        tar.extractall(path=EXTRACT_DIR)

    npy_files = list(EXTRACT_DIR.rglob("*.npy"))
    log(f"  Extracted {len(npy_files)} .npy files to {EXTRACT_DIR}")

    if len(npy_files) < 16:
        log(f"  WARNING: Expected 16+ .npy files, got {len(npy_files)}")
        return False
    return True


def download_cifar100_clean():
    log("=== Stage 3: Downloading CIFAR-100 clean test set ===")
    import torchvision
    clean_dir = DATA_DIR / "cifar100_clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    dataset = torchvision.datasets.CIFAR100(
        root=str(clean_dir), train=False, download=True
    )
    log(f"  CIFAR-100 test set: {len(dataset)} images")
    return True


def verify_checkpoint():
    log("=== Stage 4: Verifying ResNet-50 CIFAR-100 checkpoint ===")
    sys.path.insert(0, str(ARCH_DIR))
    import torch
    from models import load_resnet50_cifar100
    import torchvision
    import numpy as np

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"  Device: {device}")

    model = load_resnet50_cifar100(device=device)
    log("  Model loaded successfully")

    clean_dir = DATA_DIR / "cifar100_clean"
    dataset = torchvision.datasets.CIFAR100(
        root=str(clean_dir), train=False, download=False
    )

    correct = 0
    total = min(1000, len(dataset))
    from models import cifar100_normalize

    for i in range(total):
        img, label = dataset[i]
        img_np = np.array(img).reshape(1, 32, 32, 3)
        x = cifar100_normalize(img_np, device=device)
        with torch.no_grad():
            pred = model(x).argmax(dim=1).item()
        if pred == label:
            correct += 1

    acc = correct / total * 100
    log(f"  Accuracy on {total} test images: {acc:.2f}%")

    if acc < 60:
        log(f"  WARNING: Accuracy {acc:.2f}% is below 60%, checkpoint may be wrong")
        return False

    log(f"  Checkpoint verified: {acc:.2f}% accuracy")
    return True


def run_experiments():
    log("=== Stage 5: Running 5 XAI x 500 samples on CIFAR-100-C ===")
    results = {}

    for xai in XAI_METHODS:
        log(f"\n  --- {xai} ---")
        t0 = time.time()
        log_file = PROJECT_ROOT / "01_data" / f"run_cifar100c_{xai}.log"

        cmd = [
            sys.executable, str(ARCH_DIR / "run_experiment.py"),
            "--dataset", "cifar100c",
            "--model", "resnet50_cifar100",
            "--xai", xai,
            "--samples", "500",
        ]

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=7200,
                cwd=str(ARCH_DIR),
            )
            with open(log_file, "w", encoding="utf-8") as f:
                f.write(result.stdout)
                if result.stderr:
                    f.write("\n--- STDERR ---\n")
                    f.write(result.stderr)

            elapsed = time.time() - t0
            if result.returncode == 0:
                log(f"  {xai}: DONE in {elapsed/60:.1f} min (exit 0)")
                results[xai] = "ok"
            else:
                log(f"  {xai}: FAILED (exit {result.returncode}, {elapsed/60:.1f} min)")
                log(f"  stderr tail: {result.stderr[-200:] if result.stderr else 'none'}")
                results[xai] = "fail"
        except subprocess.TimeoutExpired:
            log(f"  {xai}: TIMEOUT after 2 hours")
            results[xai] = "timeout"
        except Exception as e:
            log(f"  {xai}: ERROR {e}")
            results[xai] = "error"

    ok = sum(1 for v in results.values() if v == "ok")
    log(f"\n  Results: {ok}/{len(XAI_METHODS)} succeeded")
    return results


def run_analysis():
    log("=== Stage 6: Running analysis on CIFAR-100-C results ===")
    analyze_script = PROJECT_ROOT / "01_data" / "analyze_phase2.py"

    cmd = [sys.executable, str(analyze_script)]
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=600,
        cwd=str(PROJECT_ROOT / "01_data"),
    )
    if result.returncode == 0:
        log("  Analysis completed successfully")
        log(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
    else:
        log(f"  Analysis failed (exit {result.returncode})")
        log(result.stderr[-300:] if result.stderr else "no stderr")


def main():
    log("=" * 70)
    log("CIFAR-100-C Overnight Pipeline Started")
    log("=" * 70)

    t_start = time.time()

    try:
        wait_for_download()
        if not extract_tar():
            log("ABORT: Extraction failed")
            return
        download_cifar100_clean()
        if not verify_checkpoint():
            log("WARNING: Checkpoint verification failed, proceeding anyway")
        run_experiments()
        run_analysis()
    except Exception as e:
        log(f"PIPELINE ERROR: {e}")
        import traceback
        log(traceback.format_exc())

    elapsed = (time.time() - t_start) / 3600
    log(f"\n{'=' * 70}")
    log(f"Pipeline completed in {elapsed:.1f} hours")
    log(f"{'=' * 70}")


if __name__ == "__main__":
    main()
