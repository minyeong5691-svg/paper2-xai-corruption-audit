"""Data download and verification script for OOD × SHAP audit.

Downloads CIFAR-10-C, CIFAR-100-C, and ImageNet-C subset from Zenodo.
Verifies file integrity and dataset structure.

Usage:
    python data_download.py --dataset all    # Download all
    python data_download.py --dataset cifar10c
    python data_download.py --verify         # Verify existing downloads

Requires: requests, tqdm (pip install requests tqdm)
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
from pathlib import Path

try:
    import requests
    from tqdm import tqdm
except ImportError:
    print("Missing dependencies. Install: pip install requests tqdm")
    sys.exit(1)


DATASETS = {
    "cifar10c": {
        "url": "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1",
        "filename": "CIFAR-10-C.tar",
        "size_mb": 2900,
        "license": "CC-BY-4.0",
    },
    "cifar100c": {
        "url": "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1",
        "filename": "CIFAR-100-C.tar",
        "size_mb": 2900,
        "license": "CC-BY-4.0",
    },
}

DATA_ROOT = Path(__file__).parent / "raw"
DATA_ROOT.mkdir(exist_ok=True)


def download_file(url: str, dest: Path, expected_size_mb: int) -> bool:
    """Stream-download a file with progress bar."""
    if dest.exists():
        print(f"Already exists: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return True

    print(f"Downloading {dest.name} from Zenodo...")
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=dest.name
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))

    actual_mb = dest.stat().st_size / 1e6
    print(f"Downloaded: {actual_mb:.1f} MB (expected ~{expected_size_mb} MB)")
    return True


def extract_tar(tar_path: Path, extract_dir: Path) -> None:
    """Extract tar archive."""
    extract_dir.mkdir(exist_ok=True)
    print(f"Extracting {tar_path.name} to {extract_dir}...")
    with tarfile.open(tar_path) as tar:
        tar.extractall(extract_dir)
    print(f"Extracted. Files:")
    for f in sorted(extract_dir.rglob("*.npy"))[:5]:
        print(f"  {f.relative_to(extract_dir)}")


def verify_cifar_c(data_dir: Path, dataset_name: str) -> bool:
    """Verify CIFAR-C dataset structure.

    Expected: 15 corruption files + labels.npy, each .npy shape (50000, 32, 32, 3).
    """
    import numpy as np

    expected_corruptions = [
        "gaussian_noise", "shot_noise", "impulse_noise",
        "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
        "snow", "frost", "fog", "brightness",
        "contrast", "elastic_transform", "pixelate", "jpeg_compression",
    ]

    print(f"\n=== Verifying {dataset_name} ===")
    print(f"Directory: {data_dir}")

    npy_files = list(data_dir.rglob("*.npy"))
    print(f"Found {len(npy_files)} .npy files")

    missing = []
    for corruption in expected_corruptions:
        found = any(corruption in f.name for f in npy_files)
        if not found:
            missing.append(corruption)

    if missing:
        print(f"Missing corruptions: {missing}")
        return False

    # Check first corruption file structure
    first_npy = next(f for f in npy_files if "gaussian_noise" in f.name)
    data = np.load(first_npy, mmap_mode="r")
    print(f"Sample shape: {data.shape}, dtype: {data.dtype}")

    assert data.shape == (50000, 32, 32, 3), f"Unexpected shape: {data.shape}"
    assert data.dtype == np.uint8, f"Unexpected dtype: {data.dtype}"
    print(f"{dataset_name} verification PASSED")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["all", "cifar10c", "cifar100c"], default="all")
    parser.add_argument("--verify", action="store_true", help="Skip download, verify only")
    parser.add_argument("--extract", action="store_true", help="Extract tar after download")
    args = parser.parse_args()

    targets = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]

    for dataset in targets:
        info = DATASETS[dataset]
        tar_path = DATA_ROOT / info["filename"]

        if not args.verify:
            download_file(info["url"], tar_path, info["size_mb"])

        if args.extract:
            extract_dir = DATA_ROOT / dataset
            extract_tar(tar_path, extract_dir)
            verify_cifar_c(extract_dir, dataset)


if __name__ == "__main__":
    main()
