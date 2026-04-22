"""Full stability metrics analysis for M2 Phase 2 results (5 XAI methods).

Extends analyze_phase1.py by iterating over all five XAI attribution files
produced by M2 Phase 1 (Integrated Gradients) and M2 Phase 2
(GradCAM, SmoothGrad, GradientSHAP, LIME).

For each (xai_method × corruption × severity) cell it computes the five
Krishna-style stability metrics (FA, RA, Spearman, L2, SA), performs an
H1 linear regression of Spearman on severity, and saves a consolidated
JSON report.

Designed to be idempotent: missing HDF5 files are skipped with a warning
so the script can be run after partial completion of the 4-XAI chain.

Usage:
    python analyze_phase2.py
    python analyze_phase2.py --only grad_cam smoothgrad   # restrict set
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import linregress

PROJECT_ROOT = Path(__file__).resolve().parents[1]
H5_DIR = PROJECT_ROOT / "03_manuscript" / "raw_attributions"
OUTPUT_PATH = Path(__file__).parent / "analyze_phase2_results.json"

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
SEVERITIES = [1, 2, 3, 4, 5]

XAI_METHODS = [
    "integrated_gradients",
    "grad_cam",
    "smoothgrad",
    "gradient_shap",
    "lime",
]

DATASET = "cifar10c"
MODEL = "resnet50_cifar10"
K_TOP = 100


def h5_path(xai: str) -> Path:
    return H5_DIR / f"{DATASET}_{MODEL}_{xai}.h5"


def feature_agreement(a: np.ndarray, b: np.ndarray, k: int = K_TOP) -> float:
    a_flat, b_flat = np.abs(a).ravel(), np.abs(b).ravel()
    k_eff = min(k, a_flat.size)
    top_a = set(np.argsort(-a_flat)[:k_eff].tolist())
    top_b = set(np.argsort(-b_flat)[:k_eff].tolist())
    return len(top_a & top_b) / k_eff


def rank_agreement(a: np.ndarray, b: np.ndarray, k: int = K_TOP) -> float:
    a_flat, b_flat = np.abs(a).ravel(), np.abs(b).ravel()
    k_eff = min(k, a_flat.size)
    top_a = np.argsort(-a_flat)[:k_eff]
    top_b = np.argsort(-b_flat)[:k_eff]
    return float((top_a == top_b).sum()) / k_eff


def spearman_metric(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    a_flat, b_flat = np.abs(a).ravel(), np.abs(b).ravel()
    if a_flat.std() < 1e-12 or b_flat.std() < 1e-12:
        return 0.0
    rho, _ = spearmanr(a_flat, b_flat)
    return float(rho) if not np.isnan(rho) else 0.0


def l2_shift(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.ravel().astype(np.float64)
    b_flat = b.ravel().astype(np.float64)
    num = float(np.linalg.norm(a_flat - b_flat))
    den = float(np.linalg.norm(a_flat))
    return num / den if den > 1e-12 else 0.0


def sign_agreement(a: np.ndarray, b: np.ndarray, k: int = K_TOP) -> float:
    a_flat = a.ravel()
    b_flat = b.ravel()
    abs_a = np.abs(a_flat)
    abs_b = np.abs(b_flat)
    k_eff = min(k, a_flat.size)
    top_a = set(np.argsort(-abs_a)[:k_eff].tolist())
    top_b = set(np.argsort(-abs_b)[:k_eff].tolist())
    shared = top_a & top_b
    if not shared:
        return 0.0
    matching = sum(1 for i in shared if np.sign(a_flat[i]) == np.sign(b_flat[i]))
    return matching / len(shared)


def compute_cell_metrics(clean: np.ndarray, corrupted: np.ndarray) -> dict:
    n = len(clean)
    metrics = {"fa": [], "ra": [], "spearman": [], "l2": [], "sa": []}
    for i in range(n):
        metrics["fa"].append(feature_agreement(clean[i], corrupted[i]))
        metrics["ra"].append(rank_agreement(clean[i], corrupted[i]))
        metrics["spearman"].append(spearman_metric(clean[i], corrupted[i]))
        metrics["l2"].append(l2_shift(clean[i], corrupted[i]))
        metrics["sa"].append(sign_agreement(clean[i], corrupted[i]))

    result = {}
    for name, values in metrics.items():
        arr = np.array(values)
        result[name] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "sem": float(arr.std() / np.sqrt(n)),
            "median": float(np.median(arr)),
            "n": n,
        }
    return result


def analyze_single_xai(xai: str) -> dict:
    path = h5_path(xai)
    if not path.exists():
        print(f"  SKIP: {path.name} does not exist")
        return {"status": "missing"}

    print(f"\n{'=' * 70}")
    print(f"Analyzing: {xai}")
    print(f"  File: {path.name}")
    print(f"  Size: {path.stat().st_size / 1e6:.2f} MB")
    print(f"{'=' * 70}")

    t0 = time.time()
    f = h5py.File(path, "r")
    try:
        attrs = dict(f.attrs)
        clean = np.array(f["clean_attributions"][:])
        print(f"  attrs: {attrs}")
        print(f"  clean shape: {clean.shape}")

        result = {
            "status": "ok",
            "metadata": {
                "dataset": str(attrs.get("dataset", "")),
                "model": str(attrs.get("model", "")),
                "xai_method": str(attrs.get("xai_method", "")),
                "num_samples": int(attrs.get("num_samples", 0)),
                "seed": int(attrs.get("seed", 42)),
                "file_size_bytes": path.stat().st_size,
                "clean_shape": list(clean.shape),
            },
            "cells": {},
            "h1_linear_regression": {},
        }

        for corruption in CORRUPTIONS:
            result["cells"][corruption] = {}
            for sev in SEVERITIES:
                key = f"severity_{sev}"
                corrupted = np.array(f[corruption][key]["attributions"][:])
                result["cells"][corruption][key] = compute_cell_metrics(clean, corrupted)

        # H1 regression
        bonferroni_alpha = 0.001 / len(CORRUPTIONS)
        print(f"\n  {'Corruption':<22} {'slope':>10} {'p-value':>12} {'r²':>8} {'status':>12}")
        print("  " + "-" * 68)
        for corruption in CORRUPTIONS:
            severities = SEVERITIES
            spearmans = [
                result["cells"][corruption][f"severity_{s}"]["spearman"]["mean"]
                for s in SEVERITIES
            ]
            slope, intercept, r_value, p_value, std_err = linregress(severities, spearmans)
            h1_pass = slope < 0 and p_value < bonferroni_alpha
            status = "H1 PASS" if h1_pass else "H1 fail"
            result["h1_linear_regression"][corruption] = {
                "slope": float(slope),
                "intercept": float(intercept),
                "r_squared": float(r_value ** 2),
                "p_value": float(p_value),
                "passes_h1": bool(h1_pass),
            }
            print(f"  {corruption:<22} {slope:10.4f} {p_value:12.4e} {r_value**2:8.3f} {status:>12}")
    finally:
        f.close()

    print(f"\n  Elapsed: {time.time() - t0:.1f}s")
    return result


def cross_xai_summary(all_results: dict) -> None:
    """Print Spearman-severity table comparing all XAI methods."""
    print("\n\n" + "=" * 100)
    print("CROSS-XAI SUMMARY: mean Spearman at severity 3 (per corruption × XAI)")
    print("=" * 100)

    xai_present = [m for m in XAI_METHODS if all_results.get(m, {}).get("status") == "ok"]
    if not xai_present:
        print("No XAI methods analyzed. Exiting summary.")
        return

    header = f"{'Corruption':<22} " + " ".join(f"{m[:10]:>12}" for m in xai_present)
    print(header)
    print("-" * len(header))

    for corruption in CORRUPTIONS:
        row = [corruption]
        for xai in xai_present:
            cells = all_results[xai]["cells"]
            val = cells[corruption]["severity_3"]["spearman"]["mean"]
            row.append(f"{val:12.3f}")
        print(f"{row[0]:<22} " + " ".join(row[1:]))

    print("\n" + "=" * 100)
    print("H1 PASS count by XAI (Bonferroni strict, α = 6.7e-5)")
    print("=" * 100)
    for xai in xai_present:
        h1 = all_results[xai]["h1_linear_regression"]
        passes = sum(1 for v in h1.values() if v["passes_h1"])
        neg_slopes = sum(1 for v in h1.values() if v["slope"] < 0)
        print(f"  {xai:<22}  {passes}/{len(h1)} strict,  {neg_slopes}/{len(h1)} directional")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None,
                        help="Restrict to these XAI methods")
    args = parser.parse_args()

    methods = args.only if args.only else XAI_METHODS
    print("=" * 70)
    print("M2 Phase 2 Analysis: 5 XAI × 15 corruptions × 5 severities × 500 samples")
    print("=" * 70)
    print(f"XAI methods to analyze: {methods}")

    all_results = {}
    for xai in methods:
        all_results[xai] = analyze_single_xai(xai)

    cross_xai_summary(all_results)

    # Save JSON
    with open(OUTPUT_PATH, "w", encoding="utf-8") as out:
        json.dump(all_results, out, indent=2)
    print(f"\n\nResults saved to: {OUTPUT_PATH}")

    ok_count = sum(1 for v in all_results.values() if v.get("status") == "ok")
    missing_count = sum(1 for v in all_results.values() if v.get("status") == "missing")
    print(f"Analyzed: {ok_count}/{len(methods)} ({missing_count} missing)")


if __name__ == "__main__":
    main()
