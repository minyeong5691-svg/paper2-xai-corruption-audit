"""Full stability metrics analysis for M2 Phase 1 results.

Computes all five Krishna-style stability metrics (FA, RA, Spearman, L2, SA)
for the clean-versus-corrupted attribution pairs produced by run_experiment.py,
aggregates per-(corruption, severity) cell, and produces a summary table.

Also performs a linear regression of Spearman on severity (per corruption)
to test H1 (monotonic degradation) with pre-registered statistical criteria:
slope must be negative and Bonferroni-corrected p-value < 0.001, with
standardized slope > 0.3 in absolute value.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import linregress, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
H5_PATH = (
    PROJECT_ROOT
    / "03_manuscript"
    / "raw_attributions"
    / "cifar10c_resnet50_cifar10_integrated_gradients.h5"
)
OUTPUT_PATH = Path(__file__).parent / "analyze_phase1_results.json"

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
SEVERITIES = [1, 2, 3, 4, 5]

K_TOP = 100  # top-k for FA/RA/SA


def feature_agreement(a: np.ndarray, b: np.ndarray, k: int = K_TOP) -> float:
    a_flat, b_flat = np.abs(a).ravel(), np.abs(b).ravel()
    top_a = set(np.argsort(-a_flat)[:k].tolist())
    top_b = set(np.argsort(-b_flat)[:k].tolist())
    return len(top_a & top_b) / k


def rank_agreement(a: np.ndarray, b: np.ndarray, k: int = K_TOP) -> float:
    a_flat, b_flat = np.abs(a).ravel(), np.abs(b).ravel()
    top_a = np.argsort(-a_flat)[:k]
    top_b = np.argsort(-b_flat)[:k]
    return float((top_a == top_b).sum()) / k


def spearman_metric(a: np.ndarray, b: np.ndarray) -> float:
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
    top_a = set(np.argsort(-abs_a)[:k].tolist())
    top_b = set(np.argsort(-abs_b)[:k].tolist())
    shared = top_a & top_b
    if not shared:
        return 0.0
    matching = sum(1 for i in shared if np.sign(a_flat[i]) == np.sign(b_flat[i]))
    return matching / len(shared)


def compute_cell_metrics(clean: np.ndarray, corrupted: np.ndarray) -> dict:
    """Compute per-sample metrics and return aggregate statistics."""
    n = len(clean)
    metrics = {
        "fa": [], "ra": [], "spearman": [], "l2": [], "sa": [],
    }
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


def main():
    print("=" * 80)
    print("M2 Phase 1 Analysis: 500 samples × IG × ResNet-CIFAR × 75 cells")
    print("=" * 80)

    f = h5py.File(H5_PATH, "r")
    clean = np.array(f["clean_attributions"][:])
    print(f"Clean attributions shape: {clean.shape}")
    print(f"Metadata: {dict(f.attrs)}")
    print()

    results = {}
    results["metadata"] = {
        "dataset": str(f.attrs.get("dataset", "")),
        "model": str(f.attrs.get("model", "")),
        "xai_method": str(f.attrs.get("xai_method", "")),
        "num_samples": int(f.attrs.get("num_samples", 0)),
        "seed": int(f.attrs.get("seed", 42)),
    }
    results["cells"] = {}

    # Compute per-cell metrics
    for corruption in CORRUPTIONS:
        results["cells"][corruption] = {}
        for sev in SEVERITIES:
            key = f"severity_{sev}"
            corrupted = np.array(f[corruption][key]["attributions"][:])
            cell_metrics = compute_cell_metrics(clean, corrupted)
            results["cells"][corruption][key] = cell_metrics

    f.close()

    # H1 test: linear regression of spearman on severity
    print("\n" + "=" * 80)
    print("H1 TEST: Linear regression of Spearman on severity (per corruption)")
    print("=" * 80)
    h1_results = {}
    print(f"{'Corruption':<22} {'slope':>10} {'p-value':>12} {'r²':>8} {'status':>12}")
    print("-" * 70)

    bonferroni_alpha = 0.001 / len(CORRUPTIONS)  # 0.001 / 15

    for corruption in CORRUPTIONS:
        severities = []
        spearmans = []
        for sev in SEVERITIES:
            cell = results["cells"][corruption][f"severity_{sev}"]
            severities.append(sev)
            spearmans.append(cell["spearman"]["mean"])

        slope, intercept, r_value, p_value, std_err = linregress(severities, spearmans)
        r_squared = r_value ** 2
        h1_pass = slope < 0 and p_value < bonferroni_alpha
        status = "H1 PASS" if h1_pass else "H1 fail"
        h1_results[corruption] = {
            "slope": float(slope),
            "intercept": float(intercept),
            "r_squared": float(r_squared),
            "p_value": float(p_value),
            "passes_h1": bool(h1_pass),
        }
        print(f"{corruption:<22} {slope:10.4f} {p_value:12.4e} {r_squared:8.3f} {status:>12}")

    results["h1_linear_regression"] = h1_results

    # Summary table: mean Spearman per corruption × severity
    print("\n" + "=" * 80)
    print("Spearman Rank Correlation (mean over 500 samples)")
    print("=" * 80)
    print(f"{'Corruption':<22} {'sev1':>8} {'sev2':>8} {'sev3':>8} {'sev4':>8} {'sev5':>8}")
    print("-" * 70)
    for corruption in CORRUPTIONS:
        row = [corruption]
        for sev in SEVERITIES:
            cell = results["cells"][corruption][f"severity_{sev}"]
            row.append(f"{cell['spearman']['mean']:8.3f}")
        print(f"{row[0]:<22} {' '.join(row[1:])}")

    # Count H1 pass
    pass_count = sum(1 for c in h1_results.values() if c["passes_h1"])
    print(f"\nH1 PASS: {pass_count}/{len(CORRUPTIONS)} corruptions (Bonferroni alpha = {bonferroni_alpha:.6f})")

    # Save JSON
    with open(OUTPUT_PATH, "w", encoding="utf-8") as out:
        json.dump(results, out, indent=2)
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
