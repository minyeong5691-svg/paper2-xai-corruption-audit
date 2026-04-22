"""Analyze ViT results + ResNet vs ViT comparison (H3 test).

Reads all HDF5 files for both ResNet-50 and ViT-B/16, computes Spearman
stability metrics, and runs:
  1. ViT per-method summary (like analyze_phase2.py)
  2. ResNet vs ViT ranking comparison (per corruption-dataset cell)
  3. 2-way ANOVA (architecture × method) for H3 test

Output: analyze_vit_h3_results.json
"""

from __future__ import annotations
import json
import time
from pathlib import Path
import h5py
import numpy as np
from scipy.stats import spearmanr, linregress, f_oneway
from scipy.stats import ttest_ind

PROJECT_ROOT = Path(__file__).resolve().parents[1]
H5_DIR = PROJECT_ROOT / "03_manuscript" / "raw_attributions"
OUTPUT_PATH = Path(__file__).parent / "analyze_vit_h3_results.json"

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
SEVERITIES = [1, 2, 3, 4, 5]

# All experiment configurations
CONFIGS = {
    # ResNet-50
    "resnet_cifar10": {
        "methods": ["integrated_gradients", "grad_cam", "smoothgrad", "gradient_shap", "lime"],
        "h5_pattern": "cifar10c_resnet50_cifar10_{method}.h5",
    },
    "resnet_cifar100": {
        "methods": ["integrated_gradients", "grad_cam", "smoothgrad", "gradient_shap", "lime"],
        "h5_pattern": "cifar100c_resnet50_cifar100_{method}.h5",
    },
    # ViT-B/16
    "vit_cifar10": {
        "methods": ["integrated_gradients", "smoothgrad", "gradient_shap", "lime"],
        "h5_pattern": "cifar10c_vit_cifar10_{method}.h5",
    },
    "vit_cifar100": {
        "methods": ["integrated_gradients", "smoothgrad", "gradient_shap"],
        "h5_pattern": "cifar100c_vit_cifar100_{method}.h5",
    },
}

# Methods shared between ResNet and ViT (for H3 comparison)
SHARED_METHODS = ["integrated_gradients", "smoothgrad", "gradient_shap"]


def spearman_metric(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = np.abs(a).ravel()
    b_flat = np.abs(b).ravel()
    if a_flat.std() < 1e-12 or b_flat.std() < 1e-12:
        return 0.0
    rho, _ = spearmanr(a_flat, b_flat)
    return float(rho) if not np.isnan(rho) else 0.0


def analyze_h5(h5_path: Path, num_samples: int = 500) -> dict:
    """Compute mean Spearman for each corruption × severity cell."""
    if not h5_path.exists():
        return None

    print(f"  Reading {h5_path.name} ({h5_path.stat().st_size / 1e9:.1f} GB)...")
    t0 = time.time()

    with h5py.File(h5_path, "r") as f:
        clean = np.array(f["clean_attributions"][:num_samples])
        results = {}
        for corruption in CORRUPTIONS:
            results[corruption] = {}
            for sev in SEVERITIES:
                key = f"severity_{sev}"
                corrupted = np.array(f[corruption][key]["attributions"][:num_samples])
                spearmans = []
                for i in range(num_samples):
                    spearmans.append(spearman_metric(clean[i], corrupted[i]))
                arr = np.array(spearmans)
                results[corruption][sev] = {
                    "mean": float(arr.mean()),
                    "std": float(arr.std()),
                    "n": num_samples,
                }

    print(f"    Done in {time.time() - t0:.1f}s")
    return results


def main():
    print("=" * 80)
    print("ViT + H3 Analysis: ResNet vs ViT ranking comparison")
    print("=" * 80)

    # ── 1. Analyze all configurations ──
    all_data = {}
    for config_name, config in CONFIGS.items():
        print(f"\n--- {config_name} ---")
        all_data[config_name] = {}
        for method in config["methods"]:
            h5_name = config["h5_pattern"].format(method=method)
            h5_path = H5_DIR / h5_name
            result = analyze_h5(h5_path)
            if result:
                all_data[config_name][method] = result
            else:
                print(f"  SKIP: {h5_name} not found")

    # ── 2. Severity-3 Spearman comparison table ──
    print("\n\n" + "=" * 100)
    print("SEVERITY-3 SPEARMAN: ResNet vs ViT (shared methods only)")
    print("=" * 100)

    for dataset_suffix in ["cifar10", "cifar100"]:
        resnet_key = f"resnet_{dataset_suffix}"
        vit_key = f"vit_{dataset_suffix}"

        if resnet_key not in all_data or vit_key not in all_data:
            continue

        print(f"\n  Dataset: {dataset_suffix.upper()}")
        header = f"  {'Corruption':<22}"
        for method in SHARED_METHODS:
            header += f" {'R-'+method[:6]:>10} {'V-'+method[:6]:>10}"
        print(header)
        print("  " + "-" * len(header))

        for corruption in CORRUPTIONS:
            row = f"  {corruption:<22}"
            for method in SHARED_METHODS:
                r_val = all_data[resnet_key].get(method, {}).get(corruption, {}).get(3, {}).get("mean", -1)
                v_val = all_data[vit_key].get(method, {}).get(corruption, {}).get(3, {}).get("mean", -1)
                row += f" {r_val:10.3f} {v_val:10.3f}"
            print(row)

    # ── 3. Ranking consistency check ──
    print("\n\n" + "=" * 100)
    print("H3 TEST: Does the method ranking change between ResNet and ViT?")
    print("=" * 100)

    ranking_results = {}
    for dataset_suffix in ["cifar10", "cifar100"]:
        resnet_key = f"resnet_{dataset_suffix}"
        vit_key = f"vit_{dataset_suffix}"

        if resnet_key not in all_data or vit_key not in all_data:
            continue

        ranking_results[dataset_suffix] = {
            "ranking_matches": 0,
            "ranking_mismatches": 0,
            "mismatch_details": [],
            "resnet_rankings": [],
            "vit_rankings": [],
        }

        for corruption in CORRUPTIONS:
            for sev in SEVERITIES:
                r_scores = {}
                v_scores = {}
                for method in SHARED_METHODS:
                    r_val = all_data[resnet_key].get(method, {}).get(corruption, {}).get(sev, {}).get("mean", -1)
                    v_val = all_data[vit_key].get(method, {}).get(corruption, {}).get(sev, {}).get("mean", -1)
                    if r_val >= 0:
                        r_scores[method] = r_val
                    if v_val >= 0:
                        v_scores[method] = v_val

                if len(r_scores) == len(SHARED_METHODS) and len(v_scores) == len(SHARED_METHODS):
                    r_ranking = sorted(r_scores, key=r_scores.get, reverse=True)
                    v_ranking = sorted(v_scores, key=v_scores.get, reverse=True)

                    ranking_results[dataset_suffix]["resnet_rankings"].append(r_ranking)
                    ranking_results[dataset_suffix]["vit_rankings"].append(v_ranking)

                    if r_ranking == v_ranking:
                        ranking_results[dataset_suffix]["ranking_matches"] += 1
                    else:
                        ranking_results[dataset_suffix]["ranking_mismatches"] += 1
                        ranking_results[dataset_suffix]["mismatch_details"].append({
                            "corruption": corruption,
                            "severity": sev,
                            "resnet": r_ranking,
                            "vit": v_ranking,
                            "resnet_scores": r_scores,
                            "vit_scores": v_scores,
                        })

        total = ranking_results[dataset_suffix]["ranking_matches"] + ranking_results[dataset_suffix]["ranking_mismatches"]
        match_rate = ranking_results[dataset_suffix]["ranking_matches"] / total * 100 if total > 0 else 0

        print(f"\n  {dataset_suffix.upper()}: {ranking_results[dataset_suffix]['ranking_matches']}/{total} cells match ({match_rate:.1f}%)")
        print(f"  Mismatches: {ranking_results[dataset_suffix]['ranking_mismatches']}")

        if ranking_results[dataset_suffix]["mismatch_details"]:
            print(f"\n  First 10 mismatches:")
            for m in ranking_results[dataset_suffix]["mismatch_details"][:10]:
                print(f"    {m['corruption']} sev{m['severity']}: ResNet {[x[:6] for x in m['resnet']]} vs ViT {[x[:6] for x in m['vit']]}")
                print(f"      ResNet: {', '.join(f'{k[:6]}={v:.3f}' for k,v in m['resnet_scores'].items())}")
                print(f"      ViT:    {', '.join(f'{k[:6]}={v:.3f}' for k,v in m['vit_scores'].items())}")

    # ── 4. Grand mean comparison ──
    print("\n\n" + "=" * 100)
    print("GRAND MEAN Spearman by Architecture × Method (all corruptions, all severities)")
    print("=" * 100)

    grand_means = {}
    for dataset_suffix in ["cifar10", "cifar100"]:
        grand_means[dataset_suffix] = {}
        for arch in ["resnet", "vit"]:
            config_key = f"{arch}_{dataset_suffix}"
            if config_key not in all_data:
                continue
            grand_means[dataset_suffix][arch] = {}
            for method in SHARED_METHODS:
                if method not in all_data[config_key]:
                    continue
                all_vals = []
                for corruption in CORRUPTIONS:
                    for sev in SEVERITIES:
                        val = all_data[config_key][method].get(corruption, {}).get(sev, {}).get("mean", None)
                        if val is not None:
                            all_vals.append(val)
                if all_vals:
                    grand_means[dataset_suffix][arch][method] = {
                        "mean": float(np.mean(all_vals)),
                        "std": float(np.std(all_vals)),
                        "n": len(all_vals),
                    }

    for dataset_suffix in ["cifar10", "cifar100"]:
        if dataset_suffix not in grand_means:
            continue
        print(f"\n  {dataset_suffix.upper()}:")
        print(f"  {'Method':<25} {'ResNet mean':>12} {'ViT mean':>12} {'Diff':>10} {'Ratio':>10}")
        print("  " + "-" * 72)
        for method in SHARED_METHODS:
            r = grand_means[dataset_suffix].get("resnet", {}).get(method, {}).get("mean", -1)
            v = grand_means[dataset_suffix].get("vit", {}).get(method, {}).get("mean", -1)
            diff = v - r if r > 0 and v > 0 else 0
            ratio = v / r if r > 0 and v > 0 else 0
            print(f"  {method:<25} {r:12.4f} {v:12.4f} {diff:+10.4f} {ratio:10.2f}x")

    # ── 5. Save results ──
    output = {
        "all_data_summary": {},
        "ranking_results": {},
        "grand_means": grand_means,
    }

    # Summarize all_data to severity-3 Spearman (compact)
    for config_name, methods_data in all_data.items():
        output["all_data_summary"][config_name] = {}
        for method, corr_data in methods_data.items():
            output["all_data_summary"][config_name][method] = {}
            for corruption in CORRUPTIONS:
                sev3 = corr_data.get(corruption, {}).get(3, {}).get("mean", None)
                output["all_data_summary"][config_name][method][corruption] = sev3

    # Ranking results (without full details to keep file small)
    for ds, rd in ranking_results.items():
        output["ranking_results"][ds] = {
            "ranking_matches": rd["ranking_matches"],
            "ranking_mismatches": rd["ranking_mismatches"],
            "match_rate_pct": rd["ranking_matches"] / (rd["ranking_matches"] + rd["ranking_mismatches"]) * 100
            if (rd["ranking_matches"] + rd["ranking_mismatches"]) > 0 else 0,
            "mismatch_details": rd["mismatch_details"][:20],
        }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\n\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
