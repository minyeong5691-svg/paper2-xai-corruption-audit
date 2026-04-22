"""Friedman non-parametric test + Nemenyi post-hoc as robustness check.

Since Levene's test rejected homoscedasticity for all 4 configs,
this provides a non-parametric alternative to the parametric ANOVA.

Design: Each corruption is a "block" (subject), methods are "treatments".
Friedman tests whether the median ranks differ across methods.
"""
import json
import numpy as np
from pathlib import Path
from scipy import stats
from itertools import combinations
import sys
sys.stdout.reconfigure(encoding='utf-8')

DATA_DIR = Path(__file__).parent
OUTPUT = DATA_DIR / "friedman_results.json"

with open(DATA_DIR / "analyze_vit_h3_results.json") as f:
    h3_data = json.load(f)

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
SHARED_METHODS = ["integrated_gradients", "smoothgrad", "gradient_shap"]
METHOD_LABELS = ["IG", "SmoothGrad", "GradSHAP"]

results = {}

print("=" * 70)
print("FRIEDMAN NON-PARAMETRIC TEST (robustness check for ANOVA)")
print("=" * 70)

for dataset in ["cifar10", "cifar100"]:
    for arch in ["resnet", "vit"]:
        config_key = f"{arch}_{dataset}"
        summary = h3_data["all_data_summary"].get(config_key, {})
        if not summary:
            continue

        # Build matrix: rows = corruptions (blocks), cols = methods (treatments)
        # Each cell = severity-3 Spearman
        matrix = []
        for corr in CORRUPTIONS:
            row = []
            for method in SHARED_METHODS:
                val = summary.get(method, {}).get(corr, 0)
                row.append(val if val else 0)
            matrix.append(row)

        matrix = np.array(matrix)  # (15, 3)

        # Friedman test
        stat, p = stats.friedmanchisquare(*[matrix[:, j] for j in range(matrix.shape[1])])

        # Compute mean ranks
        ranks = np.zeros_like(matrix)
        for i in range(len(CORRUPTIONS)):
            order = np.argsort(-matrix[i])  # descending
            for rank_pos, idx in enumerate(order):
                ranks[i, idx] = rank_pos + 1
        mean_ranks = ranks.mean(axis=0)

        # Nemenyi post-hoc (critical difference)
        k = len(SHARED_METHODS)  # 3
        n = len(CORRUPTIONS)     # 15
        # q_alpha for k=3, alpha=0.05: ~2.343 (from Nemenyi table)
        q_alpha = 2.343
        cd = q_alpha * np.sqrt(k * (k + 1) / (6 * n))

        # Pairwise comparisons
        pairwise = []
        for i, j in combinations(range(k), 2):
            diff = abs(mean_ranks[i] - mean_ranks[j])
            sig = diff > cd
            pairwise.append({
                "pair": f"{METHOD_LABELS[i]} vs {METHOD_LABELS[j]}",
                "rank_diff": float(diff),
                "critical_difference": float(cd),
                "significant": bool(sig),
            })

        key = f"{arch}_{dataset}"
        results[key] = {
            "friedman_stat": float(stat),
            "friedman_p": float(p),
            "significant": bool(p < 0.05),
            "mean_ranks": {METHOD_LABELS[i]: float(mean_ranks[i]) for i in range(k)},
            "nemenyi_cd": float(cd),
            "pairwise": pairwise,
            "n_blocks": n,
            "n_treatments": k,
        }

        print(f"\n  {key}:")
        print(f"    Friedman chi2 = {stat:.2f}, p = {p:.4e} {'***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'}")
        print(f"    Mean ranks: {', '.join(f'{METHOD_LABELS[i]}={mean_ranks[i]:.2f}' for i in range(k))}")
        print(f"    Nemenyi CD = {cd:.3f}")
        for pw in pairwise:
            sig_str = "***" if pw["significant"] else "ns"
            print(f"    {pw['pair']}: rank_diff={pw['rank_diff']:.2f} (CD={pw['critical_difference']:.2f}) {sig_str}")

# Cross-architecture Friedman (pooling corruptions across architectures)
print(f"\n\n--- CROSS-ARCHITECTURE: Pooled Friedman ---")
for dataset in ["cifar10", "cifar100"]:
    # Stack ResNet + ViT: 30 blocks × 3 methods
    pooled = []
    for arch in ["resnet", "vit"]:
        config_key = f"{arch}_{dataset}"
        summary = h3_data["all_data_summary"].get(config_key, {})
        if not summary:
            continue
        for corr in CORRUPTIONS:
            row = [summary.get(m, {}).get(corr, 0) or 0 for m in SHARED_METHODS]
            pooled.append(row)

    pooled = np.array(pooled)
    stat, p = stats.friedmanchisquare(*[pooled[:, j] for j in range(pooled.shape[1])])

    ranks = np.zeros_like(pooled)
    for i in range(len(pooled)):
        order = np.argsort(-pooled[i])
        for rank_pos, idx in enumerate(order):
            ranks[i, idx] = rank_pos + 1
    mean_ranks = ranks.mean(axis=0)

    results[f"pooled_{dataset}"] = {
        "friedman_stat": float(stat),
        "friedman_p": float(p),
        "significant": bool(p < 0.05),
        "mean_ranks": {METHOD_LABELS[i]: float(mean_ranks[i]) for i in range(len(SHARED_METHODS))},
        "n_blocks": len(pooled),
    }
    print(f"  pooled_{dataset} (n={len(pooled)}): chi2={stat:.2f}, p={p:.4e}")
    print(f"    Ranks: {', '.join(f'{METHOD_LABELS[i]}={mean_ranks[i]:.2f}' for i in range(len(SHARED_METHODS)))}")

with open(OUTPUT, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to: {OUTPUT}")
