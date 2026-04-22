"""Bootstrap 95% CI + Tukey HSD + Shapiro-Wilk for manuscript reporting.

Reads analyze_vit_h3_results.json, computes:
  1. Bootstrap 95% CI (1000 resamples) for grand mean Spearman per method
  2. Tukey HSD post-hoc comparisons
  3. Shapiro-Wilk normality test on residuals

Output: bootstrap_tukey_results.json
"""
import json
import numpy as np
from pathlib import Path
from scipy import stats
from itertools import combinations

DATA_DIR = Path(__file__).parent
OUTPUT = DATA_DIR / "bootstrap_tukey_results.json"

with open(DATA_DIR / "analyze_vit_h3_results.json") as f:
    h3_data = json.load(f)

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
SHARED_METHODS = ["integrated_gradients", "smoothgrad", "gradient_shap"]
DATASETS = ["cifar10", "cifar100"]
N_BOOTSTRAP = 1000
np.random.seed(42)

results = {}

for dataset in DATASETS:
    results[dataset] = {}
    for arch in ["resnet", "vit"]:
        config_key = f"{arch}_{dataset}"
        summary = h3_data["all_data_summary"].get(config_key, {})
        if not summary:
            continue

        key = f"{arch}_{dataset}"
        results[dataset][key] = {"bootstrap_ci": {}, "tukey_hsd": [], "shapiro_wilk": {}}

        # Collect severity-3 vectors
        vectors = {}
        for method in SHARED_METHODS:
            if method in summary:
                vectors[method] = np.array([summary[method].get(c, 0) for c in CORRUPTIONS])

        # 1. Bootstrap 95% CI
        for method, vec in vectors.items():
            boot_means = []
            for _ in range(N_BOOTSTRAP):
                sample = np.random.choice(vec, size=len(vec), replace=True)
                boot_means.append(sample.mean())
            boot_means = np.array(boot_means)
            ci_lo = float(np.percentile(boot_means, 2.5))
            ci_hi = float(np.percentile(boot_means, 97.5))
            results[dataset][key]["bootstrap_ci"][method] = {
                "mean": float(vec.mean()),
                "ci_95_lower": ci_lo,
                "ci_95_upper": ci_hi,
                "ci_width": ci_hi - ci_lo,
            }
            print(f"  {key} {method[:10]}: mean={vec.mean():.4f} 95%CI=[{ci_lo:.4f}, {ci_hi:.4f}]")

        # 2. Tukey HSD (using scipy pairwise with pooled std)
        all_vals = np.concatenate(list(vectors.values()))
        all_labels = []
        for m, v in vectors.items():
            all_labels.extend([m] * len(v))

        methods_list = list(vectors.keys())
        n_groups = len(methods_list)
        n_per = len(CORRUPTIONS)
        grand_mean = all_vals.mean()
        ms_within = sum(np.sum((v - v.mean())**2) for v in vectors.values()) / (len(all_vals) - n_groups)
        q_crit = 3.44  # approximate q for k=3, df=42, alpha=0.05

        for m1, m2 in combinations(methods_list, 2):
            diff = vectors[m1].mean() - vectors[m2].mean()
            se = np.sqrt(ms_within / n_per)
            q_stat = abs(diff) / se
            significant = q_stat > q_crit
            results[dataset][key]["tukey_hsd"].append({
                "pair": f"{m1[:6]} vs {m2[:6]}",
                "diff": float(diff),
                "q_stat": float(q_stat),
                "q_critical": q_crit,
                "significant": bool(significant),
            })
            sig_str = "***" if significant else "ns"
            print(f"  Tukey {key}: {m1[:10]} vs {m2[:10]}: diff={diff:+.4f} q={q_stat:.2f} {sig_str}")

        # 3. Shapiro-Wilk on residuals
        residuals = []
        for v in vectors.values():
            residuals.extend((v - v.mean()).tolist())
        W, p = stats.shapiro(residuals)
        results[dataset][key]["shapiro_wilk"] = {"W": float(W), "p": float(p),
                                                  "normal": bool(p > 0.05)}
        status = "NORMAL" if p > 0.05 else "NON-NORMAL"
        print(f"  Shapiro-Wilk {key}: W={W:.4f} p={p:.4f} → {status}")
        print()

with open(OUTPUT, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to: {OUTPUT}")
