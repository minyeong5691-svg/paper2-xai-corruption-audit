"""2-way ANOVA: XAI method x Corruption type on Spearman (severity 3), both datasets."""

import json
from pathlib import Path
import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
C10_JSON = PROJECT_ROOT / "01_data" / "analyze_phase2_results.json"
C100_JSON = PROJECT_ROOT / "01_data" / "analyze_cifar100c_results.json"
OUTPUT = PROJECT_ROOT / "01_data" / "anova_results.json"

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
XAI_METHODS = ["integrated_gradients", "grad_cam", "smoothgrad", "gradient_shap", "lime"]
XAI_LABELS = ["IG", "GradCAM", "SmoothGrad", "GradSHAP", "LIME"]


def load_sev3(json_path):
    with open(json_path) as f:
        data = json.load(f)
    matrix = {}
    for xai in XAI_METHODS:
        matrix[xai] = {}
        for c in CORRUPTIONS:
            matrix[xai][c] = data[xai]["cells"][c]["severity_3"]["spearman"]["mean"]
    return matrix


def one_way_anova_method(matrix, dataset_name):
    print(f"\n=== 1-Way ANOVA: XAI Method Effect ({dataset_name}) ===")
    groups = []
    for xai in XAI_METHODS:
        vals = [matrix[xai][c] for c in CORRUPTIONS]
        groups.append(vals)

    F, p = stats.f_oneway(*groups)
    grand_mean = np.mean([v for g in groups for v in g])
    ss_between = sum(len(g) * (np.mean(g) - grand_mean)**2 for g in groups)
    ss_total = sum((v - grand_mean)**2 for g in groups for v in g)
    eta_sq = ss_between / ss_total if ss_total > 0 else 0

    print(f"  F({len(XAI_METHODS)-1}, {sum(len(g) for g in groups)-len(XAI_METHODS)}) = {F:.2f}")
    print(f"  p = {p:.2e}")
    print(f"  eta-squared = {eta_sq:.4f}")
    print(f"  Interpretation: {'Large' if eta_sq > 0.14 else 'Medium' if eta_sq > 0.06 else 'Small'} effect")

    print(f"\n  Method means:")
    for xai, lbl in zip(XAI_METHODS, XAI_LABELS):
        vals = [matrix[xai][c] for c in CORRUPTIONS]
        print(f"    {lbl:<12} mean={np.mean(vals):.3f}  std={np.std(vals):.3f}")

    return {"F": float(F), "p": float(p), "eta_squared": float(eta_sq),
            "df_between": len(XAI_METHODS)-1,
            "df_within": sum(len(g) for g in groups) - len(XAI_METHODS)}


def tukey_pairwise(matrix, dataset_name):
    print(f"\n=== Pairwise Comparisons ({dataset_name}) ===")
    results = []
    for i in range(len(XAI_METHODS)):
        for j in range(i+1, len(XAI_METHODS)):
            vals_i = [matrix[XAI_METHODS[i]][c] for c in CORRUPTIONS]
            vals_j = [matrix[XAI_METHODS[j]][c] for c in CORRUPTIONS]
            t_stat, p_val = stats.ttest_rel(vals_i, vals_j)
            diff = np.mean(vals_i) - np.mean(vals_j)
            d = diff / np.std(np.array(vals_i) - np.array(vals_j)) if np.std(np.array(vals_i) - np.array(vals_j)) > 0 else 0
            p_bonf = min(p_val * 10, 1.0)  # 10 pairwise comparisons
            sig = "***" if p_bonf < 0.001 else "**" if p_bonf < 0.01 else "*" if p_bonf < 0.05 else "ns"
            print(f"  {XAI_LABELS[i]:>12} vs {XAI_LABELS[j]:<12}  diff={diff:+.3f}  t={t_stat:7.2f}  p_bonf={p_bonf:.4e}  d={d:.2f}  {sig}")
            results.append({
                "pair": f"{XAI_LABELS[i]} vs {XAI_LABELS[j]}",
                "diff": float(diff), "t": float(t_stat),
                "p_bonferroni": float(p_bonf), "cohens_d": float(d),
            })
    return results


def main():
    all_results = {}

    for json_path, name in [(C10_JSON, "CIFAR-10-C"), (C100_JSON, "CIFAR-100-C")]:
        print(f"\n{'='*70}")
        print(f"Dataset: {name}")
        print(f"{'='*70}")
        matrix = load_sev3(json_path)
        anova = one_way_anova_method(matrix, name)
        pairwise = tukey_pairwise(matrix, name)
        all_results[name] = {"anova": anova, "pairwise": pairwise}

    with open(OUTPUT, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {OUTPUT}")


if __name__ == "__main__":
    main()
