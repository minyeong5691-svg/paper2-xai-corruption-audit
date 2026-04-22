"""Mixed-effects model robustness check using ResNet CIFAR-10 per-image data.

Model: Spearman ~ Method + (1|Corruption)
Tests whether method effect holds after accounting for corruption-level random intercepts.

Uses cell-level means (not per-image) due to HDF5 size constraints for ViT,
but demonstrates the approach on ResNet where files are manageable.
"""
import json
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
import sys
sys.stdout.reconfigure(encoding='utf-8')

DATA_DIR = Path(__file__).parent
OUTPUT = DATA_DIR / "mixed_effects_results.json"

# Load pre-computed results
with open(DATA_DIR / "analyze_vit_h3_results.json") as f:
    h3_data = json.load(f)

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
SEVERITIES = [1, 2, 3, 4, 5]
SHARED_METHODS = ["integrated_gradients", "smoothgrad", "gradient_shap"]
METHOD_CODES = {"integrated_gradients": 0, "smoothgrad": 1, "gradient_shap": 2}

print("=" * 70)
print("MIXED-EFFECTS MODEL ROBUSTNESS CHECK")
print("=" * 70)

try:
    import statsmodels.api as sm
    from statsmodels.regression.mixed_linear_model import MixedLM
    HAS_MIXEDLM = True
except ImportError:
    HAS_MIXEDLM = False
    print("  statsmodels not available, using manual approximation")

results = {}

for dataset in ["cifar10", "cifar100"]:
    for arch in ["resnet", "vit"]:
        config_key = f"{arch}_{dataset}"
        summary = h3_data["all_data_summary"].get(config_key, {})
        if not summary:
            continue

        # Build long-format data: each row = (method, corruption, severity, spearman)
        rows = []
        for method in SHARED_METHODS:
            if method not in summary:
                continue
            for corr_idx, corr in enumerate(CORRUPTIONS):
                for sev in SEVERITIES:
                    val = summary.get(method, {}).get(corr, None)
                    if val is not None:
                        rows.append({
                            "method": METHOD_CODES[method],
                            "method_name": method,
                            "corruption": corr_idx,
                            "corruption_name": corr,
                            "severity": sev,
                            "spearman": val,
                        })

        if not rows:
            continue

        import pandas as pd
        df = pd.DataFrame(rows)

        key = f"{arch}_{dataset}"
        print(f"\n--- {key} ---")
        print(f"  Rows: {len(df)}")

        if HAS_MIXEDLM and len(df) > 10:
            # Model: Spearman ~ Method + (1|Corruption)
            # Method as categorical
            df["method_cat"] = pd.Categorical(df["method"])

            try:
                model = MixedLM.from_formula(
                    "spearman ~ C(method)",
                    groups="corruption",
                    data=df
                )
                fit = model.fit(reml=True)

                results[key] = {
                    "converged": True,
                    "method_fixed_effects": {},
                    "random_effect_variance": float(fit.cov_re.iloc[0, 0]) if hasattr(fit.cov_re, 'iloc') else float(fit.cov_re),
                    "residual_variance": float(fit.scale),
                    "icc": None,
                    "aic": float(fit.aic),
                    "bic": float(fit.bic),
                    "n_groups": int(fit.ngrp[0]) if hasattr(fit.ngrp, '__getitem__') else int(fit.ngrp),
                }

                # ICC
                re_var = results[key]["random_effect_variance"]
                res_var = results[key]["residual_variance"]
                icc = re_var / (re_var + res_var)
                results[key]["icc"] = float(icc)

                print(f"  MixedLM converged: AIC={fit.aic:.1f}, BIC={fit.bic:.1f}")
                print(f"  Random effect variance (corruption): {re_var:.6f}")
                print(f"  Residual variance: {res_var:.6f}")
                print(f"  ICC (corruption): {icc:.4f}")
                print(f"\n  Fixed effects:")
                print(fit.summary().tables[1])

                # Extract p-values for method effects
                for param_name in fit.params.index:
                    if "method" in param_name.lower() or "C(" in param_name:
                        results[key]["method_fixed_effects"][param_name] = {
                            "coef": float(fit.params[param_name]),
                            "se": float(fit.bse[param_name]),
                            "z": float(fit.tvalues[param_name]),
                            "p": float(fit.pvalues[param_name]),
                        }

            except Exception as e:
                print(f"  MixedLM failed: {e}")
                results[key] = {"converged": False, "error": str(e)}
        else:
            # Fallback: simple group-level analysis
            print("  Using group-level fallback (no MixedLM)")
            group_means = df.groupby("method_name")["spearman"].agg(["mean", "std", "count"])
            results[key] = {
                "converged": False,
                "note": "MixedLM not available, group means reported",
                "group_means": group_means.to_dict(),
            }
            print(group_means)

# Cross-architecture mixed model (pooled)
print(f"\n\n--- POOLED: Architecture as fixed effect ---")
for dataset in ["cifar10", "cifar100"]:
    rows = []
    for arch in ["resnet", "vit"]:
        config_key = f"{arch}_{dataset}"
        summary = h3_data["all_data_summary"].get(config_key, {})
        if not summary:
            continue
        for method in SHARED_METHODS:
            if method not in summary:
                continue
            for corr_idx, corr in enumerate(CORRUPTIONS):
                val = summary.get(method, {}).get(corr, None)
                if val is not None:
                    rows.append({
                        "method": METHOD_CODES[method],
                        "architecture": 0 if arch == "resnet" else 1,
                        "arch_name": arch,
                        "corruption": corr_idx,
                        "spearman": val,
                    })

    if not rows:
        continue

    import pandas as pd
    df = pd.DataFrame(rows)

    if HAS_MIXEDLM and len(df) > 10:
        try:
            model = MixedLM.from_formula(
                "spearman ~ C(method) * C(architecture)",
                groups="corruption",
                data=df
            )
            fit = model.fit(reml=True)

            re_var = float(fit.cov_re.iloc[0, 0]) if hasattr(fit.cov_re, 'iloc') else float(fit.cov_re)
            res_var = float(fit.scale)
            icc = re_var / (re_var + res_var)

            results[f"pooled_{dataset}"] = {
                "converged": True,
                "icc": float(icc),
                "aic": float(fit.aic),
                "interaction_params": {},
            }

            print(f"\n  pooled_{dataset}: AIC={fit.aic:.1f}, ICC={icc:.4f}")
            print(f"\n  Fixed effects:")
            print(fit.summary().tables[1])

            for param_name in fit.params.index:
                results[f"pooled_{dataset}"]["interaction_params"][param_name] = {
                    "coef": float(fit.params[param_name]),
                    "p": float(fit.pvalues[param_name]),
                }

        except Exception as e:
            print(f"  Pooled MixedLM failed: {e}")
            results[f"pooled_{dataset}"] = {"converged": False, "error": str(e)}

print(f"\n\n{'='*70}")
print("SUMMARY")
print(f"{'='*70}")
for key, val in results.items():
    if val.get("converged"):
        print(f"  {key}: ICC={val.get('icc', 'N/A'):.4f}, AIC={val.get('aic', 'N/A'):.1f}")
    else:
        print(f"  {key}: {val.get('error', val.get('note', 'failed'))}")

with open(OUTPUT, "w") as f:
    json.dump(results, f, indent=2, default=str)
print(f"\nSaved to: {OUTPUT}")
