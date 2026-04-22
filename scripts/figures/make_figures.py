"""Generate all manuscript figures for Paper 2.

Figures:
  Fig 1: Spearman severity grid (ResNet, already exists — regenerate with ViT)
  Fig 2: Cross-method heatmap at severity 3 (ResNet + ViT side by side)
  Fig 3: Architecture comparison bar chart (ResNet vs ViT grand means)
  Fig 4: Ranking consistency visualization
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path(__file__).parent
FIG_DIR = DATA_DIR.parent / "03_manuscript" / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Load data
with open(DATA_DIR / "analyze_vit_h3_results.json") as f:
    h3_data = json.load(f)

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
CORRUPTION_SHORT = [
    "gauss", "shot", "impulse",
    "defocus", "glass", "motion", "zoom",
    "snow", "frost", "fog", "bright",
    "contrast", "elastic", "pixel", "jpeg",
]

SHARED_METHODS = ["integrated_gradients", "smoothgrad", "gradient_shap"]
METHOD_LABELS = ["IG", "SmoothGrad", "GradSHAP"]
COLORS = {"IG": "#1f77b4", "SmoothGrad": "#2ca02c", "GradSHAP": "#d62728"}


def fig2_heatmap():
    """Fig 2: Severity-3 Spearman heatmap — ResNet vs ViT side by side."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    configs = [
        ("resnet_cifar10", "ResNet-50 CIFAR-10"),
        ("vit_cifar10", "ViT-B/16 CIFAR-10"),
        ("resnet_cifar100", "ResNet-50 CIFAR-100"),
        ("vit_cifar100", "ViT-B/16 CIFAR-100"),
    ]

    for idx, (config_key, title) in enumerate(configs):
        ax = axes[idx // 2][idx % 2]
        summary = h3_data["all_data_summary"].get(config_key, {})
        methods_avail = [m for m in SHARED_METHODS if m in summary]
        labels = [METHOD_LABELS[SHARED_METHODS.index(m)] for m in methods_avail]

        matrix = np.zeros((len(CORRUPTIONS), len(methods_avail)))
        for i, corr in enumerate(CORRUPTIONS):
            for j, method in enumerate(methods_avail):
                val = summary.get(method, {}).get(corr, 0)
                matrix[i, j] = val if val else 0

        im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_yticks(range(len(CORRUPTIONS)))
        ax.set_yticklabels(CORRUPTION_SHORT, fontsize=8)
        ax.set_title(title, fontsize=11, fontweight="bold")

        # Annotate values
        for i in range(len(CORRUPTIONS)):
            for j in range(len(methods_avail)):
                val = matrix[i, j]
                color = "white" if val < 0.3 or val > 0.7 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=7, color=color)

    fig.colorbar(im, ax=axes, shrink=0.6, label="Spearman Rank Correlation")
    fig.suptitle("Severity-3 Attribution Stability: ResNet-50 vs ViT-B/16",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    for ext in ["pdf", "png"]:
        fig.savefig(FIG_DIR / f"figure2_heatmap_resnet_vit.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Fig 2 saved.")


def fig3_architecture_comparison():
    """Fig 3: Grand mean Spearman bar chart — ResNet vs ViT."""
    grand = h3_data["grand_means"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for idx, dataset in enumerate(["cifar10", "cifar100"]):
        ax = axes[idx]
        x = np.arange(len(SHARED_METHODS))
        width = 0.35

        resnet_vals = [grand[dataset]["resnet"][m]["mean"] for m in SHARED_METHODS]
        vit_vals = [grand[dataset]["vit"][m]["mean"] for m in SHARED_METHODS]

        bars1 = ax.bar(x - width/2, resnet_vals, width, label="ResNet-50",
                       color="#4472C4", edgecolor="black", linewidth=0.5)
        bars2 = ax.bar(x + width/2, vit_vals, width, label="ViT-B/16",
                       color="#ED7D31", edgecolor="black", linewidth=0.5)

        # Value labels
        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_xlabel("Attribution Method", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(METHOD_LABELS, fontsize=9)
        ax.set_title(f"CIFAR-{dataset[5:]}", fontsize=11, fontweight="bold")
        ax.set_ylim(0, 0.95)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Grand Mean Spearman Correlation", fontsize=10)
    fig.suptitle("Attribution Stability by Architecture and Method",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()

    for ext in ["pdf", "png"]:
        fig.savefig(FIG_DIR / f"figure3_architecture_comparison.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Fig 3 saved.")


def fig4_ranking_consistency():
    """Fig 4: Ranking consistency — 150 cells, color-coded match/mismatch."""
    ranking = h3_data["ranking_results"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for idx, dataset in enumerate(["cifar10", "cifar100"]):
        ax = axes[idx]
        rd = ranking[dataset]

        # Create 15×5 grid (corruption × severity)
        grid = np.ones((15, 5))  # 1 = match (green)
        for mm in rd["mismatch_details"]:
            corr_idx = CORRUPTIONS.index(mm["corruption"])
            sev_idx = mm["severity"] - 1
            grid[corr_idx, sev_idx] = 0  # 0 = mismatch (red)

        cmap = matplotlib.colors.ListedColormap(["#FF4444", "#44BB44"])
        ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=1)

        ax.set_xticks(range(5))
        ax.set_xticklabels([f"Sev {s}" for s in range(1, 6)], fontsize=9)
        ax.set_yticks(range(15))
        ax.set_yticklabels(CORRUPTION_SHORT, fontsize=8)

        match_pct = rd["ranking_matches"] / (rd["ranking_matches"] + rd["ranking_mismatches"]) * 100
        ax.set_title(f"CIFAR-{dataset[5:]}: {match_pct:.0f}% match ({rd['ranking_matches']}/{rd['ranking_matches']+rd['ranking_mismatches']})",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("Severity Level", fontsize=10)

    axes[0].set_ylabel("Corruption Type", fontsize=10)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor="#44BB44", label="Ranking matches"),
                       Patch(facecolor="#FF4444", label="Ranking differs")]
    fig.legend(handles=legend_elements, loc="lower center", ncol=2, fontsize=10,
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Method Ranking Consistency: ResNet-50 vs ViT-B/16\n(SmoothGrad > IG > GradientSHAP)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])

    for ext in ["pdf", "png"]:
        fig.savefig(FIG_DIR / f"figure4_ranking_consistency.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Fig 4 saved.")


def fig5_anova_effect_sizes():
    """Fig 5: ANOVA effect sizes — method vs architecture η²."""
    with open(DATA_DIR / "full_anova_results.json") as f:
        anova = json.load(f)

    fig, ax = plt.subplots(figsize=(8, 5))

    datasets = ["cifar10", "cifar100"]
    labels = ["CIFAR-10", "CIFAR-100"]
    x = np.arange(len(datasets))
    width = 0.25

    method_eta = [anova["twoway_anova_h3"][d]["method_effect"]["eta_squared"] for d in datasets]
    arch_eta = [anova["twoway_anova_h3"][d]["architecture_effect"]["eta_squared"] for d in datasets]
    inter_eta = [anova["twoway_anova_h3"][d]["interaction_arch_x_method"]["eta_squared"] for d in datasets]

    ax.bar(x - width, method_eta, width, label="Method (H2)", color="#4472C4", edgecolor="black")
    ax.bar(x, arch_eta, width, label="Architecture", color="#ED7D31", edgecolor="black")
    ax.bar(x + width, inter_eta, width, label="Arch × Method (H3)", color="#A5A5A5", edgecolor="black")

    # Value labels
    for i, (m, a, inter) in enumerate(zip(method_eta, arch_eta, inter_eta)):
        ax.text(i - width, m + 0.01, f"{m:.3f}", ha="center", fontsize=8)
        ax.text(i, a + 0.01, f"{a:.3f}", ha="center", fontsize=8)
        ax.text(i + width, inter + 0.01, f"{inter:.3f}", ha="center", fontsize=8)

    # Significance markers
    for i, d in enumerate(datasets):
        p_inter = anova["twoway_anova_h3"][d]["interaction_arch_x_method"]["p"]
        if p_inter < 0.05:
            ax.text(i + width, inter_eta[i] + 0.02, "*", ha="center", fontsize=14, color="red")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Effect Size (η²)", fontsize=11)
    ax.set_title("Two-Way ANOVA Effect Sizes: Method Dominates, Architecture Minimal",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.0)

    plt.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIG_DIR / f"figure5_anova_effect_sizes.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Fig 5 saved.")


if __name__ == "__main__":
    print("Generating figures...")
    fig2_heatmap()
    fig3_architecture_comparison()
    fig4_ranking_consistency()
    fig5_anova_effect_sizes()
    print(f"\nAll figures saved to: {FIG_DIR}")
