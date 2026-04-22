"""Generate Figure 1: Spearman vs Severity grid plot (5 XAI × 15 corruptions × 2 datasets)."""

import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "03_manuscript" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C10_JSON = PROJECT_ROOT / "01_data" / "analyze_phase2_results.json"
C100_JSON = PROJECT_ROOT / "01_data" / "analyze_cifar100c_results.json"

CORRUPTIONS = [
    "brightness", "contrast", "fog", "defocus_blur",
    "snow", "pixelate", "impulse_noise", "motion_blur",
    "zoom_blur", "shot_noise", "gaussian_noise", "frost",
    "jpeg_compression", "glass_blur", "elastic_transform",
]
CORRUPTION_LABELS = [c.replace("_", " ").title() for c in CORRUPTIONS]
SEVERITIES = [1, 2, 3, 4, 5]
XAI_METHODS = ["smoothgrad", "grad_cam", "integrated_gradients", "gradient_shap", "lime"]
XAI_LABELS = ["SmoothGrad", "Grad-CAM", "IG", "GradientSHAP", "LIME"]
XAI_COLORS = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336"]
XAI_MARKERS = ["o", "s", "^", "D", "v"]


def load_spearman(json_path, xai, corruption):
    with open(json_path) as f:
        data = json.load(f)
    return [data[xai]["cells"][corruption][f"severity_{s}"]["spearman"]["mean"] for s in SEVERITIES]


def main():
    fig, axes = plt.subplots(5, 3, figsize=(14, 18), sharex=True, sharey=True)
    fig.suptitle(
        "Spearman Rank Correlation vs. Corruption Severity\n"
        "(solid = CIFAR-10-C, dashed = CIFAR-100-C, 500 samples per cell)",
        fontsize=14, fontweight="bold", y=0.995,
    )

    for idx, (corruption, label) in enumerate(zip(CORRUPTIONS, CORRUPTION_LABELS)):
        row, col = divmod(idx, 3)
        ax = axes[row, col]

        for xai, xlbl, color, marker in zip(XAI_METHODS, XAI_LABELS, XAI_COLORS, XAI_MARKERS):
            sp_c10 = load_spearman(C10_JSON, xai, corruption)
            sp_c100 = load_spearman(C100_JSON, xai, corruption)

            ax.plot(SEVERITIES, sp_c10, color=color, marker=marker, markersize=5,
                    linewidth=1.5, label=xlbl if idx == 0 else None)
            ax.plot(SEVERITIES, sp_c100, color=color, marker=marker, markersize=4,
                    linewidth=1.2, linestyle="--", alpha=0.6)

        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(0.5, 5.5)
        ax.set_xticks(SEVERITIES)
        ax.grid(True, alpha=0.3)
        if col == 0:
            ax.set_ylabel("Spearman ρ", fontsize=9)
        if row == 4:
            ax.set_xlabel("Severity", fontsize=9)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=10,
               bbox_to_anchor=(0.5, -0.01), frameon=True)

    plt.tight_layout(rect=[0, 0.02, 1, 0.97])

    out_pdf = FIG_DIR / "figure1_spearman_severity_grid.pdf"
    out_png = FIG_DIR / "figure1_spearman_severity_grid.png"
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")
    plt.close()


if __name__ == "__main__":
    main()
