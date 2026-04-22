"""GradientSHAP background size ablation: n={8,16,32,64}.

Runs on ResNet CIFAR-10 only (fast, ~30min total).
Tests 3 representative corruptions × 5 severities × 100 samples.
Compares mean Spearman stability across background sizes.
"""
import sys, time, json
import numpy as np
import torch
import h5py
from pathlib import Path
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_architecture"))

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "01_data" / "raw"
OUTPUT = Path(__file__).parent / "gradshap_ablation_results.json"

CORRUPTIONS = ["brightness", "gaussian_noise", "elastic_transform"]  # 3 representative
SEVERITIES = [1, 2, 3, 4, 5]
N_SAMPLES = 100
BACKGROUND_SIZES = [8, 16, 32, 64]
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

from models import load_resnet50_cifar10, cifar10_normalize

def load_cifar10c(corruption, severity):
    fpath = DATA_DIR / "cifar10c" / "CIFAR-10-C" / f"{corruption}.npy"
    all_data = np.load(fpath, mmap_mode="r")
    start = (severity - 1) * 10000
    return all_data[start:start + N_SAMPLES].copy()

def load_clean():
    import torchvision
    ds = torchvision.datasets.CIFAR10(root=str(DATA_DIR / "cifar10_clean"), train=False, download=False)
    return np.stack([np.array(ds[i][0]) for i in range(N_SAMPLES)])

def compute_gradshap(model, x, n_background):
    import shap
    background = torch.randn(n_background, *x.shape[1:], device=DEVICE)
    explainer = shap.GradientExplainer(model, background)
    sv, _ = explainer.shap_values(x, nsamples=20, ranked_outputs=1)
    return sv[0] if isinstance(sv, list) else sv

def spearman_metric(a, b):
    a_flat = np.abs(a).ravel()
    b_flat = np.abs(b).ravel()
    if a_flat.std() < 1e-12 or b_flat.std() < 1e-12:
        return 0.0
    rho, _ = spearmanr(a_flat, b_flat)
    return float(rho) if not np.isnan(rho) else 0.0

print(f"Device: {DEVICE}")
print(f"Background sizes: {BACKGROUND_SIZES}")
print(f"Corruptions: {CORRUPTIONS}")
print(f"Samples: {N_SAMPLES}")

model = load_resnet50_cifar10(DEVICE)
clean_images = load_clean()
clean_tensors = cifar10_normalize(clean_images, DEVICE)

results = {}

for n_bg in BACKGROUND_SIZES:
    print(f"\n{'='*60}")
    print(f"Background size: {n_bg}")
    print(f"{'='*60}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Compute clean attributions with this background size
    clean_attrs = []
    t0 = time.time()
    for i in range(N_SAMPLES):
        attr = compute_gradshap(model, clean_tensors[i:i+1], n_bg)
        clean_attrs.append(attr)
    clean_attrs = np.stack(clean_attrs)
    print(f"  Clean: {time.time()-t0:.1f}s")

    results[f"n={n_bg}"] = {}

    for corruption in CORRUPTIONS:
        results[f"n={n_bg}"][corruption] = {}
        for sev in SEVERITIES:
            corrupted = load_cifar10c(corruption, sev)
            corr_tensors = cifar10_normalize(corrupted, DEVICE)

            spearmans = []
            for i in range(N_SAMPLES):
                attr = compute_gradshap(model, corr_tensors[i:i+1], n_bg)
                spearmans.append(spearman_metric(clean_attrs[i], attr))

            mean_s = float(np.mean(spearmans))
            results[f"n={n_bg}"][corruption][f"sev{sev}"] = mean_s
            print(f"  {corruption} sev{sev}: Spearman={mean_s:.4f}")

    # Grand mean for this background size
    all_vals = []
    for c in CORRUPTIONS:
        for s in SEVERITIES:
            all_vals.append(results[f"n={n_bg}"][c][f"sev{s}"])
    gm = float(np.mean(all_vals))
    results[f"n={n_bg}"]["grand_mean"] = gm
    print(f"\n  Grand mean (n={n_bg}): {gm:.4f}")

# Summary
print(f"\n{'='*60}")
print("ABLATION SUMMARY")
print(f"{'='*60}")
print(f"  {'n_bg':>6} {'grand_mean':>12} {'brightness_s3':>15} {'gaussian_s3':>15} {'elastic_s3':>15}")
for n_bg in BACKGROUND_SIZES:
    gm = results[f"n={n_bg}"]["grand_mean"]
    b3 = results[f"n={n_bg}"]["brightness"]["sev3"]
    g3 = results[f"n={n_bg}"]["gaussian_noise"]["sev3"]
    e3 = results[f"n={n_bg}"]["elastic_transform"]["sev3"]
    print(f"  {n_bg:>6} {gm:>12.4f} {b3:>15.4f} {g3:>15.4f} {e3:>15.4f}")

with open(OUTPUT, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to: {OUTPUT}")
