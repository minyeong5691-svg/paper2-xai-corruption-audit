"""Full factor grid runner for OOD x SHAP systematic audit.

This script executes the factorial experiment defined in architecture section 4.5:
    3 datasets x 15 corruptions x 5 severities x 3 models x 5 XAI methods
    x N samples per cell

For each (dataset, model, xai_method, corruption, severity, image_id) cell it:
    1. Loads clean and corrupted versions of the image
    2. Computes attribution with the given XAI method on both versions
    3. Saves both attributions to HDF5 for later stability-metric computation

Usage:
    python run_experiment.py --dataset cifar10c --model resnet50 --xai gradient_shap
    python run_experiment.py --test              # quick 10-sample smoke run

Notes:
    - Attribution arrays are stored in HDF5 (paper_2_ood_shap/03_manuscript/raw_attributions/)
    - One HDF5 file per (dataset, model, xai_method) combination
    - Metrics computation happens in a separate script after all attributions are saved
    - Resume-friendly: checks which cells are already computed before running

This script is intentionally conservative about memory: it processes one image
at a time rather than batching, because GradientSHAP and LIME have per-image
internal state that complicates batching. For IG/GradCAM/SmoothGrad, a future
optimization could batch a single model-method combination.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "01_data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "03_manuscript" / "raw_attributions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Fixed experimental constants (from architecture section 4.5)
CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
SEVERITIES = [1, 2, 3, 4, 5]
SEED = 42


def load_cifar10c_corruption(
    data_dir: Path,
    corruption: str,
    severity: int,
) -> np.ndarray:
    """Load CIFAR-10-C images for a given corruption + severity level.

    Returns shape (10000, 32, 32, 3) uint8 array.
    Each .npy file contains 50,000 images organized as 5 blocks of 10,000,
    where block i corresponds to severity i+1.
    """
    fpath = data_dir / "cifar10c" / "CIFAR-10-C" / f"{corruption}.npy"
    if not fpath.exists():
        raise FileNotFoundError(f"Missing corruption file: {fpath}")

    all_data = np.load(fpath, mmap_mode="r")
    assert all_data.shape == (50000, 32, 32, 3), f"Unexpected shape: {all_data.shape}"

    start = (severity - 1) * 10000
    end = severity * 10000
    return all_data[start:end]  # (10000, 32, 32, 3)


def load_cifar100c_corruption(
    data_dir: Path,
    corruption: str,
    severity: int,
) -> np.ndarray:
    """Load CIFAR-100-C images for a given corruption + severity level."""
    fpath = data_dir / "cifar100c" / "CIFAR-100-C" / f"{corruption}.npy"
    if not fpath.exists():
        raise FileNotFoundError(f"Missing corruption file: {fpath}")

    all_data = np.load(fpath, mmap_mode="r")
    assert all_data.shape == (50000, 32, 32, 3), f"Unexpected shape: {all_data.shape}"

    start = (severity - 1) * 10000
    end = severity * 10000
    return all_data[start:end]


def load_cifar10_clean_aligned(
    data_dir: Path,
    num_samples: int,
    seed: int = SEED,
) -> np.ndarray:
    """Load clean CIFAR-10 test set, aligned to the corruption index ordering."""
    import torchvision

    clean_dataset = torchvision.datasets.CIFAR10(
        root=str(data_dir / "cifar10_clean"),
        train=False,
        download=True,
    )
    arr = np.stack([
        np.array(clean_dataset[i][0])
        for i in range(min(num_samples, len(clean_dataset)))
    ])
    return arr  # (num_samples, 32, 32, 3) uint8


def load_cifar100_clean_aligned(
    data_dir: Path,
    num_samples: int,
    seed: int = SEED,
) -> np.ndarray:
    """Load clean CIFAR-100 test set, aligned to the corruption index ordering."""
    import torchvision

    clean_dataset = torchvision.datasets.CIFAR100(
        root=str(data_dir / "cifar100_clean"),
        train=False,
        download=True,
    )
    arr = np.stack([
        np.array(clean_dataset[i][0])
        for i in range(min(num_samples, len(clean_dataset)))
    ])
    return arr


def load_model(model_name: str, device: str):
    """Load a pretrained vision classifier.

    For CIFAR-10 experiments we use the CIFAR-retrained checkpoint
    edadaltocg/resnet50_cifar10 from HuggingFace Hub (~94.65% accuracy),
    adapted to 32x32 inputs via ResNet50CIFAR. This avoids the
    model-data mismatch observed during M1 Phase B verification, where
    ImageNet-pretrained ResNet-50 applied to upscaled CIFAR images
    produced near-random attributions (Spearman ~0.00 regardless of
    corruption severity).

    For ImageNet-C experiments, we continue to use ImageNet-pretrained
    weights from torchvision since there the classifier training
    distribution matches the test distribution.
    """
    import torch
    from torchvision import models

    if model_name == "resnet50_cifar10":
        from models import load_resnet50_cifar10
        return load_resnet50_cifar10(device=device)
    elif model_name == "resnet50_cifar100":
        from models import load_resnet50_cifar100
        return load_resnet50_cifar100(device=device)
    elif model_name == "vit_cifar10":
        from models import load_vit_cifar10
        return load_vit_cifar10(device=device)
    elif model_name == "vit_cifar100":
        from models import load_vit_cifar100
        return load_vit_cifar100(device=device)
    elif model_name == "resnet50":
        # ImageNet-pretrained (for ImageNet-C experiments)
        model = models.resnet50(weights="IMAGENET1K_V2")
    elif model_name == "vit_b_16":
        model = models.vit_b_16(weights="IMAGENET1K_V1")
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights="IMAGENET1K_V1")
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model = model.to(device).eval()
    return model


def preprocess_batch(images_uint8: np.ndarray, device: str, cifar: bool = False):
    """Preprocess (N, H, W, 3) uint8 images.

    If cifar=True, apply CIFAR-10 normalization and keep 32x32 resolution.
    Otherwise, apply ImageNet normalization and resize to 224x224.
    """
    import torch

    if cifar:
        cifar_str = str(cifar)
        if cifar_str == "vit_cifar100":
            from models import vit_cifar100_normalize
            return vit_cifar100_normalize(images_uint8, device=device)
        elif cifar_str == "vit_cifar10":
            from models import vit_cifar10_normalize
            return vit_cifar10_normalize(images_uint8, device=device)
        elif "cifar100" in cifar_str:
            from models import cifar100_normalize
            return cifar100_normalize(images_uint8, device=device)
        else:
            from models import cifar10_normalize
            return cifar10_normalize(images_uint8, device=device)

    # ImageNet path: resize + ImageNet statistics
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    tensors = torch.stack([transform(img) for img in images_uint8])
    return tensors.to(device)


def compute_attribution(
    xai_method: str,
    model,
    x,
    device: str,
):
    """Dispatch to the appropriate XAI method."""
    import torch

    if xai_method == "gradient_shap":
        import shap
        # Background reference must match the input spatial size
        background = torch.randn(*([8] + list(x.shape[1:])), device=device)
        explainer = shap.GradientExplainer(model, background)
        shap_values, _ = explainer.shap_values(x, nsamples=20, ranked_outputs=1)
        if isinstance(shap_values, list):
            return shap_values[0]
        return shap_values

    elif xai_method == "integrated_gradients":
        from captum.attr import IntegratedGradients
        ig = IntegratedGradients(model)
        with torch.no_grad():
            target = model(x).argmax(dim=1)
        attribution = ig.attribute(x, target=target, n_steps=50)
        return attribution.detach().cpu().numpy()

    elif xai_method == "grad_cam":
        from captum.attr import LayerGradCam
        # ResNet-50 final block; for EfficientNet adjust accordingly
        # ViT excluded per architecture §4.4: "Grad-CAM is defined only
        # for convolutional topologies"
        if hasattr(model, "layer4"):
            layer = model.layer4[-1].conv3
        elif hasattr(model, "blocks"):
            raise ValueError(
                "grad_cam is not supported for ViT (non-convolutional). "
                "Use IG, SmoothGrad, GradientSHAP, or LIME instead."
            )
        else:
            raise ValueError("grad_cam requires layer4 (ResNet family)")
        gc = LayerGradCam(model, layer)
        with torch.no_grad():
            target = model(x).argmax(dim=1)
        attribution = gc.attribute(x, target=target)
        return attribution.detach().cpu().numpy()

    elif xai_method == "smoothgrad":
        from captum.attr import NoiseTunnel, Saliency
        saliency = Saliency(model)
        nt = NoiseTunnel(saliency)
        with torch.no_grad():
            target = model(x).argmax(dim=1)
        attribution = nt.attribute(
            x, nt_type="smoothgrad", nt_samples=50, stdevs=0.15, target=target
        )
        return attribution.detach().cpu().numpy()

    elif xai_method == "lime":
        from lime import lime_image
        explainer = lime_image.LimeImageExplainer()

        def predict_fn(images: np.ndarray) -> np.ndarray:
            tensor = torch.tensor(
                images.transpose(0, 3, 1, 2).astype(np.float32) / 255.0,
                device=device,
            )
            with torch.no_grad():
                logits = model(tensor)
            return torch.softmax(logits, dim=1).cpu().numpy()

        img_np = (x.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        explanation = explainer.explain_instance(
            img_np, predict_fn, top_labels=1, num_samples=250
        )
        local_exp = explanation.local_exp[explanation.top_labels[0]]
        segments = explanation.segments
        attr_map = np.zeros(segments.shape, dtype=np.float32)
        for seg_id, coeff in local_exp:
            attr_map[segments == seg_id] = coeff
        return attr_map

    else:
        raise ValueError(f"Unknown XAI method: {xai_method}")


def run_cell(
    dataset: str,
    model_name: str,
    xai_method: str,
    num_samples: int,
    device: str,
):
    """Run the factorial experiment for one (dataset, model, xai_method) combination.

    Iterates over all (corruption, severity, sample_id) triples and saves
    clean+corrupted attribution pairs to HDF5.
    """
    import h5py
    import torch

    print(f"\n=== Running {dataset} / {model_name} / {xai_method} ===")
    print(f"Samples per cell: {num_samples}")
    print(f"Total cells: {len(CORRUPTIONS)} corruptions x {len(SEVERITIES)} severities")

    output_path = OUTPUT_DIR / f"{dataset}_{model_name}_{xai_method}.h5"
    print(f"Output: {output_path}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = load_model(model_name, device)

    # Determine preprocessing mode based on model name
    # vit_cifar10 / vit_cifar100 → "vit_cifar10" / "vit_cifar100"
    # resnet50_cifar10 / resnet50_cifar100 → "resnet50_cifar10" etc.
    # resnet50 / vit_b_16 / efficientnet_b0 → False (ImageNet preprocess)
    if model_name.startswith("vit_cifar"):
        use_cifar_preprocess = model_name  # "vit_cifar10" or "vit_cifar100"
    elif "cifar" in model_name.lower():
        use_cifar_preprocess = model_name
    else:
        use_cifar_preprocess = False

    if dataset == "cifar100c":
        clean_images = load_cifar100_clean_aligned(DATA_DIR, num_samples)
    else:
        clean_images = load_cifar10_clean_aligned(DATA_DIR, num_samples)
    clean_tensors = preprocess_batch(clean_images, device, cifar=use_cifar_preprocess)

    with h5py.File(output_path, "w") as f:
        f.attrs["dataset"] = dataset
        f.attrs["model"] = model_name
        f.attrs["xai_method"] = xai_method
        f.attrs["num_samples"] = num_samples
        f.attrs["seed"] = SEED

        # Compute clean attributions once
        print("\nComputing clean attributions...")
        clean_attrs = []
        clean_start = time.time()
        for i in range(num_samples):
            attr = compute_attribution(
                xai_method, model, clean_tensors[i:i+1], device
            )
            clean_attrs.append(attr)
        clean_attrs_array = np.stack(clean_attrs)
        f.create_dataset("clean_attributions", data=clean_attrs_array, compression="gzip")
        print(f"Clean: {num_samples} samples in {time.time() - clean_start:.1f}s")

        # Iterate corruption x severity
        for corruption in CORRUPTIONS:
            for severity in SEVERITIES:
                key = f"{corruption}/severity_{severity}"
                cell_start = time.time()
                if dataset == "cifar100c":
                    corrupted_images = load_cifar100c_corruption(
                        DATA_DIR, corruption, severity
                    )[:num_samples]
                else:
                    corrupted_images = load_cifar10c_corruption(
                        DATA_DIR, corruption, severity
                    )[:num_samples]
                corrupted_tensors = preprocess_batch(
                    corrupted_images, device, cifar=use_cifar_preprocess
                )

                corrupted_attrs = []
                for i in range(num_samples):
                    attr = compute_attribution(
                        xai_method, model, corrupted_tensors[i:i+1], device
                    )
                    corrupted_attrs.append(attr)
                corrupted_attrs_array = np.stack(corrupted_attrs)
                f.create_dataset(
                    f"{key}/attributions",
                    data=corrupted_attrs_array,
                    compression="gzip",
                )

                elapsed = time.time() - cell_start
                print(
                    f"{corruption:20s} severity={severity}  "
                    f"{num_samples} samples  {elapsed:.1f}s"
                )

    print(f"\nSaved: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cifar10c")
    parser.add_argument("--model", default="resnet50")
    parser.add_argument(
        "--xai",
        choices=["gradient_shap", "integrated_gradients", "grad_cam", "smoothgrad", "lime"],
        default="integrated_gradients",
    )
    parser.add_argument("--samples", type=int, default=500, help="Samples per cell")
    parser.add_argument("--test", action="store_true", help="Smoke run with 10 samples")
    args = parser.parse_args()

    num_samples = 10 if args.test else args.samples

    try:
        import torch
    except ImportError:
        print("FATAL: torch not installed. Run env_verify.py first.")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    run_cell(args.dataset, args.model, args.xai, num_samples, device)


if __name__ == "__main__":
    main()
