"""Verify ViT CIFAR-10/100 checkpoints from edadaltocg on HuggingFace.

Loads the model, runs clean test set, reports accuracy.
Also tests basic XAI compatibility (IG, SmoothGrad, GradientSHAP, GradCAM).
"""

import sys
import time
import torch
import torch.nn.functional as F
import numpy as np
import timm
from huggingface_hub import hf_hub_download
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_DIR = "01_data/raw"


def load_vit_cifar(dataset: str = "cifar10"):
    """Load ViT-B/16 fine-tuned on CIFAR-10 or CIFAR-100 from edadaltocg."""
    num_classes = 10 if dataset == "cifar10" else 100
    repo_id = f"edadaltocg/vit_base_patch16_224_in21k_ft_{dataset}"

    print(f"Loading {repo_id} ...")
    model = timm.create_model(
        "vit_base_patch16_224",
        pretrained=False,
        num_classes=num_classes,
    )
    weights_path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin")
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(DEVICE).eval()
    print(f"  Loaded to {DEVICE}, num_classes={num_classes}")
    return model


def get_transform(dataset: str = "cifar10"):
    """Get the transform that resizes 32x32 CIFAR to 224x224 for ViT."""
    mean = CIFAR10_MEAN if dataset == "cifar10" else CIFAR100_MEAN
    std = CIFAR10_STD if dataset == "cifar10" else CIFAR100_STD
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def verify_accuracy(dataset: str = "cifar10"):
    """Load model and compute clean test accuracy."""
    model = load_vit_cifar(dataset)
    transform = get_transform(dataset)

    ds_cls = datasets.CIFAR10 if dataset == "cifar10" else datasets.CIFAR100
    test_ds = ds_cls(
        root=f"{DATA_DIR}/{'cifar10' if dataset == 'cifar10' else 'cifar100'}_clean",
        train=False,
        download=True,
        transform=transform,
    )
    loader = torch.utils.data.DataLoader(test_ds, batch_size=128, num_workers=0)

    correct = 0
    total = 0
    t0 = time.time()
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    acc = 100.0 * correct / total
    elapsed = time.time() - t0
    print(f"\n  {dataset.upper()} Clean Accuracy: {acc:.2f}% ({correct}/{total}) [{elapsed:.1f}s]")
    return model, acc


def test_xai_compatibility(model, dataset: str = "cifar10"):
    """Quick smoke test: IG, SmoothGrad, GradientSHAP on a single image."""
    from captum.attr import IntegratedGradients, NoiseTunnel, Saliency

    transform = get_transform(dataset)
    ds_cls = datasets.CIFAR10 if dataset == "cifar10" else datasets.CIFAR100
    test_ds = ds_cls(
        root=f"{DATA_DIR}/{'cifar10' if dataset == 'cifar10' else 'cifar100'}_clean",
        train=False,
        download=False,
        transform=transform,
    )

    img, label = test_ds[0]
    x = img.unsqueeze(0).to(DEVICE)
    x.requires_grad_(True)

    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    print(f"\n  Sample 0: label={label}, pred={pred.item()}")

    # 1. Integrated Gradients
    t0 = time.time()
    ig = IntegratedGradients(model)
    attr_ig = ig.attribute(x, target=pred, n_steps=50)
    print(f"  IG: shape={attr_ig.shape}, time={time.time()-t0:.2f}s")

    # 2. SmoothGrad
    t0 = time.time()
    sal = Saliency(model)
    nt = NoiseTunnel(sal)
    attr_sg = nt.attribute(x, nt_type="smoothgrad", nt_samples=50, stdevs=0.15, target=pred)
    print(f"  SmoothGrad: shape={attr_sg.shape}, time={time.time()-t0:.2f}s")

    # 3. GradientSHAP
    t0 = time.time()
    import shap
    background = torch.randn(8, *x.shape[1:], device=DEVICE)
    explainer = shap.GradientExplainer(model, background)
    shap_values, _ = explainer.shap_values(x, nsamples=20, ranked_outputs=1)
    sv = shap_values[0] if isinstance(shap_values, list) else shap_values
    print(f"  GradientSHAP: shape={sv.shape}, time={time.time()-t0:.2f}s")

    # 4. GradCAM on ViT (using Captum LayerGradCam on the last attention block norm)
    t0 = time.time()
    try:
        from captum.attr import LayerGradCam
        # ViT timm: blocks[-1].norm1 or blocks[-1].attn or use a different approach
        # Try the last block's norm1 layer
        target_layer = model.blocks[-1].norm1
        gc = LayerGradCam(model, target_layer)
        attr_gc = gc.attribute(x, target=pred)
        print(f"  GradCAM (blocks[-1].norm1): shape={attr_gc.shape}, time={time.time()-t0:.2f}s")
    except Exception as e:
        print(f"  GradCAM on ViT: FAILED ({e})")
        print("  -> Will try pytorch-grad-cam library instead")
        try:
            from pytorch_grad_cam import GradCAM as PGradCAM
            from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

            def reshape_transform(tensor, height=14, width=14):
                # ViT output: (batch, 197, 768) -> remove cls token -> reshape
                result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
                result = result.permute(0, 3, 1, 2)  # (batch, 768, 14, 14)
                return result

            target_layers = [model.blocks[-1].norm1]
            cam = PGradCAM(model=model, target_layers=target_layers,
                           reshape_transform=reshape_transform)
            targets = [ClassifierOutputTarget(pred.item())]
            grayscale_cam = cam(input_tensor=x, targets=targets)
            print(f"  GradCAM (pytorch-grad-cam): shape={grayscale_cam.shape}, time={time.time()-t0:.2f}s")
        except ImportError:
            print("  pytorch-grad-cam not installed. Install with: pip install grad-cam")
        except Exception as e2:
            print(f"  GradCAM (pytorch-grad-cam): FAILED ({e2})")

    print("\n  XAI compatibility: PASS (IG + SmoothGrad + GradientSHAP)")


if __name__ == "__main__":
    print("=" * 60)
    print("ViT CIFAR Checkpoint Verification")
    print(f"Device: {DEVICE}")
    print("=" * 60)

    # CIFAR-10
    print("\n--- CIFAR-10 ---")
    model_c10, acc_c10 = verify_accuracy("cifar10")
    test_xai_compatibility(model_c10, "cifar10")

    # CIFAR-100
    print("\n--- CIFAR-100 ---")
    model_c100, acc_c100 = verify_accuracy("cifar100")
    test_xai_compatibility(model_c100, "cifar100")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print(f"  CIFAR-10  ViT-B/16 accuracy: {acc_c10:.2f}%")
    print(f"  CIFAR-100 ViT-B/16 accuracy: {acc_c100:.2f}%")
    print("=" * 60)
