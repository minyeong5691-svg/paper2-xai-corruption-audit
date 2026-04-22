"""Environment verification for OOD × SHAP audit.

Checks:
1. Python version
2. PyTorch + CUDA availability + GPU info
3. torchvision + pretrained model loading
4. captum
5. shap + lime
6. Minimal end-to-end smoke test (ResNet-50 + 1 image + 1 XAI method)

Usage:
    python env_verify.py
"""

from __future__ import annotations

import sys
from typing import Dict


def check_python() -> Dict[str, str]:
    return {
        "version": sys.version.split()[0],
        "executable": sys.executable,
    }


def check_torch() -> Dict[str, object]:
    try:
        import torch
    except ImportError as e:
        return {"installed": False, "error": str(e)}

    info: Dict[str, object] = {
        "installed": True,
        "version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["device_count"] = torch.cuda.device_count()
        info["device_name"] = torch.cuda.get_device_name(0)
        info["capability"] = torch.cuda.get_device_capability(0)
        info["vram_total_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1e9, 2
        )
    return info


def check_torchvision() -> Dict[str, object]:
    try:
        import torchvision
        from torchvision import models
    except ImportError as e:
        return {"installed": False, "error": str(e)}

    info: Dict[str, object] = {
        "installed": True,
        "version": torchvision.__version__,
    }
    try:
        model = models.resnet50(weights="IMAGENET1K_V2")
        model.eval()
        info["resnet50_loaded"] = True
        info["resnet50_params_M"] = round(
            sum(p.numel() for p in model.parameters()) / 1e6, 1
        )
    except Exception as e:
        info["resnet50_loaded"] = False
        info["resnet50_error"] = str(e)
    return info


def check_captum() -> Dict[str, object]:
    try:
        import captum
        from captum.attr import IntegratedGradients
    except ImportError as e:
        return {"installed": False, "error": str(e)}
    return {"installed": True, "version": captum.__version__}


def check_shap() -> Dict[str, object]:
    try:
        import shap
    except ImportError as e:
        return {"installed": False, "error": str(e)}
    return {"installed": True, "version": shap.__version__}


def check_lime() -> Dict[str, object]:
    try:
        import lime
        from lime import lime_image
        from importlib.metadata import version as pkg_version
    except ImportError as e:
        return {"installed": False, "error": str(e)}
    try:
        ver = pkg_version("lime")
    except Exception:
        ver = "unknown"
    return {"installed": True, "version": ver}


def smoke_test() -> Dict[str, object]:
    """Run a minimal E2E: load ResNet, 1 random image, compute IG attribution."""
    try:
        import torch
        from torchvision import models
        from captum.attr import IntegratedGradients
    except ImportError as e:
        return {"passed": False, "stage": "import", "error": str(e)}

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = models.resnet50(weights="IMAGENET1K_V2").to(device).eval()
        x = torch.randn(1, 3, 224, 224, device=device)
        ig = IntegratedGradients(model)
        attribution = ig.attribute(x, target=0, n_steps=10)
        return {
            "passed": True,
            "device": device,
            "attribution_shape": list(attribution.shape),
            "attribution_sum": float(attribution.sum().item()),
        }
    except Exception as e:
        return {"passed": False, "stage": "computation", "error": str(e)}


def main():
    print("=" * 60)
    print("Environment Verification: OOD x SHAP Audit")
    print("=" * 60)

    sections = [
        ("Python", check_python()),
        ("PyTorch", check_torch()),
        ("torchvision", check_torchvision()),
        ("captum", check_captum()),
        ("SHAP", check_shap()),
        ("LIME", check_lime()),
        ("Smoke test", smoke_test()),
    ]

    all_passed = True
    for name, info in sections:
        print(f"\n--- {name} ---")
        for k, v in info.items():
            print(f"  {k}: {v}")
        if name != "Python" and not info.get("installed", info.get("passed", False)):
            all_passed = False

    print("\n" + "=" * 60)
    status = "PASS" if all_passed else "FAIL"
    print(f"Overall status: {status}")
    print("=" * 60)
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
