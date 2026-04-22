"""CIFAR-adapted model loaders for the OOD x SHAP audit.

Provides factory functions for loading CIFAR-10 and CIFAR-100 retrained
checkpoints from HuggingFace Hub. Two architecture families:

ResNet-50 CIFAR adaptation:
    1. Initial convolution uses 3x3 kernel (stride 1) for 32x32 input.
    2. Initial maxpool is replaced with nn.Identity.
    - resnet50_cifar10:  edadaltocg/resnet50_cifar10  (~94.65% acc)
    - resnet50_cifar100: edadaltocg/resnet50_cifar100 (~78% acc)

ViT-B/16 CIFAR adaptation:
    ImageNet-21k pretrained, fine-tuned on CIFAR via edadaltocg.
    Input is resized from 32x32 to 224x224 (bilinear).
    - vit_cifar10:  edadaltocg/vit_base_patch16_224_in21k_ft_cifar10  (~97.60% acc)
    - vit_cifar100: edadaltocg/vit_base_patch16_224_in21k_ft_cifar100 (~89.26% acc)

Normalization constants:
    CIFAR-10:  mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)
    CIFAR-100: mean=(0.5071, 0.4867, 0.4408), std=(0.2675, 0.2565, 0.2761)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models.resnet import ResNet, Bottleneck


# CIFAR-10 channel statistics (used across the codebase)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# CIFAR-100 channel statistics
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


class ResNet50CIFAR(ResNet):
    """ResNet-50 adapted for 32x32 CIFAR inputs.

    Uses 3x3 initial conv (stride 1) and identity maxpool so that the
    spatial resolution is preserved through the early stages. Otherwise
    identical to torchvision.models.resnet50.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__(Bottleneck, [3, 4, 6, 3], num_classes=num_classes)
        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.maxpool = nn.Identity()


def load_resnet50_cifar10(device: str = "cuda") -> ResNet50CIFAR:
    """Load ResNet-50 with edadaltocg/resnet50_cifar10 weights.

    Expected clean accuracy on CIFAR-10 test set: ~94.65%.
    """
    from huggingface_hub import hf_hub_download

    model = ResNet50CIFAR(num_classes=10)
    weights_path = hf_hub_download(
        repo_id="edadaltocg/resnet50_cifar10",
        filename="pytorch_model.bin",
    )
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"State dict mismatch. missing={missing} unexpected={unexpected}"
        )
    model = model.to(device).eval()
    return model


def load_resnet50_cifar100(device: str = "cuda") -> ResNet50CIFAR:
    """Load ResNet-50 with edadaltocg/resnet50_cifar100 weights."""
    from huggingface_hub import hf_hub_download

    model = ResNet50CIFAR(num_classes=100)
    weights_path = hf_hub_download(
        repo_id="edadaltocg/resnet50_cifar100",
        filename="pytorch_model.bin",
    )
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"State dict mismatch. missing={missing} unexpected={unexpected}"
        )
    model = model.to(device).eval()
    return model


def load_vit_cifar10(device: str = "cuda"):
    """Load ViT-B/16 fine-tuned on CIFAR-10 from edadaltocg.

    Input: 224x224 (CIFAR images must be resized before feeding).
    Expected clean accuracy on CIFAR-10 test set: ~97.60%.
    """
    import timm
    from huggingface_hub import hf_hub_download

    model = timm.create_model(
        "vit_base_patch16_224", pretrained=False, num_classes=10,
    )
    weights_path = hf_hub_download(
        repo_id="edadaltocg/vit_base_patch16_224_in21k_ft_cifar10",
        filename="pytorch_model.bin",
    )
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()
    return model


def load_vit_cifar100(device: str = "cuda"):
    """Load ViT-B/16 fine-tuned on CIFAR-100 from edadaltocg.

    Input: 224x224 (CIFAR images must be resized before feeding).
    Expected clean accuracy on CIFAR-100 test set: ~89.26%.
    """
    import timm
    from huggingface_hub import hf_hub_download

    model = timm.create_model(
        "vit_base_patch16_224", pretrained=False, num_classes=100,
    )
    weights_path = hf_hub_download(
        repo_id="edadaltocg/vit_base_patch16_224_in21k_ft_cifar100",
        filename="pytorch_model.bin",
    )
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()
    return model


# Model metadata: tracks which models need 224x224 resize
VIT_MODELS = {"vit_cifar10", "vit_cifar100"}


def cifar100_normalize(images_uint8, device: str = "cuda") -> torch.Tensor:
    """Convert (N, H, W, 3) uint8 CIFAR-100 images to normalized tensor."""
    import numpy as np

    if isinstance(images_uint8, np.ndarray):
        images_uint8 = torch.from_numpy(images_uint8)

    x = images_uint8.permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(CIFAR100_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR100_STD).view(1, 3, 1, 1)
    x = (x - mean) / std
    return x.to(device)


def cifar10_normalize(images_uint8, device: str = "cuda") -> torch.Tensor:
    """Convert (N, H, W, 3) uint8 CIFAR images to (N, 3, H, W) float32 normalized tensor.

    Does NOT resize: CIFAR ResNet models expect 32x32 inputs directly.
    """
    import numpy as np

    if isinstance(images_uint8, np.ndarray):
        images_uint8 = torch.from_numpy(images_uint8)

    # (N, H, W, 3) uint8 -> (N, 3, H, W) float32 in [0, 1]
    x = images_uint8.permute(0, 3, 1, 2).float() / 255.0

    mean = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1)
    x = (x - mean) / std

    return x.to(device)


def vit_cifar10_normalize(images_uint8, device: str = "cuda") -> torch.Tensor:
    """Convert (N, H, W, 3) uint8 CIFAR-10 images to (N, 3, 224, 224) for ViT.

    Resizes 32x32 to 224x224 via bilinear interpolation, then normalizes
    with CIFAR-10 channel statistics.
    """
    import numpy as np

    if isinstance(images_uint8, np.ndarray):
        images_uint8 = torch.from_numpy(images_uint8)

    x = images_uint8.permute(0, 3, 1, 2).float() / 255.0
    x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)

    mean = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1)
    x = (x - mean) / std

    return x.to(device)


def vit_cifar100_normalize(images_uint8, device: str = "cuda") -> torch.Tensor:
    """Convert (N, H, W, 3) uint8 CIFAR-100 images to (N, 3, 224, 224) for ViT.

    Resizes 32x32 to 224x224 via bilinear interpolation, then normalizes
    with CIFAR-100 channel statistics.
    """
    import numpy as np

    if isinstance(images_uint8, np.ndarray):
        images_uint8 = torch.from_numpy(images_uint8)

    x = images_uint8.permute(0, 3, 1, 2).float() / 255.0
    x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)

    mean = torch.tensor(CIFAR100_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR100_STD).view(1, 3, 1, 1)
    x = (x - mean) / std

    return x.to(device)
