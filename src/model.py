"""
ResNet-18 classifier with configurable fine-tuning strategies.

freeze_mode:
  'head_only'   – freeze all backbone layers, train only the FC head
  'last_block'  – unfreeze layer4 + FC
  'last_two'    – unfreeze layer3 + layer4 + FC
  'full'        – unfreeze entire network
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


def build_model(
    num_classes: int = 10,
    freeze_mode: str = "last_block",
    dropout_p: float = 0.4,
    pretrained: bool = True,
) -> nn.Module:
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    # Freeze everything first
    for param in model.parameters():
        param.requires_grad = False

    if freeze_mode == "head_only":
        pass  # all frozen except the new head below

    elif freeze_mode == "last_block":
        for param in model.layer4.parameters():
            param.requires_grad = True

    elif freeze_mode == "last_two":
        for param in model.layer3.parameters():
            param.requires_grad = True
        for param in model.layer4.parameters():
            param.requires_grad = True

    elif freeze_mode == "full":
        for param in model.parameters():
            param.requires_grad = True

    else:
        raise ValueError(f"Unknown freeze_mode: {freeze_mode}")

    # Replace the classifier head
    in_features = model.fc.in_features  # 512 for ResNet-18
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout_p / 2),
        nn.Linear(256, num_classes),
    )
    # Head is always trainable
    for param in model.fc.parameters():
        param.requires_grad = True

    return model


def unfreeze_layer(model: nn.Module, layer_name: str, optimizer: torch.optim.Optimizer = None):
    """
    Progressively unfreeze a named layer during training.
    If `optimizer` is given, the newly-trainable params are also added to its
    first param group — otherwise the optimizer never updates them, since it
    was constructed before this layer became trainable.
    """
    layer = getattr(model, layer_name, None)
    if layer is None:
        raise ValueError(f"Model has no attribute '{layer_name}'")
    params = list(layer.parameters())
    for param in params:
        param.requires_grad = True
    if optimizer is not None:
        optimizer.param_groups[0]["params"].extend(params)


def count_parameters(model: nn.Module):
    total   = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_model_summary(model: nn.Module):
    total, trainable = count_parameters(model)
    print(f"  Total parameters  : {total:,}")
    print(f"  Trainable params  : {trainable:,}  ({100*trainable/total:.1f}%)")
    print()
