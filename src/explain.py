"""
Grad-CAM explainability for the ResNet-18 galaxy classifier.

Implemented from scratch with forward/backward hooks (no third-party CAM
library): class-discriminative localization maps are computed from the
gradients of a target class score with respect to the final convolutional
block (layer4), following Selvaraju et al., 2017.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import IMAGENET_MEAN, IMAGENET_STD


class GradCAM:
    """
    Usage:
        cam = GradCAM(model)                 # hooks model.layer4
        heatmaps = cam(images, class_idx)    # (B, H, W) in [0, 1]
        cam.remove()
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module = None):
        self.model = model
        self.activations = None
        self.gradients = None
        layer = target_layer if target_layer is not None else model.layer4
        self._handles = [
            layer.register_forward_hook(self._save_activation),
            layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, images: torch.Tensor, class_idx: torch.Tensor = None) -> torch.Tensor:
        """
        images    : (B, 3, H, W) normalized batch, on the model's device
        class_idx : (B,) target classes; defaults to the predicted class
        returns   : (B, H, W) heatmaps upsampled to input size, scaled to [0, 1]
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            logits = self.model(images)
            if class_idx is None:
                class_idx = logits.argmax(dim=1)
            score = logits.gather(1, class_idx.view(-1, 1)).sum()
            score.backward()

        # Global-average-pool the gradients into per-channel weights,
        # weight the activations, ReLU away negative evidence.
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)   # (B, C, 1, 1)
        cam = F.relu((weights * self.activations).sum(dim=1))     # (B, h, w)

        cam = F.interpolate(
            cam.unsqueeze(1), size=images.shape[-2:],
            mode="bilinear", align_corners=False,
        ).squeeze(1)

        # Per-image min-max scaling to [0, 1]
        flat = cam.flatten(1)
        lo = flat.min(dim=1).values.view(-1, 1, 1)
        hi = flat.max(dim=1).values.view(-1, 1, 1)
        return (cam - lo) / (hi - lo + 1e-8)

    def remove(self):
        for h in self._handles:
            h.remove()


def denormalize(images: torch.Tensor) -> np.ndarray:
    """(B, 3, H, W) normalized tensor -> (B, H, W, 3) float array in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
    out = (images * std + mean).clamp(0, 1)
    return out.permute(0, 2, 3, 1).cpu().numpy()


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0,1] heatmap (matplotlib 'inferno') over a [0,1] RGB image."""
    from matplotlib import cm

    colored = cm.inferno(heatmap)[..., :3]
    return (1 - alpha) * image + alpha * colored
