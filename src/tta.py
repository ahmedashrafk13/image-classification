"""
Dihedral test-time augmentation.

Galaxy morphology has no preferred orientation: rotating or mirroring an image
cannot change its class. The dihedral group D4 — rotations by 0/90/180/270
degrees, each optionally mirrored — gives 8 physically-equivalent views whose
averaged predictions are more accurate and more stable than any single view.
90-degree rotations and flips are exact on a raster grid (pure index
permutations, no interpolation), so the views introduce zero resampling error.
"""

import torch

# The 8 elements of D4, as ops on a (B, C, H, W) tensor.
DIHEDRAL = [
    lambda x, k=k, f=f: torch.rot90(torch.flip(x, dims=(3,)) if f else x, k, dims=(2, 3))
    for k in range(4) for f in (False, True)
]


@torch.no_grad()
def tta_logits(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Mean logits over the 8 dihedral views. images: (B, C, H, W)."""
    return torch.stack([model(op(images)) for op in DIHEDRAL]).mean(dim=0)
