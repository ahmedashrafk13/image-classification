"""
PyTorch Dataset for Galaxy10 DECals (HDF5 format).

HDF5 layout:
  /images  shape (N, 256, 256, 3)  uint8
  /ans     shape (N,)              int64   values 0-9
"""

import os
import numpy as np
import h5py
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split


CLASS_NAMES = [
    "Disturbed",
    "Merging",
    "Round Smooth",
    "In-between Round Smooth",
    "Cigar-shaped Smooth",
    "Barred Spiral",
    "Unbarred Tight Spiral",
    "Unbarred Loose Spiral",
    "Edge-on without Bulge",
    "Edge-on with Bulge",
]
NUM_CLASSES = len(CLASS_NAMES)

# ImageNet statistics used by torchvision pretrained models
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_transforms(mode: str, img_size: int = 224, augmentation: str = "basic"):
    """
    mode        : 'train' | 'val'
    augmentation: 'basic' | 'advanced' | 'progressive'
    """
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    if mode == "val":
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ])

    # ---- train transforms ------------------------------------------------
    if augmentation == "basic":
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(30),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            normalize,
        ])

    if augmentation == "advanced":
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(180),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), shear=10),
            transforms.ToTensor(),
            normalize,
        ])

    if augmentation == "progressive":
        # RandAugment-style: stronger stochastic policy
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(180),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.15),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
            transforms.ToTensor(),
            normalize,
        ])

    raise ValueError(f"Unknown augmentation: {augmentation}")


class Galaxy10Dataset(Dataset):
    """Loads images lazily from the HDF5 file."""

    def __init__(self, h5_path: str, indices: np.ndarray, transform=None):
        self.h5_path = h5_path
        self.indices = indices
        self.transform = transform
        self._h5 = None  # opened per-worker in __getitem__

    # HDF5 handles are not picklable, so we open them on first access in each worker
    def _open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        self._open()
        real_idx = int(self.indices[idx])
        img_array = self._h5["images"][real_idx]  # (256, 256, 3) uint8
        label = int(self._h5["ans"][real_idx])
        img = Image.fromarray(img_array, mode="RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

    def __del__(self):
        if self._h5 is not None:
            try:
                self._h5.close()
            except Exception:
                pass


def get_class_counts(h5_path: str, indices: np.ndarray) -> np.ndarray:
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    with h5py.File(h5_path, "r") as f:
        labels = f["ans"][np.sort(indices)]
    for lbl in labels:
        counts[int(lbl)] += 1
    return counts


def build_dataloaders(
    h5_path: str,
    augmentation: str = "basic",
    img_size: int = 224,
    batch_size: int = 32,
    val_split: float = 0.15,
    test_split: float = 0.10,
    num_workers: int = 4,
    seed: int = 42,
    oversample: bool = True,
):
    """
    Returns (train_loader, val_loader, test_loader, class_counts).
    Stratified splits guarantee each morphology class appears in every split.
    """
    with h5py.File(h5_path, "r") as f:
        n_total = f["images"].shape[0]
        all_labels = f["ans"][:]

    all_indices = np.arange(n_total)

    # Stratified train / (val+test) split
    train_idx, tmp_idx = train_test_split(
        all_indices,
        test_size=(val_split + test_split),
        stratify=all_labels,
        random_state=seed,
    )
    # Stratified val / test split from the held-out portion
    tmp_labels = all_labels[tmp_idx]
    rel_test = test_split / (val_split + test_split)
    val_idx, test_idx = train_test_split(
        tmp_idx,
        test_size=rel_test,
        stratify=tmp_labels,
        random_state=seed,
    )

    train_tf = get_transforms("train", img_size, augmentation)
    val_tf   = get_transforms("val",   img_size, augmentation)

    train_ds = Galaxy10Dataset(h5_path, train_idx, transform=train_tf)
    val_ds   = Galaxy10Dataset(h5_path, val_idx,   transform=val_tf)
    test_ds  = Galaxy10Dataset(h5_path, test_idx,  transform=val_tf)

    # Weighted sampler to handle class imbalance in training
    sampler = None
    if oversample:
        class_counts = get_class_counts(h5_path, train_idx)
        class_weights = 1.0 / np.maximum(class_counts, 1)
        train_labels = all_labels[train_idx]
        sample_weights = class_weights[train_labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights.tolist(),
            num_samples=len(train_ds),
            replacement=True,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    class_counts = get_class_counts(h5_path, train_idx)
    return train_loader, val_loader, test_loader, class_counts
