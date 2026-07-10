"""
PyTorch Dataset for Galaxy10 DECals (HDF5 format).

HDF5 layout:
  /images  shape (N, 256, 256, 3)  uint8
  /ans     shape (N,)              int64   values 0-9
"""

import os
import platform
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
            transforms.ToTensor(),
            normalize,
            # RandomErasing operates on tensors, so it must come after ToTensor —
            # placing it earlier hands it a PIL image and crashes on img.shape.
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        ])

    raise ValueError(f"Unknown augmentation: {augmentation}")


class Galaxy10Dataset(Dataset):
    """Wraps an in-memory image/label array subset (see build_dataloaders)."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx], mode="RGB")
        label = int(self.labels[idx])
        if self.transform:
            img = self.transform(img)
        return img, label


def split_indices(
    labels: np.ndarray,
    val_split: float = 0.15,
    test_split: float = 0.10,
    seed: int = 42,
):
    """
    Returns (train_idx, val_idx, test_idx) — the canonical stratified split
    used by both training and every post-hoc analysis, so all scripts agree
    on exactly which images are held out.
    """
    all_indices = np.arange(len(labels))

    # Stratified train / (val+test) split
    train_idx, tmp_idx = train_test_split(
        all_indices,
        test_size=(val_split + test_split),
        stratify=labels,
        random_state=seed,
    )
    # Stratified val / test split from the held-out portion
    tmp_labels = labels[tmp_idx]
    rel_test = test_split / (val_split + test_split)
    val_idx, test_idx = train_test_split(
        tmp_idx,
        test_size=rel_test,
        stratify=tmp_labels,
        random_state=seed,
    )
    return train_idx, val_idx, test_idx


def load_arrays(h5_path: str):
    """
    Reads the full image/label arrays contiguously into RAM.

    The source HDF5 file is chunked as (555, 16, 16, 1) with gzip compression
    — chunks span many images but only a 16x16 pixel tile, so reconstructing
    one full image touches ~768 scattered compressed chunks. Any non-contiguous
    read (a stratified split, a shuffled epoch) pays that cost per image and is
    30-150x slower than a contiguous read, which reuses chunks across images.
    We read the whole array once, contiguously (fast), then do every split and
    epoch shuffle in plain RAM — no HDF5 access after this point.
    """
    with h5py.File(h5_path, "r") as f:
        return f["images"][:], f["ans"][:]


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
    if platform.system() == "Windows" and num_workers > 0:
        # Windows multiprocessing has no fork(): worker processes are spawned
        # and the dataset (including our in-memory image array, ~2-3GB) gets
        # pickled through a pipe to reach them, which hits a Windows pipe-size
        # limit (~2GB) and crashes with OSError: [Errno 22] Invalid argument.
        # Linux/Colab uses fork by default — workers share memory via
        # copy-on-write with no pickling involved, so this is Windows-only.
        print(f"  Note: forcing num_workers=0 on Windows (was {num_workers}) — "
              f"spawning workers would crash trying to pickle the in-memory dataset.")
        num_workers = 0

    all_images, all_labels = load_arrays(h5_path)
    train_idx, val_idx, test_idx = split_indices(all_labels, val_split, test_split, seed)

    train_tf = get_transforms("train", img_size, augmentation)
    val_tf   = get_transforms("val",   img_size, augmentation)

    train_ds = Galaxy10Dataset(all_images[train_idx], all_labels[train_idx], transform=train_tf)
    val_ds   = Galaxy10Dataset(all_images[val_idx],   all_labels[val_idx],   transform=val_tf)
    test_ds  = Galaxy10Dataset(all_images[test_idx],  all_labels[test_idx],  transform=val_tf)
    del all_images  # the three slices above are independent copies; drop the original

    # Weighted sampler to handle class imbalance in training
    sampler = None
    if oversample:
        class_counts = np.bincount(train_ds.labels, minlength=NUM_CLASSES)
        class_weights = 1.0 / np.maximum(class_counts, 1)
        sample_weights = class_weights[train_ds.labels]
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

    class_counts = np.bincount(train_ds.labels, minlength=NUM_CLASSES)
    return train_loader, val_loader, test_loader, class_counts
