"""
Load a saved checkpoint and run evaluation on the test set.

Usage:
  python evaluate.py --checkpoint results/checkpoints/exp3_best.pth
  python evaluate.py --checkpoint results/checkpoints/exp3_best.pth --batch 64
"""

import argparse
import os
import sys
import torch

from download_data import CLASS_NAMES
from src.dataset import build_dataloaders, NUM_CLASSES
from src.model import build_model
from src.evaluate import collect_predictions, compute_metrics, print_metrics
from src.utils import save_confusion_matrix, save_auc_bar


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to .pth checkpoint")
    parser.add_argument("--batch",      type=int, default=64)
    parser.add_argument("--workers",    type=int, default=4)
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    h5_path = os.path.join("data", "Galaxy10_DECals.h5")
    if not os.path.exists(h5_path):
        print(f"Dataset not found: {h5_path}\n  Run: python download_data.py")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Checkpoint: {args.checkpoint}")

    _, _, test_loader, _ = build_dataloaders(
        h5_path, batch_size=args.batch, num_workers=args.workers, oversample=False
    )

    # Build model (freeze_mode doesn't matter for inference)
    model = build_model(num_classes=NUM_CLASSES, freeze_mode="full")
    ckpt  = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)

    print(f"Loaded from epoch {ckpt.get('epoch','?')} | "
          f"val acc {ckpt.get('val_acc', float('nan'))*100:.2f}%\n")

    labels, preds, probs = collect_predictions(model, test_loader, device)
    metrics = compute_metrics(labels, preds, probs, CLASS_NAMES)
    print_metrics(metrics, CLASS_NAMES)

    exp_name = os.path.splitext(os.path.basename(args.checkpoint))[0] + "_eval"
    plots_dir = os.path.join("results", "plots")
    save_confusion_matrix(metrics["confusion_matrix"], CLASS_NAMES, exp_name, plots_dir)
    save_auc_bar(metrics["per_class_auc"], CLASS_NAMES, exp_name, plots_dir)


if __name__ == "__main__":
    main()
