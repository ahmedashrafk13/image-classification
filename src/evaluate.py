"""
Evaluation utilities: confusion matrix, per-class AUC, full report.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
):
    """Returns (all_labels, all_preds, all_probs) as numpy arrays."""
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(enabled=(use_amp and device.type == "cuda")):
            logits = model(images)
            probs  = torch.softmax(logits, dim=1)

        all_labels.append(labels.cpu().numpy())
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return (
        np.concatenate(all_labels),
        np.concatenate(all_preds),
        np.concatenate(all_probs),
    )


def compute_metrics(
    labels: np.ndarray,
    preds:  np.ndarray,
    probs:  np.ndarray,
    class_names: list,
) -> dict:
    num_classes = len(class_names)
    accuracy = (preds == labels).mean()

    # Per-class AUC (One-vs-Rest)
    labels_bin = label_binarize(labels, classes=list(range(num_classes)))
    try:
        macro_auc = roc_auc_score(labels_bin, probs, multi_class="ovr", average="macro")
        per_class_auc = roc_auc_score(
            labels_bin, probs, multi_class="ovr", average=None
        )
    except ValueError:
        macro_auc = float("nan")
        per_class_auc = [float("nan")] * num_classes

    report = classification_report(
        labels, preds,
        target_names=class_names,
        output_dict=True,
    )

    cm = confusion_matrix(labels, preds)

    return {
        "accuracy":      accuracy,
        "macro_auc":     macro_auc,
        "per_class_auc": per_class_auc,
        "report":        report,
        "confusion_matrix": cm,
    }


def print_metrics(metrics: dict, class_names: list):
    print(f"\n  Overall accuracy : {metrics['accuracy']*100:.2f}%")
    print(f"  Macro AUC        : {metrics['macro_auc']:.4f}")
    print()
    print("  Per-class AUC:")
    for name, auc in zip(class_names, metrics["per_class_auc"]):
        print(f"    {name:<30s} {auc:.4f}")
    print()
    print("  Classification report:")
    report = metrics["report"]
    header = f"  {'Class':<30s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} {'Sup':>6s}"
    print(header)
    print("  " + "-" * 55)
    for cls in class_names:
        r = report.get(cls, {})
        print(
            f"  {cls:<30s} "
            f"{r.get('precision',0)*100:5.1f}% "
            f"{r.get('recall',0)*100:5.1f}% "
            f"{r.get('f1-score',0)*100:5.1f}% "
            f"{int(r.get('support',0)):>6d}"
        )
    print()
    wa = report.get("weighted avg", {})
    print(
        f"  {'Weighted avg':<30s} "
        f"{wa.get('precision',0)*100:5.1f}% "
        f"{wa.get('recall',0)*100:5.1f}% "
        f"{wa.get('f1-score',0)*100:5.1f}%"
    )
