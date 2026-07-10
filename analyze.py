"""
Post-hoc model analysis: calibration, test-time augmentation, and Grad-CAM.

Three questions the accuracy number alone doesn't answer:

1. CALIBRATION — when the model says "92% confident", is it right 92% of the
   time? Measures Expected Calibration Error (ECE) and fits temperature
   scaling (Guo et al., 2017) on the VALIDATION set, then reports the effect
   on the untouched TEST set. The fitted temperature is saved to
   results/calibration.json so the web app can serve calibrated probabilities.

2. TEST-TIME AUGMENTATION — galaxy morphology is invariant under the dihedral
   group D4 (rotations by 0/90/180/270 degrees, each optionally mirrored).
   Averaging predictions over all 8 physically-equivalent views is a free
   accuracy boost that requires no retraining.

3. GRAD-CAM — class-discriminative heatmaps over layer4 showing *where* the
   model looks: correct predictions for each morphology class, and the most
   confident mistakes from the top confusion pairs.

Usage:
    python analyze.py --data data/Galaxy10_DECals.h5 \
                      --ckpt results/checkpoints/exp2_best.pth
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dataset import (
    CLASS_NAMES, NUM_CLASSES, Galaxy10Dataset,
    get_transforms, load_arrays, split_indices,
)
from src.model import build_model
from src.evaluate import compute_metrics
from src.explain import GradCAM, denormalize, overlay_heatmap
from src.tta import tta_logits
from torch.utils.data import DataLoader

PLOT_DIR = os.path.join("results", "plots")


# --------------------------------------------------------------------------
# Inference helpers
# --------------------------------------------------------------------------

@torch.no_grad()
def collect_logits(model, loader, device):
    """Single-view logits. Returns (labels, logits) as numpy arrays."""
    model.eval()
    labels_all, logits_all = [], []
    for images, labels in loader:
        logits = model(images.to(device, non_blocking=True))
        labels_all.append(labels.numpy())
        logits_all.append(logits.float().cpu().numpy())
    return np.concatenate(labels_all), np.concatenate(logits_all)


@torch.no_grad()
def collect_logits_tta(model, loader, device):
    """Logits averaged over the 8 dihedral views of each image."""
    model.eval()
    labels_all, logits_all = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels_all.append(labels.numpy())
        logits_all.append(tta_logits(model, images).float().cpu().numpy())
    return np.concatenate(labels_all), np.concatenate(logits_all)


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def expected_calibration_error(labels, probs, n_bins=15):
    """
    Standard ECE: bin predictions by confidence, average the absolute gap
    between confidence and accuracy, weighted by bin population.
    Returns (ece, bin_confidence, bin_accuracy, bin_fraction).
    """
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_conf, bin_acc, bin_frac = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        frac = mask.mean()
        if mask.any():
            c, a = conf[mask].mean(), correct[mask].mean()
            ece += frac * abs(a - c)
        else:
            c, a = (lo + hi) / 2, np.nan
        bin_conf.append(c)
        bin_acc.append(a)
        bin_frac.append(frac)
    return ece, np.array(bin_conf), np.array(bin_acc), np.array(bin_frac)


def fit_temperature(val_labels, val_logits, max_iter=100):
    """
    Fit a single scalar temperature T minimizing NLL on the validation set
    (Guo et al., 2017). Rescaling logits by 1/T changes confidence only —
    argmax (and therefore accuracy) is untouched.
    """
    logits = torch.from_numpy(val_logits)
    labels = torch.from_numpy(val_labels).long()
    log_t = torch.zeros(1, requires_grad=True)  # optimize log T so T stays positive

    optimizer = torch.optim.LBFGS([log_t], lr=0.05, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp())


def plot_calibration(labels, probs_raw, probs_cal, temperature, path):
    ece_raw, conf_r, acc_r, _ = expected_calibration_error(labels, probs_raw)
    ece_cal, conf_c, acc_c, _ = expected_calibration_error(labels, probs_cal)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (conf, acc, ece, title) in zip(axes, [
        (conf_r, acc_r, ece_raw, "Raw softmax"),
        (conf_c, acc_c, ece_cal, f"Temperature-scaled (T = {temperature:.2f})"),
    ]):
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
        valid = ~np.isnan(acc)
        ax.bar(conf[valid], acc[valid], width=1 / 15 * 0.9,
               color="#4a9eff", edgecolor="white", alpha=0.85, label="Model")
        ax.fill_between(conf[valid], acc[valid], conf[valid],
                        color="crimson", alpha=0.25, label="Gap")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{title}\nECE = {ece:.3f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left", fontsize=9)
    fig.suptitle("Reliability diagram — held-out test set", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ece_raw, ece_cal


# --------------------------------------------------------------------------
# TTA comparison
# --------------------------------------------------------------------------

def plot_tta(metrics_single, metrics_tta, path):
    recall_s = [metrics_single["report"][c]["recall"] for c in CLASS_NAMES]
    recall_t = [metrics_tta["report"][c]["recall"] for c in CLASS_NAMES]

    x = np.arange(NUM_CLASSES)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - 0.2, recall_s, width=0.4, label="Single view", color="#8892a6")
    ax.bar(x + 0.2, recall_t, width=0.4, label="TTA (8 dihedral views)", color="#4a9eff")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(" ", "\n") for c in CLASS_NAMES], fontsize=8)
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1)
    ax.set_title(
        f"Per-class recall — single view vs dihedral TTA   "
        f"(accuracy {metrics_single['accuracy']*100:.1f}% -> {metrics_tta['accuracy']*100:.1f}%)"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Grad-CAM galleries
# --------------------------------------------------------------------------

def _cam_for_indices(model, dataset, indices, device):
    """Run Grad-CAM on the given dataset indices. Returns (images, cams, preds, confs)."""
    images = torch.stack([dataset[i][0] for i in indices]).to(device)
    cam = GradCAM(model)
    with torch.no_grad():
        probs = torch.softmax(model(images), dim=1)
    preds = probs.argmax(dim=1)
    heat = cam(images, preds)
    cam.remove()
    return (
        denormalize(images),
        heat.cpu().numpy(),
        preds.cpu().numpy(),
        probs.max(dim=1).values.detach().cpu().numpy(),
    )


def gradcam_correct_gallery(model, dataset, labels, preds, probs, device, path):
    """One correctly-classified, high-confidence example per morphology class."""
    picks = []
    for c in range(NUM_CLASSES):
        ok = np.where((labels == c) & (preds == c))[0]
        picks.append(ok[np.argmax(probs[ok, c])])

    imgs, cams, _, confs = _cam_for_indices(model, dataset, picks, device)

    fig, axes = plt.subplots(2, 5, figsize=(16, 7.5), constrained_layout=True)
    for i, ax in enumerate(axes.flat):
        ax.imshow(overlay_heatmap(imgs[i], cams[i]))
        ax.set_title(f"{CLASS_NAMES[i]}\nconf {confs[i]*100:.0f}%", fontsize=9)
        ax.axis("off")
    fig.suptitle("Grad-CAM — where the model looks (one correct example per class)", fontsize=13)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def gradcam_error_gallery(model, dataset, labels, preds, probs, device, path, n=8):
    """The n most confident mistakes — the most instructive failures."""
    wrong = np.where(preds != labels)[0]
    conf_wrong = probs[wrong, preds[wrong]]
    picks = wrong[np.argsort(conf_wrong)[::-1][:n]]

    imgs, cams, pred_c, confs = _cam_for_indices(model, dataset, picks, device)

    fig, axes = plt.subplots(2, n // 2, figsize=(16, 8.5), constrained_layout=True)
    for i, ax in enumerate(axes.flat):
        ax.imshow(overlay_heatmap(imgs[i], cams[i]))
        ax.set_title(
            f"pred: {CLASS_NAMES[pred_c[i]]} ({confs[i]*100:.0f}%)\n"
            f"true: {CLASS_NAMES[labels[picks[i]]]}",
            fontsize=9, color="crimson",
        )
        ax.axis("off")
    fig.suptitle("Grad-CAM — the model's most confident mistakes", fontsize=13)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Calibration / TTA / Grad-CAM analysis")
    parser.add_argument("--data", default=os.path.join("data", "Galaxy10_DECals.h5"))
    parser.add_argument("--ckpt", default=os.path.join("results", "checkpoints", "exp2_best.pth"))
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- data: only the held-out splits, using the canonical split indices
    print("Loading data (contiguous HDF5 read)...")
    all_images, all_labels = load_arrays(args.data)
    _, val_idx, test_idx = split_indices(all_labels)
    tf = get_transforms("val")
    val_ds = Galaxy10Dataset(all_images[val_idx], all_labels[val_idx], transform=tf)
    test_ds = Galaxy10Dataset(all_images[test_idx], all_labels[test_idx], transform=tf)
    del all_images
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False)
    print(f"  val: {len(val_ds)}  test: {len(test_ds)}")

    # ---- model
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_model(freeze_mode="full").to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded {args.ckpt} (epoch {ckpt.get('epoch', '?')}, "
          f"val_acc {ckpt.get('val_acc', float('nan'))*100:.1f}%)")

    os.makedirs(PLOT_DIR, exist_ok=True)
    summary = {}

    # ---- 1. calibration ---------------------------------------------------
    print("\n[1/3] Calibration...")
    val_labels, val_logits = collect_logits(model, val_loader, device)
    test_labels, test_logits = collect_logits(model, test_loader, device)

    temperature = fit_temperature(val_labels, val_logits)
    probs_raw = torch.softmax(torch.from_numpy(test_logits), dim=1).numpy()
    probs_cal = torch.softmax(torch.from_numpy(test_logits) / temperature, dim=1).numpy()

    ece_raw, ece_cal = plot_calibration(
        test_labels, probs_raw, probs_cal, temperature,
        os.path.join(PLOT_DIR, "calibration.png"),
    )
    nll_raw = F.cross_entropy(torch.from_numpy(test_logits), torch.from_numpy(test_labels).long()).item()
    nll_cal = F.cross_entropy(torch.from_numpy(test_logits) / temperature, torch.from_numpy(test_labels).long()).item()
    print(f"  T = {temperature:.3f}   ECE {ece_raw:.3f} -> {ece_cal:.3f}   NLL {nll_raw:.3f} -> {nll_cal:.3f}")

    with open(os.path.join("results", "calibration.json"), "w") as f:
        json.dump({
            "temperature": temperature,
            "fitted_on": "validation set",
            "test_ece_raw": round(ece_raw, 4),
            "test_ece_calibrated": round(ece_cal, 4),
            "test_nll_raw": round(nll_raw, 4),
            "test_nll_calibrated": round(nll_cal, 4),
            "checkpoint": os.path.basename(args.ckpt),
        }, f, indent=2)
    summary["calibration"] = {"T": temperature, "ece_raw": ece_raw, "ece_cal": ece_cal}

    # ---- 2. test-time augmentation ----------------------------------------
    print("\n[2/3] Dihedral test-time augmentation (8 views/image)...")
    _, test_logits_tta = collect_logits_tta(model, test_loader, device)
    probs_tta = torch.softmax(torch.from_numpy(test_logits_tta) / temperature, dim=1).numpy()

    m_single = compute_metrics(test_labels, probs_cal.argmax(1), probs_cal, CLASS_NAMES)
    m_tta = compute_metrics(test_labels, probs_tta.argmax(1), probs_tta, CLASS_NAMES)
    plot_tta(m_single, m_tta, os.path.join(PLOT_DIR, "tta_comparison.png"))
    print(f"  accuracy  {m_single['accuracy']*100:.2f}% -> {m_tta['accuracy']*100:.2f}%")
    print(f"  macro AUC {m_single['macro_auc']:.4f} -> {m_tta['macro_auc']:.4f}")
    summary["tta"] = {
        "acc_single": m_single["accuracy"], "acc_tta": m_tta["accuracy"],
        "auc_single": m_single["macro_auc"], "auc_tta": m_tta["macro_auc"],
    }

    # ---- 3. Grad-CAM -------------------------------------------------------
    print("\n[3/3] Grad-CAM galleries...")
    preds_raw = probs_raw.argmax(1)
    gradcam_correct_gallery(
        model, test_ds, test_labels, preds_raw, probs_raw, device,
        os.path.join(PLOT_DIR, "gradcam_correct.png"),
    )
    gradcam_error_gallery(
        model, test_ds, test_labels, preds_raw, probs_raw, device,
        os.path.join(PLOT_DIR, "gradcam_errors.png"),
    )
    print(f"  saved to {PLOT_DIR}/gradcam_correct.png and gradcam_errors.png")

    with open(os.path.join("results", "analysis_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nDone. Plots in results/plots/, numbers in results/analysis_summary.json")


if __name__ == "__main__":
    main()
