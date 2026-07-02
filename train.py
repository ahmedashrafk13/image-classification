"""
Main entry point — runs all three experiments sequentially.

Experiment 1 — Baseline
  Head-only fine-tuning, basic augmentation, StepLR.
  Goal: establish a floor; understand dataset difficulty.

Experiment 2 — Advanced Augmentation + CosineAnnealingLR
  Fine-tune last two residual blocks, heavy augmentation, cosine schedule.
  Goal: measure how much augmentation diversity helps.

Experiment 3 — Progressive Unfreezing + OneCycleLR + Mixup
  Start frozen, unfreeze layers on a schedule; RandAugment + Mixup.
  Goal: squeeze out best accuracy using the full transfer-learning toolkit.

Usage:
  python train.py                         # run all three experiments
  python train.py --exp 2                 # run only experiment 2
  python train.py --epochs 15 --batch 64  # override defaults
"""

import argparse
import os
import sys
import torch
import torch.optim as optim

from download_data import download_galaxy10, CLASS_NAMES
from src.dataset import build_dataloaders, NUM_CLASSES
from src.model import build_model, print_model_summary
from src.trainer import Trainer
from src.evaluate import collect_predictions, compute_metrics, print_metrics
from src.utils import (
    save_training_curves,
    save_confusion_matrix,
    save_auc_bar,
    compare_experiments,
)

CHECKPOINTS_DIR = os.path.join("results", "checkpoints")
PLOTS_DIR       = os.path.join("results", "plots")
DATA_H5         = os.path.join("data", "Galaxy10_DECals.h5")


# ──────────────────────────────────────────────────────────────────────────────
# Experiment runners
# ──────────────────────────────────────────────────────────────────────────────

def run_experiment_1(device, h5_path, epochs, batch_size, num_workers):
    """
    Baseline: head-only fine-tuning, basic augmentation, StepLR.
    Reasoning: Freezing the backbone is standard practice when the target
    domain (galaxies) differs significantly from ImageNet. This shows us
    what pretrained features alone can achieve before any backbone updates.
    """
    print("\n" + "="*70)
    print("EXPERIMENT 1 — Baseline (head-only, basic augmentation, StepLR)")
    print("="*70)

    train_loader, val_loader, test_loader, class_counts = build_dataloaders(
        h5_path,
        augmentation="basic",
        batch_size=batch_size,
        num_workers=num_workers,
        oversample=True,
    )
    print(f"  Train: {len(train_loader.dataset):,}  Val: {len(val_loader.dataset):,}  Test: {len(test_loader.dataset):,}")

    model = build_model(num_classes=NUM_CLASSES, freeze_mode="head_only", dropout_p=0.4)
    model = model.to(device)
    print_model_summary(model)

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_classes=NUM_CLASSES,
        label_smoothing=0.05,
        use_mixup=False,
        use_amp=(device.type == "cuda"),
        scheduler_step_per_batch=False,
        patience=8,
    )

    save_path   = os.path.join(CHECKPOINTS_DIR, "exp1_best.pth")
    resume_path = os.path.join(CHECKPOINTS_DIR, "exp1_resume.pth")
    history = trainer.fit(train_loader, val_loader, epochs=epochs, save_path=save_path, resume_path=resume_path)

    # Load best checkpoint for evaluation
    if os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"  Loaded best checkpoint (epoch {ckpt['epoch']}, val acc {ckpt['val_acc']*100:.2f}%)")

    labels, preds, probs = collect_predictions(model, test_loader, device)
    metrics = compute_metrics(labels, preds, probs, CLASS_NAMES)
    print_metrics(metrics, CLASS_NAMES)

    save_training_curves(history, "exp1_baseline", PLOTS_DIR)
    save_confusion_matrix(metrics["confusion_matrix"], CLASS_NAMES, "exp1_baseline", PLOTS_DIR)
    save_auc_bar(metrics["per_class_auc"], CLASS_NAMES, "exp1_baseline", PLOTS_DIR)

    return metrics, history


def run_experiment_2(device, h5_path, epochs, batch_size, num_workers):
    """
    Advanced Augmentation + CosineAnnealingLR + fine-tune last 2 blocks.
    Reasoning: Galaxies have 360° rotational symmetry and can be flipped
    freely, so aggressive augmentation is domain-appropriate. Cosine annealing
    lets the model explore at high LR early and refine at low LR late.
    Failure mode to watch: too-heavy augmentation can prevent convergence if
    the backbone is still frozen — here we open more layers to compensate.
    """
    print("\n" + "="*70)
    print("EXPERIMENT 2 — Advanced Augmentation + CosineAnnealingLR")
    print("="*70)

    train_loader, val_loader, test_loader, class_counts = build_dataloaders(
        h5_path,
        augmentation="advanced",
        batch_size=batch_size,
        num_workers=num_workers,
        oversample=True,
    )
    print(f"  Train: {len(train_loader.dataset):,}  Val: {len(val_loader.dataset):,}  Test: {len(test_loader.dataset):,}")

    model = build_model(num_classes=NUM_CLASSES, freeze_mode="last_two", dropout_p=0.5)
    model = model.to(device)
    print_model_summary(model)

    # Differential learning rates: backbone layers get 10x smaller LR
    backbone_params = []
    head_params     = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "fc" in name:
            head_params.append(p)
        else:
            backbone_params.append(p)

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": 5e-5},
        {"params": head_params,     "lr": 5e-4},
    ], weight_decay=1e-4)

    t_max = epochs  # cosine period = full training run
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=1e-6)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_classes=NUM_CLASSES,
        label_smoothing=0.1,
        use_mixup=False,
        use_amp=(device.type == "cuda"),
        scheduler_step_per_batch=False,
        patience=10,
    )

    save_path   = os.path.join(CHECKPOINTS_DIR, "exp2_best.pth")
    resume_path = os.path.join(CHECKPOINTS_DIR, "exp2_resume.pth")
    history = trainer.fit(train_loader, val_loader, epochs=epochs, save_path=save_path, resume_path=resume_path)

    if os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"  Loaded best checkpoint (epoch {ckpt['epoch']}, val acc {ckpt['val_acc']*100:.2f}%)")

    labels, preds, probs = collect_predictions(model, test_loader, device)
    metrics = compute_metrics(labels, preds, probs, CLASS_NAMES)
    print_metrics(metrics, CLASS_NAMES)

    save_training_curves(history, "exp2_adv_aug", PLOTS_DIR)
    save_confusion_matrix(metrics["confusion_matrix"], CLASS_NAMES, "exp2_adv_aug", PLOTS_DIR)
    save_auc_bar(metrics["per_class_auc"], CLASS_NAMES, "exp2_adv_aug", PLOTS_DIR)

    return metrics, history


def run_experiment_3(device, h5_path, epochs, batch_size, num_workers):
    """
    Progressive Unfreezing + OneCycleLR + Mixup + RandAugment.
    Reasoning: Progressive unfreezing (Howard & Ruder, 2018) avoids
    catastrophic forgetting — the backbone adapts slowly while the head
    stabilises first. OneCycleLR's superconvergence matches well with
    Mixup by providing a smooth annealing that lets soft labels settle.
    Failure mode: unfreezing too early (before head converges) collapses
    accuracy; schedule is conservative (epochs 6 / 12 / 18).
    """
    print("\n" + "="*70)
    print("EXPERIMENT 3 — Progressive Unfreezing + OneCycleLR + Mixup")
    print("="*70)

    train_loader, val_loader, test_loader, class_counts = build_dataloaders(
        h5_path,
        augmentation="progressive",
        batch_size=batch_size,
        num_workers=num_workers,
        oversample=True,
    )
    print(f"  Train: {len(train_loader.dataset):,}  Val: {len(val_loader.dataset):,}  Test: {len(test_loader.dataset):,}")

    # Start fully frozen (only FC trainable)
    model = build_model(num_classes=NUM_CLASSES, freeze_mode="head_only", dropout_p=0.4)
    model = model.to(device)
    print_model_summary(model)

    # OneCycleLR requires knowing steps_per_epoch at init
    steps_per_epoch = len(train_loader)
    total_steps     = epochs * steps_per_epoch

    optimizer = optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-2,
        momentum=0.9,
        weight_decay=1e-4,
        nesterov=True,
    )

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=5e-3,
        total_steps=total_steps,
        pct_start=0.3,
        anneal_strategy="cos",
        div_factor=25.0,
        final_div_factor=1e4,
    )

    # Progressive unfreeze schedule
    # epoch 6  → unfreeze layer4
    # epoch 12 → unfreeze layer3
    # epoch 18 → unfreeze layer2
    prog_unfreeze = {}
    if epochs > 6:
        prog_unfreeze[6]  = "layer4"
    if epochs > 12:
        prog_unfreeze[12] = "layer3"
    if epochs > 18:
        prog_unfreeze[18] = "layer2"

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_classes=NUM_CLASSES,
        label_smoothing=0.1,
        use_mixup=True,
        mixup_alpha=0.4,
        use_amp=(device.type == "cuda"),
        scheduler_step_per_batch=True,   # OneCycleLR steps per batch
        patience=12,
    )

    save_path   = os.path.join(CHECKPOINTS_DIR, "exp3_best.pth")
    resume_path = os.path.join(CHECKPOINTS_DIR, "exp3_resume.pth")
    history = trainer.fit(
        train_loader, val_loader,
        epochs=epochs,
        save_path=save_path,
        progressive_unfreeze=prog_unfreeze,
        resume_path=resume_path,
    )

    if os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"  Loaded best checkpoint (epoch {ckpt['epoch']}, val acc {ckpt['val_acc']*100:.2f}%)")

    labels, preds, probs = collect_predictions(model, test_loader, device)
    metrics = compute_metrics(labels, preds, probs, CLASS_NAMES)
    print_metrics(metrics, CLASS_NAMES)

    save_training_curves(history, "exp3_progressive", PLOTS_DIR)
    save_confusion_matrix(metrics["confusion_matrix"], CLASS_NAMES, "exp3_progressive", PLOTS_DIR)
    save_auc_bar(metrics["per_class_auc"], CLASS_NAMES, "exp3_progressive", PLOTS_DIR)

    return metrics, history


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Galaxy10 DECals — ResNet-18 experiments")
    parser.add_argument("--exp",        type=int, default=0,
                        help="Which experiment to run (1/2/3). 0 = all (default).")
    parser.add_argument("--epochs",     type=int, default=30,
                        help="Number of training epochs (default 30).")
    parser.add_argument("--batch",      type=int, default=32,
                        help="Batch size (default 32).")
    parser.add_argument("--workers",    type=int, default=4,
                        help="DataLoader num_workers (default 4).")
    parser.add_argument("--no-download", action="store_true",
                        help="Skip data download (assumes data/Galaxy10_DECals.h5 exists).")
    args = parser.parse_args()

    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Device selection
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Device: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Device: Apple Silicon MPS")
    else:
        device = torch.device("cpu")
        print("Device: CPU (training will be slow — consider using a GPU)")

    # Data
    if not args.no_download:
        h5_path = download_galaxy10()
    else:
        h5_path = DATA_H5
        if not os.path.exists(h5_path):
            print(f"ERROR: {h5_path} not found. Remove --no-download to fetch it.")
            sys.exit(1)

    print(f"\nDataset: {h5_path}")
    print(f"Classes: {', '.join(CLASS_NAMES)}\n")

    all_results = {}

    to_run = [1, 2, 3] if args.exp == 0 else [args.exp]

    for exp_id in to_run:
        if exp_id == 1:
            metrics, history = run_experiment_1(device, h5_path, args.epochs, args.batch, args.workers)
            all_results["Exp1 Baseline"] = {
                "val_acc":   max(m.accuracy for m in history.val),
                "macro_auc": metrics["macro_auc"],
            }
        elif exp_id == 2:
            metrics, history = run_experiment_2(device, h5_path, args.epochs, args.batch, args.workers)
            all_results["Exp2 Adv Aug"] = {
                "val_acc":   max(m.accuracy for m in history.val),
                "macro_auc": metrics["macro_auc"],
            }
        elif exp_id == 3:
            metrics, history = run_experiment_3(device, h5_path, args.epochs, args.batch, args.workers)
            all_results["Exp3 Progressive"] = {
                "val_acc":   max(m.accuracy for m in history.val),
                "macro_auc": metrics["macro_auc"],
            }

    if len(all_results) > 1:
        compare_experiments(all_results, PLOTS_DIR)
        print("\n== Final Results ==")
        for name, r in all_results.items():
            print(f"  {name:<22s}  Val Acc {r['val_acc']*100:.2f}%  Macro AUC {r['macro_auc']:.4f}")

    print(f"\nPlots saved to     ./{PLOTS_DIR}/")
    print(f"Checkpoints saved to ./{CHECKPOINTS_DIR}/")


if __name__ == "__main__":
    main()
