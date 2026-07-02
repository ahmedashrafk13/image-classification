"""
Visualization helpers: training curves, confusion matrix heatmap, AUC bar chart.
All plots are saved to the results directory.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt
import seaborn as sns


def save_training_curves(history, exp_name: str, results_dir: str = "results/plots"):
    os.makedirs(results_dir, exist_ok=True)

    train_acc = [m.accuracy * 100 for m in history.train]
    val_acc   = [m.accuracy * 100 for m in history.val]
    train_loss = [m.loss for m in history.train]
    val_loss   = [m.loss for m in history.val]
    epochs     = list(range(1, len(train_acc) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"Training Curves — {exp_name}", fontsize=13)

    # Accuracy
    axes[0].plot(epochs, train_acc, label="Train")
    axes[0].plot(epochs, val_acc,   label="Val")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Accuracy"); axes[0].legend(); axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(epochs, train_loss, label="Train")
    axes[1].plot(epochs, val_loss,   label="Val")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].set_title("Loss"); axes[1].legend(); axes[1].grid(alpha=0.3)

    # LR
    axes[2].plot(epochs, history.lr, color="green")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Learning Rate")
    axes[2].set_title("LR Schedule"); axes[2].set_yscale("log"); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(results_dir, f"{exp_name}_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved training curves -> {path}")


def save_confusion_matrix(cm: np.ndarray, class_names: list, exp_name: str, results_dir: str = "results/plots"):
    os.makedirs(results_dir, exist_ok=True)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        vmin=0, vmax=1,
    )
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Normalized Confusion Matrix — {exp_name}")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    path = os.path.join(results_dir, f"{exp_name}_confusion.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved confusion matrix -> {path}")


def save_auc_bar(per_class_auc: list, class_names: list, exp_name: str, results_dir: str = "results/plots"):
    os.makedirs(results_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#2196F3" if v >= 0.9 else "#FF9800" if v >= 0.8 else "#F44336"
              for v in per_class_auc]
    bars = ax.barh(class_names, per_class_auc, color=colors)
    ax.set_xlim(0.5, 1.0)
    ax.axvline(x=0.9, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    for bar, val in zip(bars, per_class_auc):
        ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8)
    ax.set_xlabel("AUC (One-vs-Rest)")
    ax.set_title(f"Per-Class AUC — {exp_name}")
    plt.tight_layout()

    path = os.path.join(results_dir, f"{exp_name}_auc.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved AUC bar chart -> {path}")


def compare_experiments(results: dict, results_dir: str = "results/plots"):
    """Bar chart comparing val accuracy and macro AUC across all experiments."""
    os.makedirs(results_dir, exist_ok=True)
    names    = list(results.keys())
    val_accs = [results[n]["val_acc"] * 100 for n in names]
    aucs     = [results[n]["macro_auc"]     for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx()

    bars1 = ax1.bar(x - width/2, val_accs, width, label="Val Acc (%)", color="#42A5F5")
    bars2 = ax2.bar(x + width/2, aucs,     width, label="Macro AUC",   color="#66BB6A")

    ax1.set_ylabel("Validation Accuracy (%)")
    ax2.set_ylabel("Macro AUC (OvR)")
    ax1.set_xticks(x); ax1.set_xticklabels(names, rotation=15)
    ax1.set_title("Experiment Comparison")
    ax1.set_ylim(0, 100)
    ax2.set_ylim(0.5, 1.0)

    for b, v in zip(bars1, val_accs):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5,
                 f"{v:.1f}", ha="center", fontsize=9)
    for b, v in zip(bars2, aucs):
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.003,
                 f"{v:.3f}", ha="center", fontsize=9)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")

    plt.tight_layout()
    path = os.path.join(results_dir, "experiment_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\n  Saved experiment comparison -> {path}")
