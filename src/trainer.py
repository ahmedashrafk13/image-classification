"""
Generic training / validation loop with:
  - Label smoothing loss
  - Mixed precision (AMP) when a CUDA GPU is available
  - Mixup augmentation (optional)
  - Early stopping
  - Per-epoch metric logging
"""

import os
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class EpochMetrics:
    loss: float = 0.0
    accuracy: float = 0.0
    top3_accuracy: float = 0.0


@dataclass
class TrainHistory:
    train: List[EpochMetrics] = field(default_factory=list)
    val:   List[EpochMetrics] = field(default_factory=list)
    lr:    List[float]        = field(default_factory=list)


def mixup_batch(images, labels, num_classes: int, alpha: float = 0.4):
    """Returns mixed images and (label_a, label_b, lam) for soft loss."""
    lam = np.random.beta(alpha, alpha)
    batch_size = images.size(0)
    rand_idx = torch.randperm(batch_size, device=images.device)
    mixed = lam * images + (1 - lam) * images[rand_idx]
    return mixed, labels, labels[rand_idx], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def top_k_accuracy(outputs: torch.Tensor, targets: torch.Tensor, k: int = 3) -> float:
    with torch.no_grad():
        _, topk = outputs.topk(k, dim=1)
        correct = topk.eq(targets.view(-1, 1).expand_as(topk))
        return correct.any(dim=1).float().mean().item()


class EarlyStopping:
    def __init__(self, patience: int = 8, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.best      = None
        self.counter   = 0
        self.should_stop = False

    def step(self, val_acc: float) -> bool:
        if self.best is None or val_acc > self.best + self.min_delta:
            self.best    = val_acc
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[_LRScheduler],
        device: torch.device,
        num_classes: int = 10,
        label_smoothing: float = 0.1,
        use_mixup: bool = False,
        mixup_alpha: float = 0.4,
        use_amp: bool = True,
        scheduler_step_per_batch: bool = False,
        patience: int = 10,
    ):
        self.model      = model
        self.optimizer  = optimizer
        self.scheduler  = scheduler
        self.device     = device
        self.num_classes = num_classes
        self.use_mixup  = use_mixup
        self.mixup_alpha = mixup_alpha
        self.scheduler_step_per_batch = scheduler_step_per_batch
        self.early_stopping = EarlyStopping(patience=patience)

        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.use_amp   = use_amp and device.type == "cuda"
        self.scaler    = GradScaler() if self.use_amp else None

    # ------------------------------------------------------------------
    def _train_epoch(self, loader: DataLoader) -> EpochMetrics:
        self.model.train()
        total_loss = total_correct = total_top3 = total_samples = 0

        for images, labels in tqdm(loader, leave=False, desc="  train"):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            if self.use_mixup:
                images, y_a, y_b, lam = mixup_batch(images, labels, self.num_classes, self.mixup_alpha)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.use_amp):
                outputs = self.model(images)
                if self.use_mixup:
                    loss = mixup_criterion(self.criterion, outputs, y_a, y_b, lam)
                else:
                    loss = self.criterion(outputs, labels)

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            if self.scheduler_step_per_batch and self.scheduler:
                self.scheduler.step()

            bs = images.size(0)
            total_loss    += loss.item() * bs
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_top3    += top_k_accuracy(outputs, labels, k=3) * bs
            total_samples += bs

        return EpochMetrics(
            loss         = total_loss    / total_samples,
            accuracy     = total_correct / total_samples,
            top3_accuracy= total_top3    / total_samples,
        )

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _val_epoch(self, loader: DataLoader) -> EpochMetrics:
        self.model.eval()
        total_loss = total_correct = total_top3 = total_samples = 0

        for images, labels in tqdm(loader, leave=False, desc="  val  "):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with autocast(enabled=self.use_amp):
                outputs = self.model(images)
                loss    = self.criterion(outputs, labels)

            bs = images.size(0)
            total_loss    += loss.item() * bs
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_top3    += top_k_accuracy(outputs, labels, k=3) * bs
            total_samples += bs

        return EpochMetrics(
            loss         = total_loss    / total_samples,
            accuracy     = total_correct / total_samples,
            top3_accuracy= total_top3    / total_samples,
        )

    # ------------------------------------------------------------------
    def fit(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
        epochs: int,
        save_path: Optional[str] = None,
        progressive_unfreeze: Optional[Dict[int, str]] = None,
        resume_path: Optional[str] = None,
    ) -> TrainHistory:
        """
        progressive_unfreeze: dict mapping epoch number -> layer name to unfreeze.
        e.g. {5: 'layer4', 10: 'layer3', 15: 'layer2'}
        resume_path: if set, full training state (model/optimizer/scheduler/scaler/
        early-stopping/history) is checkpointed here every epoch, and reloaded from
        here on the next call if the file exists — so a killed/disconnected run
        picks back up at the next epoch instead of restarting. The file is removed
        once the run reaches a natural end (epoch limit or early stopping).
        """
        from src.model import unfreeze_layer

        history = TrainHistory()
        best_val_acc = 0.0
        start_epoch = 1

        if resume_path and os.path.exists(resume_path):
            ckpt = torch.load(resume_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state"])

            # Re-apply any progressive unfreezes already due by the checkpointed
            # epoch, in the same order as originally applied, so the optimizer's
            # param groups line up with the saved optimizer state below.
            if progressive_unfreeze:
                for unfreeze_epoch, layer in sorted(progressive_unfreeze.items()):
                    if unfreeze_epoch <= ckpt["epoch"]:
                        unfreeze_layer(self.model, layer, optimizer=self.optimizer)

            self.optimizer.load_state_dict(ckpt["optimizer_state"])
            if self.scheduler and ckpt.get("scheduler_state") is not None:
                self.scheduler.load_state_dict(ckpt["scheduler_state"])
            if self.scaler and ckpt.get("scaler_state") is not None:
                self.scaler.load_state_dict(ckpt["scaler_state"])

            self.early_stopping.best    = ckpt["early_stopping_best"]
            self.early_stopping.counter = ckpt["early_stopping_counter"]
            history      = ckpt["history"]
            best_val_acc = ckpt["best_val_acc"]
            start_epoch  = ckpt["epoch"] + 1
            print(f"  Resumed from epoch {ckpt['epoch']} (best val acc so far {best_val_acc*100:.2f}%)")

        for epoch in range(start_epoch, epochs + 1):
            t0 = time.time()

            # Progressive unfreeze
            if progressive_unfreeze and epoch in progressive_unfreeze:
                layer = progressive_unfreeze[epoch]
                unfreeze_layer(self.model, layer, optimizer=self.optimizer)
                print(f"  >> Unfreezing '{layer}' at epoch {epoch}")

            train_m = self._train_epoch(train_loader)
            val_m   = self._val_epoch(val_loader)

            current_lr = self.optimizer.param_groups[0]["lr"]
            history.train.append(train_m)
            history.val.append(val_m)
            history.lr.append(current_lr)

            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train loss {train_m.loss:.4f}  acc {train_m.accuracy*100:.2f}% | "
                f"Val loss {val_m.loss:.4f}  acc {val_m.accuracy*100:.2f}%  "
                f"top3 {val_m.top3_accuracy*100:.2f}% | "
                f"LR {current_lr:.2e} | {elapsed:.1f}s"
            )

            # Step epoch-level schedulers
            if self.scheduler and not self.scheduler_step_per_batch:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_m.loss)
                else:
                    self.scheduler.step()

            # Save best checkpoint
            if save_path and val_m.accuracy > best_val_acc:
                best_val_acc = val_m.accuracy
                torch.save({
                    "epoch":      epoch,
                    "model_state": self.model.state_dict(),
                    "val_acc":    best_val_acc,
                }, save_path)

            if resume_path:
                torch.save({
                    "epoch":            epoch,
                    "model_state":      self.model.state_dict(),
                    "optimizer_state":  self.optimizer.state_dict(),
                    "scheduler_state":  self.scheduler.state_dict() if self.scheduler else None,
                    "scaler_state":     self.scaler.state_dict() if self.scaler else None,
                    "early_stopping_best":    self.early_stopping.best,
                    "early_stopping_counter": self.early_stopping.counter,
                    "history":          history,
                    "best_val_acc":     best_val_acc,
                }, resume_path)

            if self.early_stopping.step(val_m.accuracy):
                print(f"  Early stopping triggered after {epoch} epochs.")
                break

        print(f"\nBest val accuracy: {best_val_acc*100:.2f}%")

        # Training reached a natural end (not interrupted) — the resume
        # checkpoint is no longer needed, and leaving it would cause the next
        # run of this experiment to incorrectly resume from a finished state.
        if resume_path and os.path.exists(resume_path):
            os.remove(resume_path)

        return history
