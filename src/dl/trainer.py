"""PyTorch training loop with AdamW, ReduceLROnPlateau, EarlyStopping, and gradient clipping."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from src.dl.dataset import SecomTabularDataset


class EarlyStopping:
    """Stop training when a monitored validation metric stops improving and restore best weights."""

    def __init__(self, patience: int = 15, min_delta: float = 1e-4, mode: str = "max") -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score: float = -np.inf if mode == "max" else np.inf
        self.best_epoch: int = 0
        self.counter: int = 0
        self.best_state_dict: dict[str, torch.Tensor] | None = None
        self.should_stop: bool = False

    def step(self, score: float, epoch: int, model: nn.Module) -> bool:
        improved = (
            score > self.best_score + self.min_delta
            if self.mode == "max"
            else score < self.best_score - self.min_delta
        )
        if improved or self.best_state_dict is None:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.counter = 0
            self.best_state_dict = copy.deepcopy(model.state_dict())
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


class Trainer:
    """Reusable PyTorch trainer for binary tabular classification on SECOM."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        max_grad_norm: float = 1.0,
        patience: int = 18,
        lr_patience: int = 6,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=0.5,
            patience=lr_patience,
            min_lr=1e-5,
        )
        self.early_stopping = EarlyStopping(patience=patience, min_delta=1e-4, mode="max")
        self.max_grad_norm = max_grad_norm

    @torch.no_grad()
    def predict_proba(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Predict positive class probabilities on NumPy features."""
        self.model.eval()
        ds = SecomTabularDataset(x)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        probs: list[np.ndarray] = []
        for batch_x in loader:
            logits = self.model(batch_x.to(self.device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(probs, axis=0)

    def _eval_epoch(self, loader: DataLoader) -> tuple[float, float, float]:
        self.model.eval()
        total_loss = 0.0
        n_items = 0
        all_probs: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []
        with torch.no_grad():
            for bx, by in loader:
                bx = bx.to(self.device)
                by = by.to(self.device)
                logits = self.model(bx)
                loss = self.criterion(logits, by)
                bs = int(bx.shape[0])
                total_loss += float(loss.item()) * bs
                n_items += bs
                all_probs.append(torch.sigmoid(logits).cpu().numpy())
                all_targets.append(by.cpu().numpy())
        y_prob = np.concatenate(all_probs)
        y_true = np.concatenate(all_targets)
        pr_auc = float(average_precision_score(y_true, y_prob))
        roc_auc = float(roc_auc_score(y_true, y_prob))
        return total_loss / max(n_items, 1), pr_auc, roc_auc

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 80,
        batch_size: int = 64,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Train model with EarlyStopping on validation PR-AUC and restore best weights."""
        generator = torch.Generator().manual_seed(seed)
        # Drop last batch only if remainder == 1 so BatchNorm1d never receives batch size 1
        drop_last = (len(x_train) % batch_size) == 1
        train_loader = DataLoader(
            SecomTabularDataset(x_train, y_train),
            batch_size=batch_size,
            shuffle=True,
            drop_last=drop_last,
            generator=generator,
        )
        val_loader = DataLoader(
            SecomTabularDataset(x_val, y_val),
            batch_size=256,
            shuffle=False,
        )

        history: dict[str, list[float]] = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "val_pr_auc": [],
            "val_roc_auc": [],
            "lr": [],
        }

        for epoch in range(1, epochs + 1):
            self.model.train()
            running_loss = 0.0
            n_seen = 0
            for bx, by in train_loader:
                bx = bx.to(self.device)
                by = by.to(self.device)
                self.optimizer.zero_grad()
                logits = self.model(bx)
                loss = self.criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
                self.optimizer.step()

                bs = int(bx.shape[0])
                running_loss += float(loss.item()) * bs
                n_seen += bs

            train_loss = running_loss / max(n_seen, 1)
            val_loss, val_pr_auc, val_roc_auc = self._eval_epoch(val_loader)
            current_lr = float(self.optimizer.param_groups[0]["lr"])

            history["epoch"].append(epoch)
            history["train_loss"].append(round(train_loss, 5))
            history["val_loss"].append(round(val_loss, 5))
            history["val_pr_auc"].append(round(val_pr_auc, 5))
            history["val_roc_auc"].append(round(val_roc_auc, 5))
            history["lr"].append(current_lr)

            self.scheduler.step(val_pr_auc)
            self.early_stopping.step(val_pr_auc, epoch, self.model)
            if self.early_stopping.should_stop:
                break

        if self.early_stopping.best_state_dict is not None:
            self.model.load_state_dict(self.early_stopping.best_state_dict)

        return {
            "best_epoch": self.early_stopping.best_epoch,
            "best_val_pr_auc": round(self.early_stopping.best_score, 4),
            "epochs_trained": len(history["epoch"]),
            "history": history,
        }
