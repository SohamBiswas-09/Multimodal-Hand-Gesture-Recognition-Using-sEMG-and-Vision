"""Reusable PyTorch Trainer with early stopping, checkpointing, and history logging."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.metrics import compute_classification_metrics


@dataclass
class TrainResult:
    """Structured result returned by Trainer.fit()."""

    best_epoch: int
    best_val_f1: float
    best_val_acc: float
    history: Dict[str, List[float]]
    checkpoint_path: Optional[Path]


class Trainer:
    """Unified PyTorch trainer for unimodal ('semg', 'vision') and 'multimodal' models."""

    def __init__(
        self,
        model: nn.Module,
        modality: str,
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 35,
        patience: int = 8,
        class_names: Optional[List[str]] = None,
    ) -> None:
        if modality not in ("semg", "vision", "multimodal"):
            raise ValueError(f"Unsupported modality: {modality}")
        self.model = model.to(device)
        self.modality = modality
        self.device = device
        self.epochs = epochs
        self.patience = patience
        self.class_names = class_names

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(epochs, 1)
        )

    def _forward_batch(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        labels = batch["label"].to(self.device)
        if self.modality == "semg":
            logits = self.model(batch["semg"].to(self.device))
        elif self.modality == "vision":
            logits = self.model(batch["vision"].to(self.device))
        else:
            logits = self.model(
                batch["semg"].to(self.device),
                batch["vision"].to(self.device),
            )
        return logits, labels

    def _run_epoch(self, loader: DataLoader, train: bool) -> Tuple[float, float, float]:
        self.model.train(train)
        total_loss = 0.0
        total_n = 0
        preds_all: List[int] = []
        labels_all: List[int] = []

        context = torch.enable_grad() if train else torch.no_grad()
        with context:
            for batch in loader:
                if train:
                    self.optimizer.zero_grad()
                logits, labels = self._forward_batch(batch)
                loss = self.criterion(logits, labels)
                if train:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
                    self.optimizer.step()

                bs = labels.size(0)
                total_loss += float(loss.item()) * bs
                total_n += bs
                preds_all.extend(logits.argmax(dim=1).detach().cpu().tolist())
                labels_all.extend(labels.detach().cpu().tolist())

        metrics = compute_classification_metrics(labels_all, preds_all, self.class_names)
        return total_loss / max(total_n, 1), metrics["accuracy"], metrics["macro_f1"]

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        checkpoint_path: Optional[Path] = None,
        history_path: Optional[Path] = None,
        verbose: bool = True,
    ) -> TrainResult:
        history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "train_f1": [],
            "val_f1": [],
        }

        best_val_f1 = -1.0
        best_val_acc = 0.0
        best_epoch = 0
        best_state = copy.deepcopy(self.model.state_dict())
        no_improve = 0

        for epoch in range(1, self.epochs + 1):
            tr_loss, tr_acc, tr_f1 = self._run_epoch(train_loader, train=True)
            va_loss, va_acc, va_f1 = self._run_epoch(val_loader, train=False)
            self.scheduler.step()

            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va_loss)
            history["train_acc"].append(tr_acc)
            history["val_acc"].append(va_acc)
            history["train_f1"].append(tr_f1)
            history["val_f1"].append(va_f1)

            if va_f1 > best_val_f1:
                best_val_f1 = va_f1
                best_val_acc = va_acc
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                no_improve = 0
            else:
                no_improve += 1

            if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == self.epochs or no_improve == 0):
                print(
                    f"  Epoch {epoch:02d}/{self.epochs:02d} | "
                    f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
                    f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_f1={va_f1:.4f}"
                )

            if no_improve >= self.patience:
                if verbose:
                    print(f"  Early stopping at epoch {epoch} (best epoch {best_epoch}, val_f1={best_val_f1:.4f})")
                break

        self.model.load_state_dict(best_state)
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": best_state,
                    "best_epoch": best_epoch,
                    "best_val_f1": best_val_f1,
                    "best_val_acc": best_val_acc,
                    "modality": self.modality,
                },
                checkpoint_path,
            )

        if history_path is not None:
            history_path.parent.mkdir(parents=True, exist_ok=True)
            with history_path.open("w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

        return TrainResult(
            best_epoch=best_epoch,
            best_val_f1=best_val_f1,
            best_val_acc=best_val_acc,
            history=history,
            checkpoint_path=checkpoint_path,
        )


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    modality: str,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Run inference over a DataLoader and return probabilities, predictions, labels, and subjects."""
    model.eval()
    probs_list: List[np.ndarray] = []
    preds_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []
    subjects_list: List[np.ndarray] = []

    for batch in loader:
        if modality == "semg":
            logits = model(batch["semg"].to(device))
        elif modality == "vision":
            logits = model(batch["vision"].to(device))
        elif modality == "multimodal":
            logits = model(batch["semg"].to(device), batch["vision"].to(device))
        else:
            raise ValueError(f"Unsupported modality: {modality}")

        probs = torch.softmax(logits, dim=1).cpu().numpy()
        probs_list.append(probs)
        preds_list.append(probs.argmax(axis=1))
        labels_list.append(batch["label"].numpy())
        subjects_list.append(batch["subject"].numpy())

    return {
        "probs": np.concatenate(probs_list, axis=0),
        "preds": np.concatenate(preds_list, axis=0),
        "labels": np.concatenate(labels_list, axis=0),
        "subjects": np.concatenate(subjects_list, axis=0),
    }
