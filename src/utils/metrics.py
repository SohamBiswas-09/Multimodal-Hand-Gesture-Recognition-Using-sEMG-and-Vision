"""Classification metrics, model complexity, and inference latency utilities."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str] | None = None,
) -> Dict[str, Any]:
    """Compute comprehensive multi-class classification metrics.

    Returns accuracy, macro precision/recall/F1, weighted F1, confusion matrix,
    and per-class precision/recall/F1/support.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(len(class_names))) if class_names is not None else None

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_p = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels).tolist()

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=list(class_names) if class_names is not None else None,
        output_dict=True,
        zero_division=0,
    )

    per_class: Dict[str, Dict[str, float]] = {}
    keys = list(class_names) if class_names is not None else [str(k) for k in sorted(set(y_true_arr))]
    for k in keys:
        if k in report:
            per_class[k] = {
                "precision": float(report[k]["precision"]),
                "recall": float(report[k]["recall"]),
                "f1": float(report[k]["f1-score"]),
                "support": int(report[k]["support"]),
            }

    return {
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "confusion_matrix": cm,
        "per_class": per_class,
        "num_samples": int(len(y_true_arr)),
    }


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


@torch.no_grad()
def measure_inference_latency_ms(
    model: torch.nn.Module,
    sample_inputs: tuple[torch.Tensor, ...],
    device: torch.device,
    warmup_runs: int = 10,
    timed_runs: int = 50,
) -> Dict[str, float]:
    """Measure single-sample / batch forward-pass latency in milliseconds."""
    model.eval()
    moved = tuple(x.to(device) for x in sample_inputs)

    for _ in range(warmup_runs):
        _ = model(*moved)
    if device.type == "cuda":
        torch.cuda.synchronize()

    timings_ms: List[float] = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        _ = model(*moved)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "p95_ms": float(np.percentile(arr, 95)),
    }
