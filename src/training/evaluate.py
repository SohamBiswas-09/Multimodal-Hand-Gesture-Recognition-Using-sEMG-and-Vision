"""Evaluation utilities including per-subject breakdowns and latency/complexity reporting."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.training.trainer import predict_loader
from src.utils.metrics import (
    compute_classification_metrics,
    count_parameters,
    measure_inference_latency_ms,
)


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    modality: str,
    device: torch.device,
    class_names: Sequence[str],
    benchmark_latency: bool = True,
) -> Dict[str, Any]:
    """Evaluate a PyTorch model on a DataLoader with per-subject and latency stats."""
    out = predict_loader(model, loader, modality=modality, device=device)
    metrics = compute_classification_metrics(out["labels"], out["preds"], class_names=class_names)
    metrics["params"] = count_parameters(model)

    # Subject-independent per-subject breakdown
    per_subject: Dict[str, Dict[str, float]] = {}
    for subj in sorted(set(int(s) for s in out["subjects"].tolist())):
        mask = out["subjects"] == subj
        sm = compute_classification_metrics(out["labels"][mask], out["preds"][mask], class_names=class_names)
        per_subject[f"subject_{subj:02d}"] = {
            "accuracy": sm["accuracy"],
            "macro_f1": sm["macro_f1"],
            "num_samples": sm["num_samples"],
        }
    metrics["per_subject"] = per_subject

    if benchmark_latency:
        sample_batch = next(iter(loader))
        if modality == "semg":
            sample_inputs = (sample_batch["semg"][:1],)
        elif modality == "vision":
            sample_inputs = (sample_batch["vision"][:1],)
        else:
            sample_inputs = (sample_batch["semg"][:1], sample_batch["vision"][:1])
        metrics["latency_ms"] = measure_inference_latency_ms(model, sample_inputs, device=device)

    return metrics
