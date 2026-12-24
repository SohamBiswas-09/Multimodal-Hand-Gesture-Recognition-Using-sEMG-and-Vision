"""Reproducibility helpers for deterministic experiments."""

from __future__ import annotations

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set random seeds across Python, NumPy, and PyTorch.

    Args:
        seed: Integer random seed.
        deterministic: If True, enables deterministic cuDNN algorithms.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device_pref: str = "auto") -> torch.device:
    """Resolve PyTorch compute device from configuration preference."""
    pref = device_pref.lower().strip()
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested in config, but no CUDA device is available.")
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
