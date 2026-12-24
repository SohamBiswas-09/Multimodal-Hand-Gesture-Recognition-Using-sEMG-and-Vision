"""Publication-quality plotting helpers for learning curves, confusion matrices, occlusion, and sEMG."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


sns.set_theme(style="whitegrid", context="notebook")


def plot_learning_curves(
    history: Dict[str, List[float]],
    title: str,
    save_path: Path,
) -> None:
    """Plot training and validation loss and accuracy curves side-by-side."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2, linestyle="--")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title(f"{title} — Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train Acc", linewidth=2)
    axes[1].plot(epochs, history["val_acc"], label="Val Acc", linewidth=2, linestyle="--")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title(f"{title} — Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]] | np.ndarray,
    class_names: Sequence[str],
    title: str,
    save_path: Path,
    normalize: bool = True,
) -> None:
    """Plot a confusion matrix heatmap (normalized by true row by default)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm, dtype=np.float64)
    if normalize:
        row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0)
        cm_display = cm_arr / row_sums
        fmt = ".2f"
    else:
        cm_display = cm_arr
        fmt = ".0f"

    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0 if normalize else None,
        ax=ax,
    )
    ax.set_xlabel("Predicted Gesture")
    ax.set_ylabel("True Gesture")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_modality_comparison(
    model_names: Sequence[str],
    accuracies: Sequence[float],
    macro_f1s: Sequence[float],
    title: str,
    save_path: Path,
) -> None:
    """Grouped bar chart comparing Accuracy and Macro-F1 across models."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(model_names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(max(8, len(model_names) * 1.4), 4.8))
    b1 = ax.bar(x - width / 2, accuracies, width, label="Accuracy", color="#2b6cb0")
    b2 = ax.bar(x + width / 2, macro_f1s, width, label="Macro-F1", color="#38a169")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_occlusion_robustness(
    levels: Sequence[float],
    series: Dict[str, Sequence[float]],
    ylabel: str,
    title: str,
    save_path: Path,
) -> None:
    """Line chart of Accuracy or Macro-F1 vs. Visual Occlusion Severity (%)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    pct = [lv * 100.0 for lv in levels]

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    markers = ["o", "s", "^", "D", "v", "P", "*"]
    for idx, (label, vals) in enumerate(series.items()):
        ax.plot(
            pct,
            vals,
            marker=markers[idx % len(markers)],
            linewidth=2.2,
            markersize=6.5,
            label=label,
        )

    ax.set_xlabel("Visual Occlusion Severity (%)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(-3, 103)
    ax.set_ylim(0.0, 1.05)
    ax.set_title(title)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_semg_waveform(
    signal: np.ndarray,
    fs_hz: float = 200.0,
    title: str = "8-Channel sEMG Window",
) -> plt.Figure:
    """Return a Matplotlib Figure displaying multichannel sEMG waveforms."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T  # Convert (C, T) -> (T, C)
    t = np.arange(arr.shape[0]) / fs_hz
    n_ch = arr.shape[1]

    fig, axes = plt.subplots(n_ch, 1, figsize=(8, max(3.5, n_ch * 0.7)), sharex=True)
    if n_ch == 1:
        axes = [axes]
    for ch in range(n_ch):
        axes[ch].plot(t, arr[:, ch], linewidth=1.0, color="#1a365d")
        axes[ch].set_ylabel(f"Ch {ch+1}", rotation=0, labelpad=22, fontsize=8)
        axes[ch].tick_params(axis="y", labelsize=7)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig
