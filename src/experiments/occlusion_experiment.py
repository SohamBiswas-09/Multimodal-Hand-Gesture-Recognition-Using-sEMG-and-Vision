"""Experiment 2: Vision-only robustness evaluation across visual occlusion severities and modes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import MultimodalGestureDataset, build_synchronized_dataset_cache
from src.models.vision_model import build_vision_model
from src.training.evaluate import evaluate_model
from src.utils.config import load_config, load_experiments_config, resolve_path
from src.utils.seed import resolve_device, set_seed
from src.visualization.plots import plot_occlusion_robustness


def run_exp2_vision_occlusion(
    cfg: Dict[str, Any],
    exp_cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Evaluate trained Vision-only models across occlusion levels (0% -> 100%) and modes."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = resolve_device(cfg["project"]["device"])
    gestures: List[str] = list(cfg["dataset"]["gestures"])

    cache_dir = build_synchronized_dataset_cache(cfg, force_rebuild=False)
    checkpoints_dir = resolve_path(cfg["paths"]["checkpoints_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    e2 = exp_cfg["experiments"]["exp2_vision_occlusion"]
    vision_models: List[str] = list(e2["vision_models"])
    levels: List[float] = [float(x) for x in e2["occlusion_levels"]]
    modes: List[str] = list(e2["occlusion_modes"])
    batch_size = int(cfg["training"]["batch_size"])

    rows: List[Dict[str, Any]] = []
    detailed: Dict[str, Any] = {}

    for arch in vision_models:
        ckpt_path = checkpoints_dir / f"{arch}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint {ckpt_path} not found. Run Experiment 1 (`python -m src.training.train`) first."
            )
        model = build_vision_model(
            arch,
            in_channels=int(cfg["vision_preprocessing"]["in_channels"]),
            num_classes=int(cfg["dataset"]["num_classes"]),
            pretrained=False,
        ).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        detailed[arch] = {}
        for mode in modes:
            detailed[arch][mode] = {}
            for sev in levels:
                ds = MultimodalGestureDataset(
                    cache_dir,
                    split="test",
                    modality="vision",
                    occlusion_severity=sev,
                    occlusion_mode=mode,
                    occlusion_fill=cfg["occlusion"]["fill_mode"],
                    seed=seed,
                )
                loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
                m = evaluate_model(
                    model, loader, modality="vision", device=device, class_names=gestures, benchmark_latency=False
                )
                detailed[arch][mode][f"{sev:.2f}"] = {
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "macro_precision": m["macro_precision"],
                    "macro_recall": m["macro_recall"],
                }
                rows.append(
                    {
                        "model": arch,
                        "occlusion_mode": mode,
                        "occlusion_severity": sev,
                        "test_accuracy": m["accuracy"],
                        "test_macro_f1": m["macro_f1"],
                    }
                )
                print(
                    f"  [EXP2] {arch:16s} | mode={mode:12s} | occ={int(sev*100):3d}% | "
                    f"Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f}"
                )

    df = pd.DataFrame(rows)
    df.to_csv(metrics_dir / "exp2_vision_occlusion.csv", index=False)
    with (metrics_dir / "exp2_vision_occlusion.json").open("w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2)

    # Plot 1: Vision models under random_rect occlusion
    series_acc: Dict[str, List[float]] = {}
    series_f1: Dict[str, List[float]] = {}
    for arch in vision_models:
        sub = df[(df["model"] == arch) & (df["occlusion_mode"] == "random_rect")].sort_values("occlusion_severity")
        series_acc[f"{arch} (random_rect)"] = sub["test_accuracy"].tolist()
        series_f1[f"{arch} (random_rect)"] = sub["test_macro_f1"].tolist()

    plot_occlusion_robustness(
        levels=levels,
        series=series_acc,
        ylabel="Test Accuracy",
        title="Experiment 2: Vision-Only Accuracy Under Progressive Visual Occlusion",
        save_path=figures_dir / "exp2_vision_occlusion_accuracy.png",
    )
    plot_occlusion_robustness(
        levels=levels,
        series=series_f1,
        ylabel="Test Macro-F1",
        title="Experiment 2: Vision-Only Macro-F1 Under Progressive Visual Occlusion",
        save_path=figures_dir / "exp2_vision_occlusion_f1.png",
    )

    # Plot 2: Occlusion mode comparison for best vision model (vision_cnn)
    mode_series: Dict[str, List[float]] = {}
    for mode in modes:
        sub = df[(df["model"] == vision_models[0]) & (df["occlusion_mode"] == mode)].sort_values("occlusion_severity")
        mode_series[mode] = sub["test_macro_f1"].tolist()
    plot_occlusion_robustness(
        levels=levels,
        series=mode_series,
        ylabel="Test Macro-F1",
        title=f"Experiment 2: {vision_models[0]} Across Occlusion Patterns",
        save_path=figures_dir / "exp2_occlusion_modes_comparison.png",
    )

    print("\n=== Experiment 2 Summary (random_rect) ===")
    print(df[df["occlusion_mode"] == "random_rect"].to_string(index=False))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 2: Vision-only occlusion robustness.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--experiments", type=str, default="configs/experiments.yaml")
    args = parser.parse_args()
    run_exp2_vision_occlusion(load_config(args.config), load_experiments_config(args.experiments))


if __name__ == "__main__":
    main()
