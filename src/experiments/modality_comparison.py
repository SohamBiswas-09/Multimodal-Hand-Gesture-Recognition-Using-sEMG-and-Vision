"""Experiments 3 & 4: Multimodal Fusion comparison (clean & under progressive visual occlusion)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader

from src.data.dataset import MultimodalGestureDataset, build_synchronized_dataset_cache
from src.models.fusion_model import DecisionFusionModel, GatedFusionModel, build_fusion_model
from src.models.semg_model import build_semg_model
from src.models.vision_model import build_vision_model
from src.training.evaluate import evaluate_model
from src.training.trainer import Trainer
from src.utils.config import load_config, load_experiments_config, resolve_path
from src.utils.seed import resolve_device, set_seed
from src.visualization.plots import (
    plot_confusion_matrix,
    plot_learning_curves,
    plot_modality_comparison,
    plot_occlusion_robustness,
)


def train_multimodal_model(
    name: str,
    fusion_type: str,
    semg_arch: str,
    vision_arch: str,
    cache_dir: Path,
    cfg: Dict[str, Any],
    checkpoints_dir: Path,
    figures_dir: Path,
    logs_dir: Path,
    random_occlusion_range: Optional[Tuple[float, float]] = None,
    init_from_unimodal: bool = True,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Train a FeatureFusionModel or GatedFusionModel on synchronized multimodal trials."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = resolve_device(cfg["project"]["device"])
    gestures: List[str] = list(cfg["dataset"]["gestures"])
    tr_cfg = cfg["training"]

    train_ds = MultimodalGestureDataset(
        cache_dir,
        split="train",
        modality="multimodal",
        random_occlusion_range=random_occlusion_range,
        occlusion_prob=0.55 if random_occlusion_range is not None else 1.0,
        occlusion_mode=cfg["occlusion"]["default_mode"],
        occlusion_fill=cfg["occlusion"]["fill_mode"],
        augment_vision=bool(cfg["vision_preprocessing"]["augment_train"]),
        augment_semg=True,
        seed=seed,
    )
    # When occlusion-augmented, validate on equal mix of clean (0%) + occluded (60%) val sets
    if random_occlusion_range is not None:
        val_clean = MultimodalGestureDataset(cache_dir, split="val", modality="multimodal", occlusion_severity=0.0, seed=seed)
        val_occ = MultimodalGestureDataset(
            cache_dir,
            split="val",
            modality="multimodal",
            occlusion_severity=0.6,
            occlusion_mode=cfg["occlusion"]["default_mode"],
            occlusion_fill=cfg["occlusion"]["fill_mode"],
            seed=seed,
        )
        val_ds = ConcatDataset([val_clean, val_occ])
    else:
        val_ds = MultimodalGestureDataset(cache_dir, split="val", modality="multimodal", occlusion_severity=0.0, seed=seed)
    test_ds = MultimodalGestureDataset(cache_dir, split="test", modality="multimodal", seed=seed)

    bs = int(tr_cfg["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=0)

    semg_ckpt = str(checkpoints_dir / f"{semg_arch}.pt") if init_from_unimodal else None
    vis_ckpt = str(checkpoints_dir / f"{vision_arch}.pt") if init_from_unimodal else None

    model = build_fusion_model(
        fusion_type=fusion_type,
        semg_arch=semg_arch,
        vision_arch=vision_arch,
        semg_channels=int(cfg["dataset"]["semg_channels"]),
        vision_channels=int(cfg["vision_preprocessing"]["in_channels"]),
        num_classes=int(cfg["dataset"]["num_classes"]),
        semg_ckpt=semg_ckpt,
        vision_ckpt=vis_ckpt,
        device=device,
    )

    print(f"\n[TRAIN] {name} ({fusion_type}, occ_aug={random_occlusion_range}) on {device} ...")
    t0 = time.perf_counter()
    trainer = Trainer(
        model=model,
        modality="multimodal",
        device=device,
        learning_rate=float(tr_cfg["learning_rate"]) * 0.5,
        weight_decay=float(tr_cfg["weight_decay"]),
        epochs=int(tr_cfg["epochs"]),
        patience=int(tr_cfg["early_stopping_patience"]),
        class_names=gestures,
    )
    ckpt_path = checkpoints_dir / f"{name}.pt"
    hist_path = logs_dir / f"history_{name}.json"
    tr_res = trainer.fit(train_loader, val_loader, checkpoint_path=ckpt_path, history_path=hist_path)
    train_sec = time.perf_counter() - t0

    clean_metrics = evaluate_model(
        trainer.model, test_loader, modality="multimodal", device=device, class_names=gestures
    )
    clean_metrics["best_epoch"] = tr_res.best_epoch
    clean_metrics["best_val_f1"] = tr_res.best_val_f1
    clean_metrics["train_time_sec"] = float(train_sec)
    clean_metrics["checkpoint_path"] = str(ckpt_path)

    plot_learning_curves(tr_res.history, title=name, save_path=figures_dir / f"curves_{name}.png")
    plot_confusion_matrix(
        clean_metrics["confusion_matrix"],
        gestures,
        title=f"{name} (Clean Test Acc={clean_metrics['accuracy']:.3f}, F1={clean_metrics['macro_f1']:.3f})",
        save_path=figures_dir / f"cm_{name}.png",
    )
    print(
        f"[DONE] {name:26s} | Clean Test Acc={clean_metrics['accuracy']:.4f} | "
        f"Macro-F1={clean_metrics['macro_f1']:.4f} | {train_sec:.1f}s"
    )
    return trainer.model, clean_metrics


@torch.no_grad()
def measure_mean_gate_weights(
    model: GatedFusionModel,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Compute average learned modality gate weights (w_semg, w_vision) on a loader."""
    model.eval()
    all_gates: List[np.ndarray] = []
    for batch in loader:
        _, gates = model.forward_with_gates(batch["semg"].to(device), batch["vision"].to(device))
        all_gates.append(gates.cpu().numpy())
    arr = np.concatenate(all_gates, axis=0)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean())


def run_exp3_and_exp4(
    cfg: Dict[str, Any],
    exp_cfg: Dict[str, Any],
    semg_arch: str = "semg_1dcnn",
    vision_arch: str = "vision_cnn",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run Experiment 3 (Clean Modality Comparison) and Experiment 4 (Multimodal Under Occlusion)."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = resolve_device(cfg["project"]["device"])
    gestures: List[str] = list(cfg["dataset"]["gestures"])

    cache_dir = build_synchronized_dataset_cache(cfg, force_rebuild=False)
    checkpoints_dir = resolve_path(cfg["paths"]["checkpoints_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    logs_dir = resolve_path(cfg["paths"]["logs_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    bs = int(cfg["training"]["batch_size"])

    # Load best unimodal models from Experiment 1
    semg_model = build_semg_model(
        semg_arch, in_channels=int(cfg["dataset"]["semg_channels"]), num_classes=int(cfg["dataset"]["num_classes"])
    ).to(device)
    semg_model.load_state_dict(
        torch.load(checkpoints_dir / f"{semg_arch}.pt", map_location=device, weights_only=True)["model_state_dict"]
    )
    semg_model.eval()

    vision_model = build_vision_model(
        vision_arch,
        in_channels=int(cfg["vision_preprocessing"]["in_channels"]),
        num_classes=int(cfg["dataset"]["num_classes"]),
        pretrained=False,
    ).to(device)
    vision_model.load_state_dict(
        torch.load(checkpoints_dir / f"{vision_arch}.pt", map_location=device, weights_only=True)["model_state_dict"]
    )
    vision_model.eval()

    # Decision-level fusion (tune alpha=0.5 standard + evaluate)
    decision_model = DecisionFusionModel(semg_model, vision_model, alpha=0.5).to(device)
    decision_model.eval()

    # Train Feature-Level Fusion (clean-trained)
    feat_clean_model, feat_clean_metrics = train_multimodal_model(
        name="feature_fusion_clean",
        fusion_type="feature_fusion",
        semg_arch=semg_arch,
        vision_arch=vision_arch,
        cache_dir=cache_dir,
        cfg=cfg,
        checkpoints_dir=checkpoints_dir,
        figures_dir=figures_dir,
        logs_dir=logs_dir,
        random_occlusion_range=None,
    )

    # Train Gated Fusion (clean-trained)
    gated_clean_model, gated_clean_metrics = train_multimodal_model(
        name="gated_fusion_clean",
        fusion_type="gated_fusion",
        semg_arch=semg_arch,
        vision_arch=vision_arch,
        cache_dir=cache_dir,
        cfg=cfg,
        checkpoints_dir=checkpoints_dir,
        figures_dir=figures_dir,
        logs_dir=logs_dir,
        random_occlusion_range=None,
    )

    # Train Occlusion-Augmented Gated Fusion (learns to shift weight to sEMG under visual occlusion)
    gated_occ_model, gated_occ_metrics = train_multimodal_model(
        name="gated_fusion_occ_aug",
        fusion_type="gated_fusion",
        semg_arch=semg_arch,
        vision_arch=vision_arch,
        cache_dir=cache_dir,
        cfg=cfg,
        checkpoints_dir=checkpoints_dir,
        figures_dir=figures_dir,
        logs_dir=logs_dir,
        random_occlusion_range=(0.0, 1.0),
    )

    # Also train Occlusion-Augmented Feature Fusion for fair comparison
    feat_occ_model, feat_occ_metrics = train_multimodal_model(
        name="feature_fusion_occ_aug",
        fusion_type="feature_fusion",
        semg_arch=semg_arch,
        vision_arch=vision_arch,
        cache_dir=cache_dir,
        cfg=cfg,
        checkpoints_dir=checkpoints_dir,
        figures_dir=figures_dir,
        logs_dir=logs_dir,
        random_occlusion_range=(0.0, 1.0),
    )

    # === Experiment 3: Clean Modality Comparison ===
    clean_test_ds = MultimodalGestureDataset(cache_dir, split="test", modality="multimodal", seed=seed)
    clean_loader = DataLoader(clean_test_ds, batch_size=bs, shuffle=False, num_workers=0)

    exp3_models = [
        (f"sEMG-only ({semg_arch})", semg_model, "semg"),
        (f"Vision-only ({vision_arch})", vision_model, "vision"),
        ("Decision Fusion (a=0.5)", decision_model, "multimodal"),
        ("Feature Fusion (Clean)", feat_clean_model, "multimodal"),
        ("Gated Fusion (Clean)", gated_clean_model, "multimodal"),
        ("Feature Fusion (Occ-Aug)", feat_occ_model, "multimodal"),
        ("Gated Fusion (Occ-Aug)", gated_occ_model, "multimodal"),
    ]

    exp3_rows: List[Dict[str, Any]] = []
    exp3_json: Dict[str, Any] = {}
    for label, mdl, mod in exp3_models:
        m = evaluate_model(mdl, clean_loader, modality=mod, device=device, class_names=gestures)
        exp3_json[label] = m
        exp3_rows.append(
            {
                "model": label,
                "modality": mod,
                "test_accuracy": m["accuracy"],
                "test_macro_f1": m["macro_f1"],
                "total_params": m["params"]["total_params"],
                "latency_mean_ms": m["latency_ms"]["mean_ms"],
            }
        )
    df_exp3 = pd.DataFrame(exp3_rows)
    df_exp3.to_csv(metrics_dir / "exp3_multimodal_fusion.csv", index=False)
    with (metrics_dir / "exp3_multimodal_fusion.json").open("w", encoding="utf-8") as f:
        json.dump(exp3_json, f, indent=2)

    plot_modality_comparison(
        model_names=df_exp3["model"].tolist(),
        accuracies=df_exp3["test_accuracy"].tolist(),
        macro_f1s=df_exp3["test_macro_f1"].tolist(),
        title="Experiment 3: Unimodal vs. Multimodal Fusion (Clean Test Set)",
        save_path=figures_dir / "exp3_multimodal_comparison.png",
    )

    # === Experiment 4: Multimodal Recognition Under Progressive Visual Occlusion ===
    e4 = exp_cfg["experiments"]["exp4_multimodal_under_occlusion"]
    levels: List[float] = [float(x) for x in e4["occlusion_levels"]]
    occ_mode: str = str(e4["occlusion_mode"])

    exp4_rows: List[Dict[str, Any]] = []
    gate_rows: List[Dict[str, Any]] = []

    for sev in levels:
        ds = MultimodalGestureDataset(
            cache_dir,
            split="test",
            modality="multimodal",
            occlusion_severity=sev,
            occlusion_mode=occ_mode,
            occlusion_fill=cfg["occlusion"]["fill_mode"],
            seed=seed,
        )
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)

        for label, mdl, mod in exp3_models:
            m = evaluate_model(
                mdl, loader, modality=mod, device=device, class_names=gestures, benchmark_latency=False
            )
            exp4_rows.append(
                {
                    "model": label,
                    "occlusion_severity": sev,
                    "test_accuracy": m["accuracy"],
                    "test_macro_f1": m["macro_f1"],
                }
            )

        # Record learned gate shifts for Gated Fusion (Occ-Aug)
        w_emg, w_vis = measure_mean_gate_weights(gated_occ_model, loader, device)
        gate_rows.append(
            {
                "occlusion_severity": sev,
                "mean_semg_gate": w_emg,
                "mean_vision_gate": w_vis,
            }
        )
        print(
            f"  [EXP4] occ={int(sev*100):3d}% | Gated(Occ-Aug) gates: w_sEMG={w_emg:.3f}, w_Vision={w_vis:.3f}"
        )

    df_exp4 = pd.DataFrame(exp4_rows)
    df_exp4.to_csv(metrics_dir / "exp4_multimodal_occlusion.csv", index=False)
    df_gates = pd.DataFrame(gate_rows)
    df_gates.to_csv(metrics_dir / "exp4_gate_weights.csv", index=False)

    # Plot Accuracy & Macro-F1 curves across occlusion severity
    acc_series: Dict[str, List[float]] = {}
    f1_series: Dict[str, List[float]] = {}
    for label, _, _ in exp3_models:
        sub = df_exp4[df_exp4["model"] == label].sort_values("occlusion_severity")
        acc_series[label] = sub["test_accuracy"].tolist()
        f1_series[label] = sub["test_macro_f1"].tolist()

    plot_occlusion_robustness(
        levels=levels,
        series=acc_series,
        ylabel="Test Accuracy",
        title="Experiment 4: Multimodal vs. Unimodal Accuracy Under Visual Occlusion",
        save_path=figures_dir / "exp4_multimodal_occlusion_accuracy.png",
    )
    plot_occlusion_robustness(
        levels=levels,
        series=f1_series,
        ylabel="Test Macro-F1",
        title="Experiment 4: Multimodal vs. Unimodal Macro-F1 Under Visual Occlusion",
        save_path=figures_dir / "exp4_multimodal_occlusion_f1.png",
    )

    # Plot learned gate weights vs. occlusion severity
    plot_occlusion_robustness(
        levels=levels,
        series={
            "sEMG Gate Weight (w_sEMG)": df_gates["mean_semg_gate"].tolist(),
            "Vision Gate Weight (w_Vision)": df_gates["mean_vision_gate"].tolist(),
        },
        ylabel="Mean Learned Modality Gate Weight",
        title="Experiment 4: Adaptive Modality Gating Under Visual Occlusion",
        save_path=figures_dir / "exp4_adaptive_gate_weights.png",
    )

    print("\n=== Experiment 3 Summary (Clean Test Set) ===")
    print(df_exp3.to_string(index=False))
    print("\n=== Experiment 4 Summary (Test Macro-F1 vs Occlusion) ===")
    pivot = df_exp4.pivot(index="model", columns="occlusion_severity", values="test_macro_f1")
    print(pivot.to_string())
    return df_exp3, df_exp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiments 3 & 4: Multimodal Fusion & Occlusion Robustness.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--experiments", type=str, default="configs/experiments.yaml")
    parser.add_argument("--semg-arch", type=str, default="semg_1dcnn")
    parser.add_argument("--vision-arch", type=str, default="vision_cnn")
    args = parser.parse_args()
    run_exp3_and_exp4(
        load_config(args.config),
        load_experiments_config(args.experiments),
        semg_arch=args.semg_arch,
        vision_arch=args.vision_arch,
    )


if __name__ == "__main__":
    main()
