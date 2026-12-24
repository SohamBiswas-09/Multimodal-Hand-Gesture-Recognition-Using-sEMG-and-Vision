"""Experiment 5: Comprehensive Ablation Study.

Investigates:
    1. Decision-level fusion weight alpha sweep (0.0 -> 1.0) at 0%, 40%, and 80% visual occlusion.
    2. Encoder backbone swaps (sEMG 1D-CNN vs CNN-LSTM; Vision CNN vs ResNet18) in fusion.
    3. Missing / unreliable modality stress tests (both clean, vision zeroed, sEMG zeroed, 70% occlusion).
    4. Subject-independent generalization breakdown across test subjects (S18-S21).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import MultimodalGestureDataset, build_synchronized_dataset_cache
from src.experiments.modality_comparison import train_multimodal_model
from src.models.fusion_model import DecisionFusionModel, build_fusion_model
from src.models.semg_model import build_semg_model
from src.models.vision_model import build_vision_model
from src.training.evaluate import evaluate_model
from src.utils.config import load_config, load_experiments_config, resolve_path
from src.utils.metrics import compute_classification_metrics
from src.utils.seed import resolve_device, set_seed
from src.visualization.plots import plot_occlusion_robustness


@torch.no_grad()
def evaluate_with_modality_drop(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: List[str],
    drop_mode: str,
) -> Dict[str, Any]:
    """Evaluate a multimodal model under clean or zeroed-modality stress conditions."""
    model.eval()
    preds_all: List[int] = []
    labels_all: List[int] = []

    for batch in loader:
        emg = batch["semg"].to(device)
        vis = batch["vision"].to(device)
        if drop_mode == "vision_zeroed":
            vis = torch.zeros_like(vis)
        elif drop_mode == "semg_zeroed":
            emg = torch.zeros_like(emg)

        logits = model(emg, vis)
        preds_all.extend(logits.argmax(dim=1).cpu().tolist())
        labels_all.extend(batch["label"].tolist())

    return compute_classification_metrics(labels_all, preds_all, class_names=class_names)


def run_exp5_ablation_study(
    cfg: Dict[str, Any],
    exp_cfg: Dict[str, Any],
) -> Dict[str, pd.DataFrame]:
    """Execute Experiment 5 ablations and save tables & plots."""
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

    e5 = exp_cfg["experiments"]["exp5_ablation_study"]
    alphas: List[float] = [float(a) for a in e5["alpha_sweep"]]

    # Load unimodal checkpoints (primary best sEMG encoder: semg_cnn_lstm, best Vision: vision_cnn)
    semg_best = build_semg_model("semg_cnn_lstm", 8, 5).to(device)
    semg_best.load_state_dict(
        torch.load(checkpoints_dir / "semg_cnn_lstm.pt", map_location=device, weights_only=True)["model_state_dict"]
    )
    semg_best.eval()

    vis_cnn = build_vision_model("vision_cnn", 1, 5, pretrained=False).to(device)
    vis_cnn.load_state_dict(
        torch.load(checkpoints_dir / "vision_cnn.pt", map_location=device, weights_only=True)["model_state_dict"]
    )
    vis_cnn.eval()

    # --- Ablation A: Decision-level alpha sweep across 0%, 40%, 80% occlusion ---
    print("\n[EXP5-A] Decision-level fusion alpha sweep...")
    alpha_rows: List[Dict[str, Any]] = []
    alpha_series: Dict[str, List[float]] = {}

    for occ in (0.0, 0.4, 0.8):
        ds = MultimodalGestureDataset(
            cache_dir, split="test", modality="multimodal", occlusion_severity=occ, seed=seed
        )
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
        f1_vals: List[float] = []
        for alpha in alphas:
            dfm = DecisionFusionModel(semg_best, vis_cnn, alpha=alpha).to(device)
            m = evaluate_model(dfm, loader, modality="multimodal", device=device, class_names=gestures, benchmark_latency=False)
            alpha_rows.append(
                {
                    "occlusion_severity": occ,
                    "vision_weight_alpha": alpha,
                    "test_accuracy": m["accuracy"],
                    "test_macro_f1": m["macro_f1"],
                }
            )
            f1_vals.append(m["macro_f1"])
        alpha_series[f"Occlusion {int(occ*100)}%"] = f1_vals

    df_alpha = pd.DataFrame(alpha_rows)
    df_alpha.to_csv(metrics_dir / "exp5_ablation_alpha_sweep.csv", index=False)

    # Plot alpha sweep
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    for label, vals in alpha_series.items():
        ax.plot(alphas, vals, marker="o", linewidth=2.2, label=label)
    ax.set_xlabel("Vision Weight α (0 = sEMG-only, 1 = Vision-only)")
    ax.set_ylabel("Test Macro-F1")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Experiment 5A: Decision Fusion Weight (α) Sensitivity Across Occlusion")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "exp5_alpha_sweep.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Ablation B: Encoder Backbone Comparison in Gated Fusion (Occ-Aug) ---
    print("\n[EXP5-B] Encoder backbone ablation (1D-CNN vs CNN-LSTM; VisionCNN vs ResNet18)...")
    encoder_combos = [
        ("semg_cnn_lstm", "vision_cnn", "gated_fusion_occ_aug"),
        ("semg_1dcnn", "vision_cnn", "ablation_1dcnn_viscnn_gated"),
        ("semg_cnn_lstm", "vision_resnet18", "ablation_cnnlstm_resnet18_gated"),
    ]

    enc_rows: List[Dict[str, Any]] = []
    loaded_models: Dict[str, torch.nn.Module] = {}

    for s_arch, v_arch, ckpt_name in encoder_combos:
        ckpt_path = checkpoints_dir / f"{ckpt_name}.pt"
        if ckpt_path.exists():
            mdl = build_fusion_model(
                "gated_fusion", semg_arch=s_arch, vision_arch=v_arch, semg_channels=8, vision_channels=1, num_classes=5
            ).to(device)
            mdl.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True)["model_state_dict"])
            mdl.eval()
        else:
            mdl, _ = train_multimodal_model(
                name=ckpt_name,
                fusion_type="gated_fusion",
                semg_arch=s_arch,
                vision_arch=v_arch,
                cache_dir=cache_dir,
                cfg=cfg,
                checkpoints_dir=checkpoints_dir,
                figures_dir=figures_dir,
                logs_dir=logs_dir,
                random_occlusion_range=(0.0, 1.0),
            )
        loaded_models[ckpt_name] = mdl

        for occ in (0.0, 0.4, 0.8, 1.0):
            ds = MultimodalGestureDataset(
                cache_dir, split="test", modality="multimodal", occlusion_severity=occ, seed=seed
            )
            loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
            m = evaluate_model(mdl, loader, modality="multimodal", device=device, class_names=gestures, benchmark_latency=False)
            enc_rows.append(
                {
                    "variant": ckpt_name,
                    "semg_encoder": s_arch,
                    "vision_encoder": v_arch,
                    "occlusion_severity": occ,
                    "test_accuracy": m["accuracy"],
                    "test_macro_f1": m["macro_f1"],
                }
            )

    df_enc = pd.DataFrame(enc_rows)
    df_enc.to_csv(metrics_dir / "exp5_ablation_encoders.csv", index=False)

    # --- Ablation C: Missing / Unreliable Modality Stress Test ---
    print("\n[EXP5-C] Missing / zeroed modality stress test...")
    stress_models: Dict[str, torch.nn.Module] = {
        "Decision Fusion (a=0.5)": DecisionFusionModel(semg_best, vis_cnn, alpha=0.5).to(device),
    }
    for label, ckpt_name, ftype in [
        ("Feature Fusion (Clean)", "feature_fusion_clean", "feature_fusion"),
        ("Feature Fusion (Occ-Aug)", "feature_fusion_occ_aug", "feature_fusion"),
        ("Gated Fusion (Clean)", "gated_fusion_clean", "gated_fusion"),
        ("Gated Fusion (Occ-Aug)", "gated_fusion_occ_aug", "gated_fusion"),
    ]:
        mdl = build_fusion_model(ftype, "semg_cnn_lstm", "vision_cnn", 8, 1, 5).to(device)
        mdl.load_state_dict(
            torch.load(checkpoints_dir / f"{ckpt_name}.pt", map_location=device, weights_only=True)["model_state_dict"]
        )
        mdl.eval()
        stress_models[label] = mdl

    clean_loader = DataLoader(
        MultimodalGestureDataset(cache_dir, split="test", modality="multimodal", occlusion_severity=0.0, seed=seed),
        batch_size=bs,
        shuffle=False,
    )
    occ70_loader = DataLoader(
        MultimodalGestureDataset(cache_dir, split="test", modality="multimodal", occlusion_severity=0.7, seed=seed),
        batch_size=bs,
        shuffle=False,
    )

    stress_rows: List[Dict[str, Any]] = []
    for name, mdl in stress_models.items():
        for cond, ldr, dmode in [
            ("both_clean", clean_loader, "none"),
            ("vision_occluded_70", occ70_loader, "none"),
            ("vision_zeroed", clean_loader, "vision_zeroed"),
            ("semg_zeroed", clean_loader, "semg_zeroed"),
        ]:
            m = evaluate_with_modality_drop(mdl, ldr, device, gestures, drop_mode=dmode)
            stress_rows.append(
                {
                    "model": name,
                    "condition": cond,
                    "test_accuracy": m["accuracy"],
                    "test_macro_f1": m["macro_f1"],
                }
            )

    df_stress = pd.DataFrame(stress_rows)
    df_stress.to_csv(metrics_dir / "exp5_ablation_modality_drop.csv", index=False)

    print("\n=== Experiment 5B: Encoder Backbone Ablation (Macro-F1) ===")
    print(df_enc.pivot(index="variant", columns="occlusion_severity", values="test_macro_f1").to_string())
    print("\n=== Experiment 5C: Missing / Degraded Modality Stress Test (Macro-F1) ===")
    print(df_stress.pivot(index="model", columns="condition", values="test_macro_f1").to_string())

    return {"alpha_sweep": df_alpha, "encoders": df_enc, "modality_drop": df_stress}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 5: Ablation study.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--experiments", type=str, default="configs/experiments.yaml")
    args = parser.parse_args()
    run_exp5_ablation_study(load_config(args.config), load_experiments_config(args.experiments))


if __name__ == "__main__":
    main()
