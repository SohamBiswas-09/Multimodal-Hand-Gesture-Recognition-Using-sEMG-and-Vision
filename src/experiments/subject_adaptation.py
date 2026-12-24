"""Experiment 6: Subject-Adaptive sEMG Calibration (Zero-Shot vs. AdaBN vs. Session-1 Few-Shot).

Protocol (strict zero-leakage within each held-out test subject S18-S21):
    - Calibration split: Session 1 ONLY of the target test subject (unseen during pretraining).
    - Evaluation split: Sessions 2 & 3 ONLY of the target test subject (zero session/trial overlap).

Compares on held-out Sessions 2 & 3:
    1. Zero-Shot Cross-Subject (pretrained on S01-14, no target adaptation).
    2. Unsupervised AdaBN (re-estimates BatchNorm running stats on unlabeled Session 1 sEMG).
    3. Supervised Session-1 Calibration (fine-tunes sEMG encoder + head on Session 1 only).
    4. Multimodal Gated Fusion (1D-CNN + VisionCNN, Occ-Aug) Zero-Shot vs. Session-1 Calibrated
       across 0% -> 100% visual occlusion.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.data.dataset import MultimodalGestureDataset, build_synchronized_dataset_cache
from src.models.fusion_model import build_fusion_model
from src.models.semg_model import build_semg_model
from src.utils.config import load_config, resolve_path
from src.utils.metrics import compute_classification_metrics
from src.utils.seed import resolve_device, set_seed
from src.visualization.plots import plot_occlusion_robustness


def _get_subject_session_indices(
    test_meta: List[Dict[str, Any]],
    subject_id: int,
    sessions: Tuple[int, ...],
) -> List[int]:
    sess_set = set(sessions)
    return [
        i
        for i, m in enumerate(test_meta)
        if int(m["subject_id"]) == subject_id and int(m["session_id"]) in sess_set
    ]


@torch.no_grad()
def apply_adabn(model: nn.Module, calib_loader: DataLoader, modality: str, device: torch.device) -> nn.Module:
    """Unsupervised Adaptive Batch Normalization using unlabeled target-subject data."""
    adapted = copy.deepcopy(model).to(device)
    adapted.eval()
    # Reset and update only BatchNorm layers
    for m in adapted.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.reset_running_stats()
            m.train()

    for _ in range(3):
        for batch in calib_loader:
            if modality == "semg":
                _ = adapted(batch["semg"].to(device))
            else:
                _ = adapted(batch["semg"].to(device), batch["vision"].to(device))
    adapted.eval()
    return adapted


def calibrate_on_session1(
    model: nn.Module,
    calib_loader: DataLoader,
    modality: str,
    device: torch.device,
    epochs: int = 18,
    lr: float = 5e-4,
) -> nn.Module:
    """Fine-tune a copy of the pretrained model on Session 1 of a single target subject."""
    adapted = copy.deepcopy(model).to(device)
    adapted.train()
    opt = torch.optim.AdamW(adapted.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for batch in calib_loader:
            opt.zero_grad()
            labels = batch["label"].to(device)
            if modality == "semg":
                logits = adapted(batch["semg"].to(device))
            else:
                logits = adapted(batch["semg"].to(device), batch["vision"].to(device))
            loss = crit(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapted.parameters(), max_norm=2.0)
            opt.step()
    adapted.eval()
    return adapted


@torch.no_grad()
def predict_subset(
    model: nn.Module,
    loader: DataLoader,
    modality: str,
    device: torch.device,
) -> Tuple[List[int], List[int]]:
    model.eval()
    preds: List[int] = []
    labels: List[int] = []
    for batch in loader:
        if modality == "semg":
            logits = model(batch["semg"].to(device))
        else:
            logits = model(batch["semg"].to(device), batch["vision"].to(device))
        preds.extend(logits.argmax(dim=1).cpu().tolist())
        labels.extend(batch["label"].tolist())
    return labels, preds


def run_exp6_subject_adaptation(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run Experiment 6: Subject-Adaptive sEMG & Multimodal Occlusion Calibration."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = resolve_device(cfg["project"]["device"])
    gestures: List[str] = list(cfg["dataset"]["gestures"])

    cache_dir = build_synchronized_dataset_cache(cfg, force_rebuild=False)
    checkpoints_dir = resolve_path(cfg["paths"]["checkpoints_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    with (cache_dir / "metadata.json").open("r", encoding="utf-8") as f:
        test_meta = json.load(f)["samples"]["test"]

    test_subjects = sorted(set(int(m["subject_id"]) for m in test_meta))
    print(f"[EXP6] Running subject-adaptive calibration on held-out test subjects: {test_subjects}")

    # Load pretrained sEMG-only (1D-CNN and CNN-LSTM) and Gated Fusion (1D-CNN + VisionCNN, Occ-Aug)
    semg_base = build_semg_model("semg_cnn_lstm", 8, 5).to(device)
    semg_base.load_state_dict(
        torch.load(checkpoints_dir / "semg_cnn_lstm.pt", map_location=device, weights_only=True)["model_state_dict"]
    )
    semg_base.eval()

    fusion_ckpt = checkpoints_dir / "ablation_1dcnn_viscnn_gated.pt"
    if not fusion_ckpt.exists():
        fusion_ckpt = checkpoints_dir / "gated_fusion_occ_aug.pt"
        f_semg_arch = "semg_cnn_lstm"
    else:
        f_semg_arch = "semg_1dcnn"

    fusion_base = build_fusion_model("gated_fusion", f_semg_arch, "vision_cnn", 8, 1, 5).to(device)
    fusion_base.load_state_dict(
        torch.load(fusion_ckpt, map_location=device, weights_only=True)["model_state_dict"]
    )
    fusion_base.eval()

    # --- Part A: sEMG-Only Subject Adaptation (Sessions 2 & 3 held out) ---
    ds_semg_all = MultimodalGestureDataset(cache_dir, split="test", modality="semg", seed=seed)
    semg_rows: List[Dict[str, Any]] = []

    agg_semg: Dict[str, Tuple[List[int], List[int]]] = {
        "Zero-Shot (No Adaptation)": ([], []),
        "Unsupervised AdaBN (Session 1)": ([], []),
        "Supervised Calibration (Session 1)": ([], []),
    }

    for subj in test_subjects:
        set_seed(seed + subj)
        cal_idx = _get_subject_session_indices(test_meta, subj, (1,))
        eval_idx = _get_subject_session_indices(test_meta, subj, (2, 3))

        cal_loader = DataLoader(Subset(ds_semg_all, cal_idx), batch_size=32, shuffle=True)
        eval_loader = DataLoader(Subset(ds_semg_all, eval_idx), batch_size=64, shuffle=False)

        variants = {
            "Zero-Shot (No Adaptation)": semg_base,
            "Unsupervised AdaBN (Session 1)": apply_adabn(semg_base, cal_loader, "semg", device),
            "Supervised Calibration (Session 1)": calibrate_on_session1(
                semg_base, cal_loader, "semg", device, epochs=20, lr=8e-4
            ),
        }

        for vname, mdl in variants.items():
            y_true, y_pred = predict_subset(mdl, eval_loader, "semg", device)
            agg_semg[vname][0].extend(y_true)
            agg_semg[vname][1].extend(y_pred)
            m = compute_classification_metrics(y_true, y_pred, gestures)
            semg_rows.append(
                {
                    "subject": f"S{subj:02d}",
                    "method": vname,
                    "eval_samples": len(y_true),
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                }
            )

    for vname, (yt, yp) in agg_semg.items():
        m = compute_classification_metrics(yt, yp, gestures)
        semg_rows.append(
            {
                "subject": "OVERALL (S18-S21)",
                "method": vname,
                "eval_samples": len(yt),
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
            }
        )

    df_semg = pd.DataFrame(semg_rows)
    df_semg.to_csv(metrics_dir / "exp6_subject_adaptation_semg.csv", index=False)

    # --- Part B: Multimodal Gated Fusion Subject Calibration Across Occlusion (0% -> 100%) ---
    levels = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ds_mm_cal_base = MultimodalGestureDataset(
        cache_dir,
        split="test",
        modality="multimodal",
        random_occlusion_range=(0.0, 1.0),
        occlusion_prob=0.55,
        seed=seed,
    )

    # Pre-calibrate one adapted fusion model per test subject strictly on Session 1
    adapted_fusion_by_subj: Dict[int, nn.Module] = {}
    for subj in test_subjects:
        set_seed(seed + 100 + subj)
        cal_idx = _get_subject_session_indices(test_meta, subj, (1,))
        cal_loader = DataLoader(Subset(ds_mm_cal_base, cal_idx), batch_size=32, shuffle=True)
        adapted_fusion_by_subj[subj] = calibrate_on_session1(
            fusion_base, cal_loader, "multimodal", device, epochs=18, lr=5e-4
        )

    mm_rows: List[Dict[str, Any]] = []
    for sev in levels:
        ds_eval_occ = MultimodalGestureDataset(
            cache_dir,
            split="test",
            modality="multimodal",
            occlusion_severity=sev,
            occlusion_mode=cfg["occlusion"]["default_mode"],
            occlusion_fill=cfg["occlusion"]["fill_mode"],
            seed=seed,
        )
        zs_true, zs_pred = [], []
        cal_true, cal_pred = [], []

        for subj in test_subjects:
            eval_idx = _get_subject_session_indices(test_meta, subj, (2, 3))
            eval_loader = DataLoader(Subset(ds_eval_occ, eval_idx), batch_size=64, shuffle=False)

            yt, yp = predict_subset(fusion_base, eval_loader, "multimodal", device)
            zs_true.extend(yt)
            zs_pred.extend(yp)

            yt2, yp2 = predict_subset(adapted_fusion_by_subj[subj], eval_loader, "multimodal", device)
            cal_true.extend(yt2)
            cal_pred.extend(yp2)

        m_zs = compute_classification_metrics(zs_true, zs_pred, gestures)
        m_cal = compute_classification_metrics(cal_true, cal_pred, gestures)
        mm_rows.append(
            {
                "model": "Gated Fusion (Zero-Shot)",
                "occlusion_severity": sev,
                "accuracy": m_zs["accuracy"],
                "macro_f1": m_zs["macro_f1"],
            }
        )
        mm_rows.append(
            {
                "model": "Gated Fusion (Session-1 Calibrated)",
                "occlusion_severity": sev,
                "accuracy": m_cal["accuracy"],
                "macro_f1": m_cal["macro_f1"],
            }
        )
        print(
            f"  [EXP6-MM] occ={int(sev*100):3d}% | Zero-Shot F1={m_zs['macro_f1']:.4f} -> "
            f"Calibrated F1={m_cal['macro_f1']:.4f} (delta={m_cal['macro_f1'] - m_zs['macro_f1']:+.4f})"
        )

    df_mm = pd.DataFrame(mm_rows)
    df_mm.to_csv(metrics_dir / "exp6_subject_adaptation_multimodal.csv", index=False)

    # Plot multimodal zero-shot vs calibrated under occlusion
    series = {}
    for label in ("Gated Fusion (Zero-Shot)", "Gated Fusion (Session-1 Calibrated)"):
        sub = df_mm[df_mm["model"] == label].sort_values("occlusion_severity")
        series[label] = sub["macro_f1"].tolist()

    # Add overall sEMG calibrated & zero-shot horizontal references
    semg_zs_f1 = float(
        df_semg[(df_semg["subject"] == "OVERALL (S18-S21)") & (df_semg["method"] == "Zero-Shot (No Adaptation)")]["macro_f1"].iloc[0]
    )
    semg_cal_f1 = float(
        df_semg[(df_semg["subject"] == "OVERALL (S18-S21)") & (df_semg["method"] == "Supervised Calibration (Session 1)")]["macro_f1"].iloc[0]
    )
    series["sEMG-Only (Zero-Shot)"] = [semg_zs_f1] * len(levels)
    series["sEMG-Only (Session-1 Calibrated)"] = [semg_cal_f1] * len(levels)

    plot_occlusion_robustness(
        levels=levels,
        series=series,
        ylabel="Test Macro-F1 (Held-Out Sessions 2 & 3)",
        title="Experiment 6: Effect of Session-1 Subject Calibration Under Visual Occlusion",
        save_path=figures_dir / "exp6_subject_adaptation.png",
    )

    print("\n=== Experiment 6A: sEMG-Only Subject Adaptation (Held-Out Sessions 2 & 3) ===")
    print(df_semg[df_semg["subject"] == "OVERALL (S18-S21)"].to_string(index=False))
    print("\n=== Experiment 6B: Multimodal Gated Fusion Zero-Shot vs Calibrated ===")
    print(df_mm.pivot(index="model", columns="occlusion_severity", values="macro_f1").to_string())
    return df_semg, df_mm


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 6: Subject-Adaptive sEMG & Multimodal Calibration.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()
    run_exp6_subject_adaptation(load_config(args.config))


if __name__ == "__main__":
    main()
