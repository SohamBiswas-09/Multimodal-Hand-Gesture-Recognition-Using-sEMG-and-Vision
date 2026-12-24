"""CLI script to train and evaluate individual sEMG and Vision models (Experiment 1)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader

from src.data.dataset import MultimodalGestureDataset, build_synchronized_dataset_cache
from src.data.preprocessing import extract_td_features_batch
from src.models.semg_model import build_semg_model
from src.models.vision_model import build_vision_model
from src.training.evaluate import evaluate_model
from src.training.trainer import Trainer
from src.utils.config import load_config, resolve_path
from src.utils.metrics import compute_classification_metrics
from src.utils.seed import resolve_device, set_seed
from src.visualization.plots import (
    plot_confusion_matrix,
    plot_learning_curves,
    plot_modality_comparison,
)


def train_and_evaluate_td_baselines(
    cache_dir: Path,
    cfg: Dict[str, Any],
    figures_dir: Path,
) -> Dict[str, Any]:
    """Train Scikit-Learn Random Forest and RBF-SVM baselines on Hudgins TD sEMG features."""
    gestures: List[str] = list(cfg["dataset"]["gestures"])
    zc_thr = float(cfg["semg_preprocessing"]["zc_threshold"])
    ssc_thr = float(cfg["semg_preprocessing"]["ssc_threshold"])
    seed = int(cfg["project"]["seed"])

    tr_npz = np.load(cache_dir / "train.npz")
    te_npz = np.load(cache_dir / "test.npz")

    X_train = extract_td_features_batch(tr_npz["semg"], zc_threshold=zc_thr, ssc_threshold=ssc_thr)
    y_train = tr_npz["labels"]
    X_test = extract_td_features_batch(te_npz["semg"], zc_threshold=zc_thr, ssc_threshold=ssc_thr)
    y_test = te_npz["labels"]
    s_test = te_npz["subjects"]

    models = {
        "semg_td_rf": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
        "semg_td_svm": Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="rbf", C=5.0, probability=True, random_state=seed))]),
    }

    results: Dict[str, Any] = {}
    for name, clf in models.items():
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t0

        t_inf0 = time.perf_counter()
        y_pred = clf.predict(X_test)
        inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(len(X_test), 1)

        m = compute_classification_metrics(y_test, y_pred, class_names=gestures)
        m["train_time_sec"] = float(fit_sec)
        m["latency_ms"] = {"mean_ms": float(inf_ms)}
        m["modality"] = "semg"
        per_subj: Dict[str, Dict[str, float]] = {}
        for subj in sorted(set(int(s) for s in s_test.tolist())):
            mask = s_test == subj
            sm = compute_classification_metrics(y_test[mask], y_pred[mask], class_names=gestures)
            per_subj[f"subject_{subj:02d}"] = {
                "accuracy": sm["accuracy"],
                "macro_f1": sm["macro_f1"],
                "num_samples": sm["num_samples"],
            }
        m["per_subject"] = per_subj
        results[name] = m

        plot_confusion_matrix(
            m["confusion_matrix"],
            gestures,
            title=f"{name} (Test Acc={m['accuracy']:.3f}, F1={m['macro_f1']:.3f})",
            save_path=figures_dir / f"cm_{name}.png",
        )
        print(f"[DONE] {name:16s} | Test Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | {fit_sec:.1f}s")

    return results


def train_and_evaluate_unimodal_nn(
    arch: str,
    modality: str,
    cache_dir: Path,
    cfg: Dict[str, Any],
    checkpoints_dir: Path,
    figures_dir: Path,
    logs_dir: Path,
) -> Dict[str, Any]:
    """Train and evaluate a PyTorch sEMG-only or Vision-only model."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = resolve_device(cfg["project"]["device"])
    gestures: List[str] = list(cfg["dataset"]["gestures"])
    tr_cfg = cfg["training"]

    train_ds = MultimodalGestureDataset(
        cache_dir,
        split="train",
        modality=modality,
        augment_vision=(modality == "vision" and bool(cfg["vision_preprocessing"]["augment_train"])),
        augment_semg=(modality == "semg"),
        seed=seed,
    )
    val_ds = MultimodalGestureDataset(cache_dir, split="val", modality=modality, seed=seed)
    test_ds = MultimodalGestureDataset(cache_dir, split="test", modality=modality, seed=seed)

    train_loader = DataLoader(train_ds, batch_size=int(tr_cfg["batch_size"]), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=int(tr_cfg["batch_size"]), shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=int(tr_cfg["batch_size"]), shuffle=False, num_workers=0)

    if modality == "semg":
        model = build_semg_model(
            arch,
            in_channels=int(cfg["dataset"]["semg_channels"]),
            num_classes=int(cfg["dataset"]["num_classes"]),
        )
    else:
        model = build_vision_model(
            arch,
            in_channels=int(cfg["vision_preprocessing"]["in_channels"]),
            num_classes=int(cfg["dataset"]["num_classes"]),
            pretrained=False,
        )

    print(f"\n[TRAIN] {arch} ({modality}) on {device} ...")
    t0 = time.perf_counter()
    trainer = Trainer(
        model=model,
        modality=modality,
        device=device,
        learning_rate=float(tr_cfg["learning_rate"]),
        weight_decay=float(tr_cfg["weight_decay"]),
        epochs=int(tr_cfg["epochs"]),
        patience=int(tr_cfg["early_stopping_patience"]),
        class_names=gestures,
    )
    ckpt_path = checkpoints_dir / f"{arch}.pt"
    hist_path = logs_dir / f"history_{arch}.json"
    tr_res = trainer.fit(train_loader, val_loader, checkpoint_path=ckpt_path, history_path=hist_path)
    train_sec = time.perf_counter() - t0

    test_metrics = evaluate_model(
        trainer.model, test_loader, modality=modality, device=device, class_names=gestures
    )
    test_metrics["modality"] = modality
    test_metrics["best_epoch"] = tr_res.best_epoch
    test_metrics["best_val_acc"] = tr_res.best_val_acc
    test_metrics["best_val_f1"] = tr_res.best_val_f1
    test_metrics["train_time_sec"] = float(train_sec)
    test_metrics["checkpoint_path"] = str(ckpt_path)

    plot_learning_curves(tr_res.history, title=arch, save_path=figures_dir / f"curves_{arch}.png")
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        gestures,
        title=f"{arch} (Test Acc={test_metrics['accuracy']:.3f}, F1={test_metrics['macro_f1']:.3f})",
        save_path=figures_dir / f"cm_{arch}.png",
    )

    print(
        f"[DONE] {arch:16s} | BestValF1={tr_res.best_val_f1:.4f} (ep {tr_res.best_epoch}) | "
        f"Test Acc={test_metrics['accuracy']:.4f} | Macro-F1={test_metrics['macro_f1']:.4f} | "
        f"Params={test_metrics['params']['total_params']:,} | {train_sec:.1f}s"
    )
    return test_metrics


def run_exp1_individual_modalities(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Execute Experiment 1: train and evaluate all individual sEMG and Vision models."""
    cache_dir = build_synchronized_dataset_cache(cfg, force_rebuild=False)
    checkpoints_dir = resolve_path(cfg["paths"]["checkpoints_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    logs_dir = resolve_path(cfg["paths"]["logs_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    all_results: Dict[str, Any] = {}
    all_results.update(train_and_evaluate_td_baselines(cache_dir, cfg, figures_dir))

    for arch in ("semg_1dcnn", "semg_cnn_lstm"):
        all_results[arch] = train_and_evaluate_unimodal_nn(
            arch, "semg", cache_dir, cfg, checkpoints_dir, figures_dir, logs_dir
        )
    for arch in ("vision_cnn", "vision_resnet18"):
        all_results[arch] = train_and_evaluate_unimodal_nn(
            arch, "vision", cache_dir, cfg, checkpoints_dir, figures_dir, logs_dir
        )

    # Save JSON and summary CSV
    with (metrics_dir / "exp1_individual_modalities.json").open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    rows = []
    for name, m in all_results.items():
        rows.append(
            {
                "model": name,
                "modality": m["modality"],
                "test_accuracy": m["accuracy"],
                "test_macro_precision": m["macro_precision"],
                "test_macro_recall": m["macro_recall"],
                "test_macro_f1": m["macro_f1"],
                "total_params": m.get("params", {}).get("total_params", 0),
                "latency_mean_ms": m.get("latency_ms", {}).get("mean_ms", 0.0),
                "train_time_sec": m.get("train_time_sec", 0.0),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(metrics_dir / "exp1_individual_modalities.csv", index=False)

    plot_modality_comparison(
        model_names=df["model"].tolist(),
        accuracies=df["test_accuracy"].tolist(),
        macro_f1s=df["test_macro_f1"].tolist(),
        title="Experiment 1: Individual Modality Performance (Subject-Independent Test Set)",
        save_path=figures_dir / "exp1_individual_comparison.png",
    )
    print("\n=== Experiment 1 Summary ===")
    print(df.to_string(index=False))
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train individual sEMG and Vision models (Experiment 1).")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_exp1_individual_modalities(cfg)


if __name__ == "__main__":
    main()
