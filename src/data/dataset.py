"""Synchronized Multimodal (sEMG + Vision) Dataset builder and PyTorch Datasets.

Guarantees:
    1. Strict 1-to-1 trial synchronization via TrialKey (subject, session, gesture, trial_idx).
    2. Strict subject-independent train/val/test splitting (zero subject or window leakage).
    3. Training-only sEMG ChannelStandardScaler fitting.
    4. Reproducible visual occlusion injection while keeping clean images intact.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.occlusion import FillMode, OcclusionMode, apply_visual_occlusion
from src.data.preprocessing import (
    ChannelStandardScaler,
    SEMGFilterConfig,
    segment_signal_windows,
    validate_subject_splits,
)
from src.data.semg_loader import TrialKey, load_all_ceolini_semg_trials
from src.data.vision_loader import index_ceolini_aps_frames, load_aps_image, select_aligned_frame_path
from src.utils.config import load_config, resolve_path


@dataclass
class PairedSampleMeta:
    """Metadata for a single synchronized (sEMG window, aligned APS frame) sample."""

    sample_id: str
    trial_key: str
    subject_id: int
    session_id: int
    gesture: str
    label: int
    trial_idx: int
    window_idx: int
    relative_pos: float
    image_path: str
    split: str


def build_synchronized_dataset_cache(
    config: Dict[str, Any] | None = None,
    force_rebuild: bool = False,
) -> Path:
    """Build and cache subject-split synchronized sEMG windows + aligned APS frame paths.

    Saves to `data/processed/ceolini2020_cache/`:
        - `train.npz`, `val.npz`, `test.npz` (semg_windows: (N, T, C), labels: (N,), subjects: (N,))
        - `metadata.json` (per-split PairedSampleMeta list, alignment stats, class mapping)
        - `semg_scaler.json` (ChannelStandardScaler fit STRICTLY on train split)
    """
    cfg = config or load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    cache_dir = resolve_path(cfg["paths"]["processed_data_dir"]) / "ceolini2020_cache"
    meta_path = cache_dir / "metadata.json"

    if meta_path.exists() and not force_rebuild:
        return cache_dir

    cache_dir.mkdir(parents=True, exist_ok=True)
    gestures: List[str] = list(cfg["dataset"]["gestures"])
    gesture_to_idx = {g: i for i, g in enumerate(gestures)}

    s_train, s_val, s_test = validate_subject_splits(
        cfg["dataset"]["splits"]["train_subjects"],
        cfg["dataset"]["splits"]["val_subjects"],
        cfg["dataset"]["splits"]["test_subjects"],
    )

    prep_cfg = cfg["semg_preprocessing"]
    filter_cfg = SEMGFilterConfig(
        fs_hz=float(cfg["dataset"]["semg_fs_hz"]),
        bandpass_low_hz=float(prep_cfg["bandpass_low_hz"]),
        bandpass_high_hz=float(prep_cfg["bandpass_high_hz"]),
        bandpass_order=int(prep_cfg["bandpass_order"]),
        notch_freq_hz=float(prep_cfg["notch_freq_hz"]),
        notch_q=float(prep_cfg["notch_q"]),
    )
    win_size = int(prep_cfg["window_size_samples"])
    stride = int(prep_cfg["window_stride_samples"])
    image_size = int(cfg["vision_preprocessing"]["image_size"])

    semg_trials = load_all_ceolini_semg_trials(raw_dir, valid_gestures=gestures, filter_cfg=filter_cfg)
    aps_index = index_ceolini_aps_frames(raw_dir, valid_gestures=gestures)

    common_keys = sorted(
        set(semg_trials.keys()) & set(aps_index.keys()),
        key=lambda k: (k.subject_id, k.session_id, k.gesture, k.trial_idx),
    )
    if not common_keys:
        raise RuntimeError("No synchronized (sEMG, APS) trials found! Check raw dataset directory.")

    # Fit ChannelStandardScaler STRICTLY on training subjects' filtered sEMG trials
    train_raw_signals = [
        semg_trials[k].signal for k in common_keys if k.subject_id in s_train
    ]
    scaler = ChannelStandardScaler().fit(train_raw_signals)

    split_buckets: Dict[str, Dict[str, List]] = {
        sp: {"semg": [], "images": [], "labels": [], "subjects": [], "meta": []}
        for sp in ("train", "val", "test")
    }

    for key in common_keys:
        if key.subject_id in s_train:
            split = "train"
        elif key.subject_id in s_val:
            split = "val"
        elif key.subject_id in s_test:
            split = "test"
        else:
            continue

        trial = semg_trials[key]
        norm_sig = scaler.transform(trial.signal)
        windows = segment_signal_windows(norm_sig, window_size=win_size, stride=stride, pad_if_short=True)
        frame_paths = aps_index[key]
        n_wins = len(windows)

        for w_idx in range(n_wins):
            # Center of window as fraction of trial duration
            if len(norm_sig) <= win_size:
                rel_pos = 0.5
            else:
                center = w_idx * stride + 0.5 * win_size
                rel_pos = float(np.clip(center / len(norm_sig), 0.0, 1.0))

            frame_path = select_aligned_frame_path(frame_paths, rel_pos)
            img = load_aps_image(frame_path, image_size=image_size, grayscale=True)
            label = gesture_to_idx[key.gesture]

            sample_id = f"{key.as_str()}_w{w_idx:02d}"
            meta = PairedSampleMeta(
                sample_id=sample_id,
                trial_key=key.as_str(),
                subject_id=key.subject_id,
                session_id=key.session_id,
                gesture=key.gesture,
                label=label,
                trial_idx=key.trial_idx,
                window_idx=w_idx,
                relative_pos=rel_pos,
                image_path=str(frame_path),
                split=split,
            )
            bucket = split_buckets[split]
            bucket["semg"].append(windows[w_idx])
            bucket["images"].append(img)
            bucket["labels"].append(label)
            bucket["subjects"].append(key.subject_id)
            bucket["meta"].append(asdict(meta))

    summary: Dict[str, Any] = {
        "dataset": cfg["dataset"]["name"],
        "gestures": gestures,
        "gesture_to_idx": gesture_to_idx,
        "total_semg_trials": len(semg_trials),
        "total_aps_trials": len(aps_index),
        "synchronized_trials": len(common_keys),
        "dropped_semg_only_trials": len(set(semg_trials.keys()) - set(aps_index.keys())),
        "dropped_aps_only_trials": len(set(aps_index.keys()) - set(semg_trials.keys())),
        "splits": {},
        "samples": {},
    }

    for sp in ("train", "val", "test"):
        bucket = split_buckets[sp]
        semg_arr = np.stack(bucket["semg"], axis=0).astype(np.float32)  # (N, T, C)
        img_arr = np.stack(bucket["images"], axis=0).astype(np.float32)  # (N, H, W)
        lbl_arr = np.asarray(bucket["labels"], dtype=np.int64)
        subj_arr = np.asarray(bucket["subjects"], dtype=np.int64)

        np.savez_compressed(
            cache_dir / f"{sp}.npz",
            semg=semg_arr,
            images=img_arr,
            labels=lbl_arr,
            subjects=subj_arr,
        )
        summary["splits"][sp] = {
            "num_samples": int(len(lbl_arr)),
            "subjects": sorted(set(int(s) for s in subj_arr.tolist())),
            "class_counts": {g: int(np.sum(lbl_arr == i)) for i, g in enumerate(gestures)},
        }
        summary["samples"][sp] = bucket["meta"]

    with (cache_dir / "semg_scaler.json").open("w", encoding="utf-8") as f:
        json.dump(scaler.to_dict(), f, indent=2)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return cache_dir


class MultimodalGestureDataset(Dataset):
    """PyTorch Dataset returning synchronized (sEMG, Vision, label, metadata) tuples.

    Supports:
        - modality="multimodal" | "semg" | "vision"
        - Deterministic or random visual occlusion during evaluation or training
        - Standard visual normalization (mean=0.5, std=0.5)
    """

    def __init__(
        self,
        cache_dir: str | Path,
        split: str = "train",
        modality: str = "multimodal",
        occlusion_severity: float = 0.0,
        occlusion_mode: OcclusionMode = "random_rect",
        occlusion_fill: FillMode = "zero",
        random_occlusion_range: Optional[Tuple[float, float]] = None,
        occlusion_prob: float = 1.0,
        augment_vision: bool = False,
        augment_semg: bool = False,
        seed: int = 42,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")
        if modality not in ("multimodal", "semg", "vision"):
            raise ValueError(f"Invalid modality: {modality}")

        self.cache_dir = Path(cache_dir)
        self.split = split
        self.modality = modality
        self.occlusion_severity = float(occlusion_severity)
        self.occlusion_mode = occlusion_mode
        self.occlusion_fill = occlusion_fill
        self.random_occlusion_range = random_occlusion_range
        self.occlusion_prob = float(occlusion_prob)
        self.augment_vision = augment_vision and (split == "train")
        self.augment_semg = augment_semg and (split == "train")
        self.seed = seed

        data = np.load(self.cache_dir / f"{split}.npz")
        self.semg: np.ndarray = data["semg"].astype(np.float32)  # (N, T, C)
        self.images: np.ndarray = data["images"].astype(np.float32)  # (N, H, W) in [0, 1]
        self.labels: np.ndarray = data["labels"].astype(np.int64)
        self.subjects: np.ndarray = data["subjects"].astype(np.int64)

        if not (len(self.semg) == len(self.images) == len(self.labels) == len(self.subjects)):
            raise RuntimeError(f"Corrupted cache alignment in {self.cache_dir / f'{split}.npz'}")

    def __len__(self) -> int:
        return int(len(self.labels))

    def _prepare_image(self, idx: int) -> torch.Tensor:
        img = self.images[idx].copy()  # (H, W) in [0, 1]

        if self.augment_vision:
            rng = np.random.default_rng()
            # Mild brightness/contrast jitter + small spatial shift
            alpha = float(rng.uniform(0.85, 1.15))
            beta = float(rng.uniform(-0.08, 0.08))
            img = np.clip(img * alpha + beta, 0.0, 1.0)
            shift_y = int(rng.integers(-3, 4))
            shift_x = int(rng.integers(-3, 4))
            img = np.roll(img, shift=(shift_y, shift_x), axis=(0, 1))

        if self.random_occlusion_range is not None:
            if np.random.random() < self.occlusion_prob:
                lo, hi = self.random_occlusion_range
                sev = float(np.random.uniform(lo, hi))
                img, _ = apply_visual_occlusion(
                    img,
                    severity=sev,
                    mode=self.occlusion_mode,
                    fill_mode=self.occlusion_fill,
                    seed=None,
                )
        elif self.occlusion_severity > 0.0:
            # Deterministic per-sample seed for reproducible evaluation
            img, _ = apply_visual_occlusion(
                img,
                severity=self.occlusion_severity,
                mode=self.occlusion_mode,
                fill_mode=self.occlusion_fill,
                seed=self.seed + idx,
            )

        # Normalize [0, 1] -> [-1, 1] and add channel dim -> (1, H, W)
        img_norm = (img - 0.5) / 0.5
        return torch.from_numpy(img_norm[np.newaxis, :, :].astype(np.float32))

    def _prepare_semg(self, idx: int) -> torch.Tensor:
        # Transpose (T, C) -> (C, T) for PyTorch Conv1d
        sig = self.semg[idx].copy()
        if self.augment_semg:
            noise = np.random.normal(0.0, 0.05, size=sig.shape).astype(np.float32)
            scale = np.random.uniform(0.9, 1.1, size=(1, sig.shape[1])).astype(np.float32)
            sig = sig * scale + noise
        return torch.from_numpy(sig.T.astype(np.float32))

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        label = int(self.labels[idx])
        subject = int(self.subjects[idx])
        item: Dict[str, Any] = {"label": label, "subject": subject, "index": idx}

        if self.modality in ("multimodal", "semg"):
            item["semg"] = self._prepare_semg(idx)
        if self.modality in ("multimodal", "vision"):
            item["vision"] = self._prepare_image(idx)
        return item
