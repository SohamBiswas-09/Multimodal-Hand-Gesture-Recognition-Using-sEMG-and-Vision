"""Integration tests for Ceolini et al. (2020) paired alignment, subject splits, and PyTorch Datasets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.data.dataset import MultimodalGestureDataset, build_synchronized_dataset_cache
from src.utils.config import load_config


@pytest.fixture(scope="module")
def cache_dir() -> Path:
    cfg = load_config()
    return build_synchronized_dataset_cache(cfg, force_rebuild=False)


def test_synchronized_cache_alignment_and_zero_leakage(cache_dir: Path):
    meta_path = cache_dir / "metadata.json"
    scaler_path = cache_dir / "semg_scaler.json"
    assert meta_path.exists()
    assert scaler_path.exists()

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    # All 21 subjects * 3 sessions * 25 trials = 1575 synchronized trials
    assert meta["synchronized_trials"] > 1500
    assert meta["dropped_semg_only_trials"] == 0
    assert meta["dropped_aps_only_trials"] == 0

    train_subjs = set(meta["splits"]["train"]["subjects"])
    val_subjs = set(meta["splits"]["val"]["subjects"])
    test_subjs = set(meta["splits"]["test"]["subjects"])

    # Strict subject-independent disjointness
    assert len(train_subjs & val_subjs) == 0
    assert len(train_subjs & test_subjs) == 0
    assert len(val_subjs & test_subjs) == 0
    assert len(train_subjs | val_subjs | test_subjs) == 21

    # Strict trial-key disjointness across splits
    tr_trials = {m["trial_key"] for m in meta["samples"]["train"]}
    va_trials = {m["trial_key"] for m in meta["samples"]["val"]}
    te_trials = {m["trial_key"] for m in meta["samples"]["test"]}
    assert len(tr_trials & va_trials) == 0
    assert len(tr_trials & te_trials) == 0
    assert len(va_trials & te_trials) == 0


def test_pytorch_multimodal_dataset_shapes_and_determinism(cache_dir: Path):
    ds_clean = MultimodalGestureDataset(cache_dir, split="test", modality="multimodal", occlusion_severity=0.0, seed=42)
    ds_occ_a = MultimodalGestureDataset(cache_dir, split="test", modality="multimodal", occlusion_severity=0.6, seed=42)
    ds_occ_b = MultimodalGestureDataset(cache_dir, split="test", modality="multimodal", occlusion_severity=0.6, seed=42)

    assert len(ds_clean) > 0
    s0 = ds_clean[0]
    assert s0["semg"].shape == (8, 200)
    assert s0["vision"].shape == (1, 48, 48)
    assert 0 <= s0["label"] < 5

    # Deterministic occlusion for identical seed & index
    o0_a = ds_occ_a[0]
    o0_b = ds_occ_b[0]
    assert np.allclose(o0_a["vision"].numpy(), o0_b["vision"].numpy())
    # Occluded vision must differ from clean vision, while sEMG stays identical
    assert not np.allclose(s0["vision"].numpy(), o0_a["vision"].numpy())
    assert np.allclose(s0["semg"].numpy(), o0_a["semg"].numpy())
