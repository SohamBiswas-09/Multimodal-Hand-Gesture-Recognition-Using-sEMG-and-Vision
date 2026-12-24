"""Unit tests for sEMG preprocessing, TD feature extraction, subject splits, and visual occlusion."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.occlusion import apply_visual_occlusion
from src.data.preprocessing import (
    ChannelStandardScaler,
    SEMGFilterConfig,
    extract_td_features,
    extract_td_features_batch,
    filter_semg_signal,
    segment_signal_windows,
    validate_semg_signal,
    validate_subject_splits,
)


def test_validate_semg_signal_checks():
    valid = np.random.randn(200, 8).astype(np.float32)
    out = validate_semg_signal(valid, expected_channels=8)
    assert out.shape == (200, 8)
    assert out.dtype == np.float32

    with pytest.raises(ValueError, match="Expected 2D"):
        validate_semg_signal(np.zeros((200,), dtype=np.float32))

    with pytest.raises(ValueError, match="Expected 8 channels"):
        validate_semg_signal(np.zeros((200, 4), dtype=np.float32), expected_channels=8)

    bad = valid.copy()
    bad[10, 2] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_semg_signal(bad)


def test_filter_semg_signal_attenuates_dc_and_preserves_shape():
    rng = np.random.default_rng(42)
    t = np.arange(600) / 200.0
    # 20 Hz signal + large DC offset + 50 Hz mains interference
    sig = np.stack(
        [10.0 + np.sin(2 * np.pi * 20.0 * t) + 0.5 * np.sin(2 * np.pi * 50.0 * t) + 0.05 * rng.standard_normal(len(t))
         for _ in range(8)],
        axis=1,
    ).astype(np.float32)

    cfg = SEMGFilterConfig(fs_hz=200.0, bandpass_low_hz=5.0, bandpass_high_hz=95.0, bandpass_order=4, notch_freq_hz=50.0)
    filtered = filter_semg_signal(sig, cfg)
    assert filtered.shape == sig.shape
    assert np.all(np.isfinite(filtered))
    # DC offset (~10.0) must be removed by bandpass filter
    assert np.all(np.abs(filtered.mean(axis=0)) < 0.2)


def test_channel_standard_scaler_train_only_no_leakage():
    train = [np.ones((100, 8), dtype=np.float32) * 5.0 + np.random.default_rng(0).standard_normal((100, 8)).astype(np.float32)]
    test = np.ones((100, 8), dtype=np.float32) * 50.0

    scaler = ChannelStandardScaler().fit(train)
    tr_norm = scaler.transform(train[0])
    te_norm = scaler.transform(test)

    assert np.allclose(tr_norm.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(tr_norm.std(axis=0), 1.0, atol=1e-3)
    # Test set transformed using training mean (~5) must NOT have zero mean
    assert np.all(te_norm.mean(axis=0) > 20.0)

    # Serialization round-trip
    restored = ChannelStandardScaler.from_dict(scaler.to_dict())
    assert np.allclose(restored.transform(test), te_norm)


def test_segment_signal_windows_and_td_features():
    sig = np.random.default_rng(1).standard_normal((450, 8)).astype(np.float32)
    wins = segment_signal_windows(sig, window_size=200, stride=100)
    assert wins.shape == (3, 200, 8)

    feats_single = extract_td_features(wins[0])
    assert feats_single.shape == (40,)  # 5 features * 8 channels
    assert np.all(np.isfinite(feats_single))

    feats_batch = extract_td_features_batch(wins)
    assert feats_batch.shape == (3, 40)
    assert np.allclose(feats_batch[0], feats_single)

    # Short signal padding
    short_sig = np.ones((50, 8), dtype=np.float32)
    padded = segment_signal_windows(short_sig, window_size=200, stride=100, pad_if_short=True)
    assert padded.shape == (1, 200, 8)


def test_validate_subject_splits_rejects_overlap():
    s_tr, s_va, s_te = validate_subject_splits([1, 2, 3], [4], [5, 6])
    assert len(s_tr) == 3 and len(s_va) == 1 and len(s_te) == 2

    with pytest.raises(ValueError, match="Data leakage detected"):
        validate_subject_splits([1, 2, 3], [3, 4], [5])


@pytest.mark.parametrize("mode", ["random_rect", "partial_hand", "multi_rect", "complete"])
@pytest.mark.parametrize("severity", [0.0, 0.2, 0.5, 1.0])
def test_visual_occlusion_preserves_original_and_masks_correctly(mode, severity):
    img = np.full((48, 48), 200.0, dtype=np.float32)
    orig_copy = img.copy()

    occ, mask = apply_visual_occlusion(img, severity=severity, mode=mode, fill_mode="zero", seed=123)
    # Original must never be mutated
    assert np.array_equal(img, orig_copy)
    assert occ.shape == img.shape
    assert mask.shape == (48, 48) and mask.dtype == bool

    if severity == 0.0:
        assert not np.any(mask)
        assert np.array_equal(occ, img)
    elif severity == 1.0 or mode == "complete":
        assert np.all(mask)
        assert np.all(occ == 0.0)
    else:
        assert np.any(mask)
        assert np.all(occ[mask] == 0.0)
        assert np.all(occ[~mask] == 200.0)
