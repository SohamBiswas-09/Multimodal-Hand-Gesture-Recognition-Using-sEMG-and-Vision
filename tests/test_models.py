"""Unit tests for sEMG, Vision, and (later) Multimodal PyTorch architectures."""

from __future__ import annotations

import pytest
import torch

from src.models.fusion_model import (
    DecisionFusionModel,
    FeatureFusionModel,
    GatedFusionModel,
    build_fusion_model,
)
from src.models.semg_model import SEMG1DCNN, SEMGCNNLSTM, build_semg_model
from src.models.vision_model import VisionCNN, VisionResNet18, build_vision_model


@pytest.mark.parametrize("arch", ["semg_1dcnn", "semg_cnn_lstm"])
def test_semg_models_forward_and_features(arch: str):
    model = build_semg_model(arch, in_channels=8, num_classes=5, embedding_dim=128)
    x = torch.randn(4, 8, 200)
    feats = model.extract_features(x)
    logits = model(x)

    assert feats.shape == (4, 128)
    assert logits.shape == (4, 5)

    loss = logits.sum()
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(g >= 0.0 for g in grad_norms)


@pytest.mark.parametrize("arch", ["vision_cnn", "vision_resnet18"])
def test_vision_models_forward_and_features(arch: str):
    model = build_vision_model(arch, in_channels=1, num_classes=5, embedding_dim=128, pretrained=False)
    x = torch.randn(4, 1, 48, 48)
    feats = model.extract_features(x)
    logits = model(x)

    assert feats.shape == (4, 128)
    assert logits.shape == (4, 5)

    loss = logits.sum()
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(g >= 0.0 for g in grad_norms)


@pytest.mark.parametrize("fusion_type", ["feature_fusion", "gated_fusion", "decision_fusion"])
def test_multimodal_fusion_models_forward_and_shapes(fusion_type: str):
    model = build_fusion_model(
        fusion_type=fusion_type,
        semg_arch="semg_1dcnn",
        vision_arch="vision_cnn",
        semg_channels=8,
        vision_channels=1,
        num_classes=5,
        alpha=0.6,
    )
    x_emg = torch.randn(4, 8, 200)
    x_vis = torch.randn(4, 1, 48, 48)
    logits = model(x_emg, x_vis)
    assert logits.shape == (4, 5)
    assert torch.all(torch.isfinite(logits))

    if fusion_type == "gated_fusion":
        logits_g, gates = model.forward_with_gates(x_emg, x_vis)
        assert gates.shape == (4, 2)
        assert torch.allclose(gates.sum(dim=1), torch.ones(4), atol=1e-5)

    if fusion_type in ("feature_fusion", "gated_fusion"):
        logits.sum().backward()
        grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
        assert len(grad_norms) > 0


def test_trimodal_gated_fusion_and_dvs_voxelizer():
    import numpy as np
    from src.data.dvs_loader import events_to_polarity_frame
    from src.models.fusion_model import DVSEventCNN, TriModalGatedFusion

    # Synthetic DVS event stream: (x, y, t, polarity)
    rng = np.random.default_rng(0)
    ev = np.column_stack(
        [
            rng.integers(0, 128, size=500),
            rng.integers(0, 128, size=500),
            np.sort(rng.uniform(0, 1, size=500)),
            rng.integers(0, 2, size=500),
        ]
    )
    frame = events_to_polarity_frame(ev, sensor_size=(128, 128), out_size=48)
    assert frame.shape == (2, 48, 48)
    assert 0.0 <= frame.min() and frame.max() <= 1.0

    tri = TriModalGatedFusion(
        semg_encoder=build_semg_model("semg_1dcnn", 8, 5),
        vision_encoder=build_vision_model("vision_cnn", 1, 5),
        dvs_encoder=DVSEventCNN(in_channels=2, num_classes=5),
        num_classes=5,
    )
    logits, gates = tri.forward_with_gates(
        torch.randn(4, 8, 200),
        torch.randn(4, 1, 48, 48),
        torch.randn(4, 2, 48, 48),
    )
    assert logits.shape == (4, 5)
    assert gates.shape == (4, 3)
    assert torch.allclose(gates.sum(dim=1), torch.ones(4), atol=1e-5)
    logits.sum().backward()
