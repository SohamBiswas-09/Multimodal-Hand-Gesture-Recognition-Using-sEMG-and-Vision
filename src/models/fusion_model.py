"""Multimodal Fusion Architectures combining sEMG and Vision encoders.

Implements three distinct fusion strategies:
    1. FeatureFusionModel  — Concatenated learned embeddings + MLP classifier.
    2. DecisionFusionModel — Weighted late fusion of unimodal output probabilities.
    3. GatedFusionModel    — Learned modality-level gating (attention) that dynamically
                             reweights visual vs. sEMG features per sample.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.models.semg_model import build_semg_model
from src.models.vision_model import build_vision_model


class FeatureFusionModel(nn.Module):
    """Feature-level multimodal fusion via embedding concatenation + projection MLP."""

    def __init__(
        self,
        semg_encoder: nn.Module,
        vision_encoder: nn.Module,
        num_classes: int = 5,
        hidden_dim: int = 128,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.semg_encoder = semg_encoder
        self.vision_encoder = vision_encoder
        fused_in = int(semg_encoder.embedding_dim) + int(vision_encoder.embedding_dim)

        self.fusion_head = nn.Sequential(
            nn.Linear(fused_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, semg: torch.Tensor, vision: torch.Tensor) -> torch.Tensor:
        f_emg = self.semg_encoder.extract_features(semg)
        f_vis = self.vision_encoder.extract_features(vision)
        fused = torch.cat([f_emg, f_vis], dim=1)
        return self.fusion_head(fused)


class GatedFusionModel(nn.Module):
    """Attention / Modality-Gated Fusion for robustness under visual occlusion.

    Learns per-sample modality gates (g_emg, g_vis) in [0, 1] from both modality
    embeddings so degraded or occluded visual features can be downweighted in favor
    of reliable sEMG representations.
    """

    def __init__(
        self,
        semg_encoder: nn.Module,
        vision_encoder: nn.Module,
        num_classes: int = 5,
        hidden_dim: int = 128,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.semg_encoder = semg_encoder
        self.vision_encoder = vision_encoder
        d_emg = int(semg_encoder.embedding_dim)
        d_vis = int(vision_encoder.embedding_dim)
        fused_in = d_emg + d_vis

        # Learned modality gate producing 2 normalized weights (w_emg, w_vis) summing to 1
        self.gate_net = nn.Sequential(
            nn.Linear(fused_in, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(fused_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward_with_gates(
        self, semg: torch.Tensor, vision: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        f_emg = self.semg_encoder.extract_features(semg)
        f_vis = self.vision_encoder.extract_features(vision)
        concat = torch.cat([f_emg, f_vis], dim=1)
        gates = torch.softmax(self.gate_net(concat), dim=1)  # (B, 2): [w_emg, w_vis]
        w_emg = gates[:, 0:1]
        w_vis = gates[:, 1:2]
        weighted = torch.cat([f_emg * w_emg, f_vis * w_vis], dim=1)
        logits = self.classifier(weighted)
        return logits, gates

    def forward(self, semg: torch.Tensor, vision: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_gates(semg, vision)
        return logits


class DecisionFusionModel(nn.Module):
    """Decision-level late fusion combining calibrated probability outputs of unimodal models.

    P_fused = alpha * P_vision + (1 - alpha) * P_semg
    Returns log-probabilities so standard argmax / CrossEntropy evaluation works seamlessly.
    """

    def __init__(
        self,
        semg_model: nn.Module,
        vision_model: nn.Module,
        alpha: float = 0.5,
    ) -> None:
        super().__init__()
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.semg_model = semg_model
        self.vision_model = vision_model
        self.alpha = float(alpha)

    def forward_probs(
        self, semg: torch.Tensor, vision: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        p_emg = torch.softmax(self.semg_model(semg), dim=1)
        p_vis = torch.softmax(self.vision_model(vision), dim=1)
        p_fused = self.alpha * p_vis + (1.0 - self.alpha) * p_emg
        return {"semg": p_emg, "vision": p_vis, "fused": p_fused}

    def forward(self, semg: torch.Tensor, vision: torch.Tensor) -> torch.Tensor:
        probs = self.forward_probs(semg, vision)["fused"]
        return torch.log(torch.clamp(probs, min=1e-8))


def build_fusion_model(
    fusion_type: str,
    semg_arch: str = "semg_1dcnn",
    vision_arch: str = "vision_cnn",
    semg_channels: int = 8,
    vision_channels: int = 1,
    num_classes: int = 5,
    embedding_dim: int = 128,
    alpha: float = 0.5,
    semg_ckpt: Optional[str] = None,
    vision_ckpt: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Factory for Feature, Gated, and Decision multimodal fusion models."""
    semg_enc = build_semg_model(
        semg_arch, in_channels=semg_channels, num_classes=num_classes, embedding_dim=embedding_dim
    )
    vis_enc = build_vision_model(
        vision_arch, in_channels=vision_channels, num_classes=num_classes, embedding_dim=embedding_dim, pretrained=False
    )

    map_loc = device if device is not None else torch.device("cpu")
    if semg_ckpt is not None:
        state = torch.load(semg_ckpt, map_location=map_loc, weights_only=True)
        semg_enc.load_state_dict(state["model_state_dict"])
    if vision_ckpt is not None:
        state = torch.load(vision_ckpt, map_location=map_loc, weights_only=True)
        vis_enc.load_state_dict(state["model_state_dict"])

    key = fusion_type.lower().strip()
    if key == "feature_fusion":
        return FeatureFusionModel(semg_enc, vis_enc, num_classes=num_classes)
    if key == "gated_fusion":
        return GatedFusionModel(semg_enc, vis_enc, num_classes=num_classes)
    if key == "decision_fusion":
        return DecisionFusionModel(semg_enc, vis_enc, alpha=alpha)
    raise ValueError(f"Unknown fusion_type: {fusion_type}")


class DVSEventCNN(nn.Module):
    """Compact 2D CNN encoder for 2-channel (ON/OFF polarity) DVS event frames."""

    def __init__(
        self,
        in_channels: int = 2,
        num_classes: int = 5,
        embedding_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.encoder(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


class TriModalGatedFusion(nn.Module):
    """Tri-Modal Adaptive Gating Fusion combining sEMG + APS Vision + DVS Event Streams.

    Learns 3 per-sample softmax modality gates (w_sEMG, w_APS, w_DVS) summing to 1.
    """

    def __init__(
        self,
        semg_encoder: nn.Module,
        vision_encoder: nn.Module,
        dvs_encoder: nn.Module,
        num_classes: int = 5,
        hidden_dim: int = 128,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.semg_encoder = semg_encoder
        self.vision_encoder = vision_encoder
        self.dvs_encoder = dvs_encoder
        fused_in = (
            int(semg_encoder.embedding_dim)
            + int(vision_encoder.embedding_dim)
            + int(dvs_encoder.embedding_dim)
        )
        self.gate_net = nn.Sequential(
            nn.Linear(fused_in, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 3),
        )
        self.classifier = nn.Sequential(
            nn.Linear(fused_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward_with_gates(
        self,
        semg: torch.Tensor,
        vision: torch.Tensor,
        dvs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        f_emg = self.semg_encoder.extract_features(semg)
        f_vis = self.vision_encoder.extract_features(vision)
        f_dvs = self.dvs_encoder.extract_features(dvs)
        concat = torch.cat([f_emg, f_vis, f_dvs], dim=1)
        gates = torch.softmax(self.gate_net(concat), dim=1)  # (B, 3): [w_emg, w_vis, w_dvs]
        weighted = torch.cat(
            [f_emg * gates[:, 0:1], f_vis * gates[:, 1:2], f_dvs * gates[:, 2:3]],
            dim=1,
        )
        return self.classifier(weighted), gates

    def forward(
        self,
        semg: torch.Tensor,
        vision: torch.Tensor,
        dvs: torch.Tensor,
    ) -> torch.Tensor:
        logits, _ = self.forward_with_gates(semg, vision, dvs)
        return logits
