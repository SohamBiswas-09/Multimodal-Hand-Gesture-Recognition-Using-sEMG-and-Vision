"""Vision-only CNN architectures (Custom VisionCNN and adapted ResNet18) with reusable feature extractors."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class VisionCNN(nn.Module):
    """Compact 2D CNN tailored for cropped grayscale APS hand gesture frames (48x48).

    Input shape: (B, 1, H, W).
    Exposes `extract_features(x) -> (B, embedding_dim)` for multimodal fusion.
    """

    def __init__(
        self,
        in_channels: int = 1,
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
            nn.MaxPool2d(2),  # 24x24
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 12x12
            nn.Dropout2d(dropout * 0.4),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 6x6
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.encoder(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


class VisionResNet18(nn.Module):
    """ResNet-18 backbone adapted for grayscale (1-channel) or RGB hand gesture frames.

    Uses a 3x3 stride-1 stem (without aggressive 7x7 stride-2 + maxpool downsampling)
    so 48x48 APS frames retain spatial detail.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 5,
        embedding_dim: int = 128,
        dropout: float = 0.3,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)

        # Adapt stem for compact 48x48 images and in_channels
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        if pretrained and in_channels == 1:
            # Average pretrained RGB filters into 1-channel spatial center crop
            with torch.no_grad():
                w_rgb = old_conv.weight[:, :, 2:5, 2:5]
                new_conv.weight.copy_(w_rgb.mean(dim=1, keepdim=True))
        backbone.conv1 = new_conv
        backbone.maxpool = nn.Identity()

        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.proj = nn.Sequential(
            nn.Linear(feat_dim, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


def build_vision_model(
    arch: str,
    in_channels: int = 1,
    num_classes: int = 5,
    embedding_dim: int = 128,
    dropout: float = 0.3,
    pretrained: bool = False,
) -> nn.Module:
    """Factory for Vision models."""
    key = arch.lower().strip()
    if key == "vision_cnn":
        return VisionCNN(
            in_channels=in_channels,
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
    if key == "vision_resnet18":
        return VisionResNet18(
            in_channels=in_channels,
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            dropout=dropout,
            pretrained=pretrained,
        )
    raise ValueError(f"Unknown vision architecture: {arch}")
