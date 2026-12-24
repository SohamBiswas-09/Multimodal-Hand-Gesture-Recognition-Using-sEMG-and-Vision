"""sEMG-only neural architectures (1D CNN and CNN-LSTM) with reusable feature extractors."""

from __future__ import annotations

import torch
import torch.nn as nn


class SEMG1DCNN(nn.Module):
    """1D Convolutional Neural Network for multichannel sEMG gesture classification.

    Input shape: (B, C, T), e.g. (B, 8, 200).
    Exposes `extract_features(x) -> (B, embedding_dim)` for multimodal fusion.
    """

    def __init__(
        self,
        in_channels: int = 8,
        num_classes: int = 5,
        embedding_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout * 0.5),
            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout * 0.75),
            nn.Conv1d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return self.proj(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.classifier(feats)


class SEMGCNNLSTM(nn.Module):
    """Hybrid 1D CNN + Bidirectional LSTM architecture for multichannel sEMG signals.

    Input shape: (B, C, T), e.g. (B, 8, 200).
    Exposes `extract_features(x) -> (B, embedding_dim)` for multimodal fusion.
    """

    def __init__(
        self,
        in_channels: int = 8,
        num_classes: int = 5,
        embedding_dim: int = 128,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.conv_frontend = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout * 0.5),
        )
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_size * 2, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, T) -> (B, 64, T/4) -> (B, T/4, 64)
        h = self.conv_frontend(x).transpose(1, 2)
        seq_out, _ = self.lstm(h)
        # Temporal mean pooling over sequence steps
        pooled = seq_out.mean(dim=1)
        return self.proj(pooled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.classifier(feats)


def build_semg_model(
    arch: str,
    in_channels: int = 8,
    num_classes: int = 5,
    embedding_dim: int = 128,
    dropout: float = 0.3,
) -> nn.Module:
    """Factory for sEMG models."""
    key = arch.lower().strip()
    if key == "semg_1dcnn":
        return SEMG1DCNN(
            in_channels=in_channels,
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
    if key == "semg_cnn_lstm":
        return SEMGCNNLSTM(
            in_channels=in_channels,
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
    raise ValueError(f"Unknown sEMG architecture: {arch}")
