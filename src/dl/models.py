"""PyTorch tabular architectures and custom FocalLoss for imbalanced SECOM data."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary Focal Loss operating on raw logits for imbalanced classification.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t),
    where p_t is computed in a numerically stable way from BCEWithLogits.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_flat = logits.view(-1)
        targets_flat = targets.view(-1).float()

        bce = F.binary_cross_entropy_with_logits(logits_flat, targets_flat, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = self.alpha * targets_flat + (1.0 - self.alpha) * (1.0 - targets_flat)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class TabularMLP(nn.Module):
    """Feed-forward MLP for noisy tabular sensor features: Linear -> BatchNorm1d -> ReLU -> Dropout."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = in_features
        for dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, dim),
                    nn.BatchNorm1d(dim),
                    nn.ReLU(inplace=True),
                    nn.Dropout(p=dropout),
                ]
            )
            prev_dim = dim
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)).squeeze(-1)


class ResidualBlock(nn.Module):
    """Tabular residual block with skip-connection, BatchNorm1d, ReLU, and Dropout."""

    def __init__(self, dim: int, dropout: float = 0.35) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class TabularResNet(nn.Module):
    """Residual tabular network with input projection and stacked ResidualBlocks."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 128,
        n_blocks: int = 2,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)]
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        return self.head(h).squeeze(-1)
