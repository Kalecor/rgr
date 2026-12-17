"""Reproducibility helpers and PyTorch Dataset for SECOM tabular features."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import Dataset


def seed_everything(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SecomTabularDataset(Dataset):
    """PyTorch Dataset wrapping preprocessed tabular sensor features and binary labels."""

    def __init__(self, features: np.ndarray, targets: np.ndarray | None = None) -> None:
        self.x = torch.as_tensor(np.asarray(features, dtype=np.float32), dtype=torch.float32)
        self.y = (
            torch.as_tensor(np.asarray(targets, dtype=np.float32), dtype=torch.float32)
            if targets is not None
            else None
        )

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        if self.y is None:
            return self.x[idx]
        return self.x[idx], self.y[idx]
