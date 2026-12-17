"""Linear channel mixer: [B, T, C] -> [B, T, out_dim]."""

from __future__ import annotations

import torch
import torch.nn as nn


class LinearChannelMixer(nn.Module):
    """[B,T,C] -> Linear(C, out_dim) -> [B,T,out_dim]; shared W in R^{C x out_dim}."""

    def __init__(
        self,
        n_channels: int,
        out_dim: int,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.out_dim = int(out_dim)
        self.proj = nn.Linear(self.n_channels, self.out_dim, bias=bool(bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,T,C_meg]. Output: [B,T,out_dim]."""
        b, t, c = x.shape
        if c != self.n_channels:
            raise ValueError(f"Expected C={self.n_channels}, got {c}")
        return self.proj(x)
