"""Factorized spatiotemporal Transformer: spatial-per-time then temporal-per-token."""

from __future__ import annotations

import torch
import torch.nn as nn


class FactorizedSTBlock(nn.Module):
    """One axial block: attend over tokens at each time, then over time at each token."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        dropout: float,
        skip_spatial: bool = False,
        skip_temporal: bool = False,
    ) -> None:
        super().__init__()
        self.skip_spatial = bool(skip_spatial)
        self.skip_temporal = bool(skip_temporal)
        layer_kwargs = dict(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.spatial = nn.TransformerEncoderLayer(**layer_kwargs)
        self.temporal = nn.TransformerEncoderLayer(**layer_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, P, D] -> [B, T, P, D]."""
        b, t, p, d = x.shape
        if not self.skip_spatial:
            xs = x.reshape(b * t, p, d)
            xs = self.spatial(xs)
            x = xs.reshape(b, t, p, d)
        if not self.skip_temporal:
            xt = x.permute(0, 2, 1, 3).reshape(b * p, t, d)
            xt = self.temporal(xt)
            x = xt.reshape(b, p, t, d).permute(0, 2, 1, 3)
        return x


class FactorizedSTEncoder(nn.Module):
    """Project token features, add token (+ optional time) embeddings, run factorized ST blocks."""

    def __init__(
        self,
        patch_dim: int,
        d_model: int,
        n_patches: int,
        n_blocks: int = 3,
        n_heads: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_time: int = 64,
        use_time_embed: bool = True,
        embed_init_std: float = 0.02,
        skip_spatial: bool = False,
        skip_temporal: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_patches = int(n_patches)
        self.use_time_embed = bool(use_time_embed)
        self.in_proj = nn.Linear(int(patch_dim), self.d_model)
        self.patch_embed = nn.Embedding(self.n_patches, self.d_model)
        self.time_embed = nn.Embedding(int(max_time), self.d_model) if self.use_time_embed else None
        embed_std = float(embed_init_std)
        if embed_std <= 0:
            nn.init.zeros_(self.patch_embed.weight)
            if self.time_embed is not None:
                nn.init.zeros_(self.time_embed.weight)
        else:
            nn.init.normal_(self.patch_embed.weight, mean=0.0, std=embed_std)
            if self.time_embed is not None:
                nn.init.normal_(self.time_embed.weight, mean=0.0, std=embed_std)
        self.blocks = nn.ModuleList(
            [
                FactorizedSTBlock(
                    d_model=self.d_model,
                    n_heads=n_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    skip_spatial=bool(skip_spatial),
                    skip_temporal=bool(skip_temporal),
                )
                for _ in range(int(n_blocks))
            ]
        )
        self.norm = nn.LayerNorm(self.d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """patches: [B, T, P, patch_dim] -> [B, T, P, d_model]."""
        b, t, p, _ = patches.shape
        if p != self.n_patches:
            raise ValueError(f"Expected P={self.n_patches}, got {p}")
        x = self.in_proj(patches)
        patch_ids = torch.arange(p, device=patches.device)
        x = x + self.patch_embed(patch_ids).view(1, 1, p, self.d_model)
        if self.time_embed is not None:
            if t > self.time_embed.num_embeddings:
                raise ValueError(
                    f"T={t} exceeds max_time={self.time_embed.num_embeddings}; raise attention.max_time."
                )
            time_ids = torch.arange(t, device=patches.device)
            x = x + self.time_embed(time_ids).view(1, t, 1, self.d_model)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)
