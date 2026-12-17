"""Spatial patch channel mixer: [B,T,C] -> patch tokens -> cross-patch Transformer -> [B,T,out_dim]."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import torch
import torch.nn as nn

from HiLa.layers.gnnMixer import POS_3D_CSV, _build_patch_assignments

GNN_K1 = 12
TX_D_MODEL = 64
TX_N_HEADS = 4
TX_NUM_LAYERS = 1
TX_FF = 256
TX_DROPOUT = 0.1


class PatchChannelTransformerMixer(nn.Module):
    """[B,T,C] -> mean-pool channels into k1 spatial patches -> Transformer -> [B,T,out_dim]."""

    def __init__(
        self,
        n_channels: int,
        out_dim: int,
        k1: int = GNN_K1,
        d_model: int = TX_D_MODEL,
        n_heads: int = TX_N_HEADS,
        num_layers: int = TX_NUM_LAYERS,
        ff: int = TX_FF,
        dropout: float = TX_DROPOUT,
        pos_csv_path: Path = POS_3D_CSV,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.out_dim = int(out_dim)
        self._k1 = int(k1)
        self.d_model = int(d_model)
        if self.d_model % int(n_heads) != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if self._k1 < 1:
            raise ValueError(f"k1 must be >= 1, got {k1}")
        n_tx = int(num_layers)
        if n_tx < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        df = pd.read_csv(pos_csv_path, index_col=0)
        pos_3d = df[["x", "y", "z"]].to_numpy(dtype=float, copy=False)
        pos_for_cluster = pos_3d[: self.n_channels] if pos_3d.shape[0] > self.n_channels else pos_3d
        cluster_l1 = _build_patch_assignments(pos_for_cluster, k1=self._k1)
        self.register_buffer("cluster_l1", torch.from_numpy(cluster_l1).long())

        self.node_proj = nn.Linear(1, self.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(ff),
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )
        self.patch_tx = nn.TransformerEncoder(layer, num_layers=n_tx)
        self.out_proj = nn.Linear(self.d_model, self.out_dim)
        self.dropout = nn.Dropout(float(dropout))

    def _pool_to_patches(self, node_feat: torch.Tensor) -> torch.Tensor:
        """node_feat [BT,C,D] -> [BT,k1,D] via within-patch mean."""
        cluster_l1 = self.cluster_l1
        patch_tokens = []
        for patch_id in range(self._k1):
            idx = torch.nonzero(cluster_l1 == patch_id, as_tuple=False).flatten()
            if idx.numel() == 0:
                patch_tokens.append(node_feat.new_zeros((node_feat.shape[0], self.d_model)))
                continue
            patch_tokens.append(node_feat[:, idx, :].mean(dim=1))
        return torch.stack(patch_tokens, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,T,C_meg]. Output: [B,T,out_dim]."""
        b, t, c = x.shape
        if c != self.n_channels:
            raise ValueError(f"Expected C={self.n_channels}, got {c}")
        node_feat = self.node_proj(x.unsqueeze(-1))
        patches = self._pool_to_patches(node_feat.reshape(b * t, c, self.d_model))
        patches = self.patch_tx(patches)
        h = self.dropout(patches.mean(dim=1))
        h = self.out_proj(h)
        return h.view(b, t, self.out_dim)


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


class SpatialPatchMeanMixer(nn.Module):
    """[B,T,C] -> mean-pool MEG channels into k1 geometric patches -> [B,T,k1]."""

    def __init__(
        self,
        n_channels: int,
        k1: int = 16,
        pos_csv_path: Path = POS_3D_CSV,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.k1 = int(k1)
        if self.k1 < 1:
            raise ValueError(f"k1 must be >= 1, got {k1}")
        df = pd.read_csv(pos_csv_path, index_col=0)
        pos_3d = df[["x", "y", "z"]].to_numpy(dtype=float, copy=False)
        pos_for_cluster = pos_3d[: self.n_channels] if pos_3d.shape[0] > self.n_channels else pos_3d
        cluster_l1 = _build_patch_assignments(pos_for_cluster, k1=self.k1)
        self.register_buffer("cluster_l1", torch.from_numpy(cluster_l1).long())
        self.out_dim = self.k1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,T,C_meg]. Output: [B,T,k1]."""
        b, t, c = x.shape
        if c != self.n_channels:
            raise ValueError(f"Expected C={self.n_channels}, got {c}")
        flat = x.reshape(b * t, c)
        patches = []
        for patch_id in range(self.k1):
            idx = torch.nonzero(self.cluster_l1 == patch_id, as_tuple=False).flatten()
            if idx.numel() == 0:
                patches.append(flat.new_zeros((flat.shape[0],)))
            else:
                patches.append(flat[:, idx].mean(dim=1))
        return torch.stack(patches, dim=1).view(b, t, self.k1)


class ChannelMLPMixer(nn.Module):
    """[B,T,C] -> Linear(C,h) -> GELU -> Dropout -> Linear(h,out) -> [B,T,out_dim]."""

    def __init__(
        self,
        n_channels: int,
        out_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.out_dim = int(out_dim)
        self.net = nn.Sequential(
            nn.Linear(self.n_channels, int(hidden_dim), bias=bool(bias)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), self.out_dim, bias=bool(bias)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,T,C_meg]. Output: [B,T,out_dim]."""
        b, t, c = x.shape
        if c != self.n_channels:
            raise ValueError(f"Expected C={self.n_channels}, got {c}")
        return self.net(x)


class FullChannelTransformerMixer(nn.Module):
    """[B,T,C] -> one token per channel -> self-attention over all C -> pool -> [B,T,out_dim]."""

    def __init__(
        self,
        n_channels: int,
        out_dim: int,
        d_model: int = TX_D_MODEL,
        n_heads: int = TX_N_HEADS,
        num_layers: int = TX_NUM_LAYERS,
        ff: int = TX_FF,
        dropout: float = TX_DROPOUT,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.out_dim = int(out_dim)
        self.d_model = int(d_model)
        if self.d_model % int(n_heads) != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        n_tx = int(num_layers)
        if n_tx < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.channel_proj = nn.Linear(1, self.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(ff),
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )
        self.channel_tx = nn.TransformerEncoder(layer, num_layers=n_tx)
        self.out_proj = nn.Linear(self.d_model, self.out_dim)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,T,C_meg]. Output: [B,T,out_dim]."""
        b, t, c = x.shape
        if c != self.n_channels:
            raise ValueError(f"Expected C={self.n_channels}, got {c}")
        tokens = self.channel_proj(x.unsqueeze(-1))
        tokens = tokens.reshape(b * t, c, self.d_model)
        tokens = self.channel_tx(tokens)
        h = self.dropout(tokens.mean(dim=1))
        h = self.out_proj(h)
        return h.view(b, t, self.out_dim)


class LatentChannelAttentionMixer(nn.Module):
    """Perceiver-style mixer: learnable latents cross-attend to all channel tokens -> [B,T,out_dim]."""

    def __init__(
        self,
        n_channels: int,
        out_dim: int,
        d_model: int = TX_D_MODEL,
        n_heads: int = TX_N_HEADS,
        num_layers: int = 2,
        ff: int = TX_FF,
        dropout: float = TX_DROPOUT,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.out_dim = int(out_dim)
        self.d_model = int(d_model)
        if self.d_model % int(n_heads) != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        n_layers = int(num_layers)
        if n_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.channel_proj = nn.Linear(1, self.d_model)
        self.latents = nn.Parameter(torch.randn(self.out_dim, self.d_model) * 0.02)
        self.layers = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d_model=self.d_model,
                    nhead=int(n_heads),
                    dim_feedforward=int(ff),
                    dropout=float(dropout),
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.readout = nn.Linear(self.d_model, 1)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,T,C_meg]. Output: [B,T,out_dim]."""
        b, t, c = x.shape
        if c != self.n_channels:
            raise ValueError(f"Expected C={self.n_channels}, got {c}")
        channels = self.dropout(self.channel_proj(x.unsqueeze(-1))).reshape(
            b * t, c, self.d_model
        )
        lat = self.latents.unsqueeze(0).expand(b * t, -1, -1)
        for layer in self.layers:
            lat = layer(lat, channels)
        h = self.dropout(self.readout(lat).squeeze(-1))
        return h.view(b, t, self.out_dim)
