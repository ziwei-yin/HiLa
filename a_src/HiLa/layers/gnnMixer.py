"""
GNN-based MEG channel mixer (**GNNMixer**): stacked GCN layers, then L1 patch-id expert MLPs
and mean pooling to ``out_dim``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd

# MEG channel 3D layout shipped next to this module (not resolved from training config).
POS_3D_CSV = Path(__file__).resolve().parent / "pos_3D.csv"
GNN_CSV_PATH = POS_3D_CSV  # legacy name for scripts / benchmarks
GNN_K = 8  # number of nearest neighbors to connect to
GNN_HIDDEN_DIM = 32
GNN_NUM_GNN_LAYERS = 2
GNN_DROPOUT = 0.1
GNN_K1 = 16
GNN_PATCH_MLP_HIDDEN = 32
GNN_PATCH_MLP_LAYERS = 1
GNN_PATCH_MLP_DROPOUT = 0.0


def build_knn(
    gnn_csv_path: Path = POS_3D_CSV,
    k: int = GNN_K,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Build edge_index [2, E] for k-NN graph from 3D positions.
    Edges are defined by Euclidean distance; each node connects to its k nearest neighbors.
    Convention: row=target, col=source (message from source to target).
    Returns:
        edge_index: list of tuples (target, source)
    """
    # import meg channel positions
    df = pd.read_csv(gnn_csv_path, index_col=0)
    pos = df[["x", "y", "z"]].to_numpy(dtype=float, copy=False)
    
    # build k-NN graph
    N = pos.shape[0]
    k_use = min(int(k), N - 1)
    if k_use < 1:
        raise ValueError(f"Need at least 2 nodes for k-NN; got N={N}")
    
    # pairwise distances
    diff = pos[:, None, :] - pos[None, :, :]  # [N, N, 3]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    np.fill_diagonal(dist, np.inf)
    
    # for each node, take k nearest neighbors
    src_list: List[int] = []
    tgt_list: List[int] = []
    for i in range(N):
        neighbors = np.argsort(dist[i])[:k_use]
        for j in neighbors:
            src_list.append(j)
            tgt_list.append(i)
    
    # return edge_index [2, E] with row=target, col=source
    edge_index = torch.tensor([tgt_list, src_list], dtype=torch.long)
    if device is not None:
        edge_index = edge_index.to(device)
    
    return edge_index, pos



def _build_patch_assignments(pos_3d: np.ndarray, k1: int) -> np.ndarray:
    """Build fixed KMeans patch ids for each channel."""
    from sklearn.cluster import KMeans

    km1 = KMeans(n_clusters=k1, random_state=42, n_init=10)
    return km1.fit_predict(pos_3d)


# ---------- GCN layer ----------
class GCNLayer(nn.Module):
    """GCN-like layer: h' = GELU(W_self @ h + W_neigh @ mean_neighbors(h))."""
    
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear_self = nn.Linear(in_dim, out_dim)
        self.linear_neigh = nn.Linear(in_dim, out_dim)
    
    def _scatter_mean(
        self,
        src: torch.Tensor,
        index: torch.Tensor,
        dim: int,
        dim_size: int,
        weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Aggregate src by index along dim; output size dim_size. Mean or weighted mean."""
        if weight is None:
            one = torch.ones(index.shape[0], device=src.device, dtype=src.dtype)
        else:
            one = weight.to(device=src.device, dtype=src.dtype)
        count = torch.zeros(dim_size, device=src.device, dtype=src.dtype)
        count.index_add_(0, index, one)
        count = count.clamp(min=1e-6 if weight is not None else 1)
        sum_out = torch.zeros(
            *src.shape[:dim], dim_size, *src.shape[dim + 1 :],
            device=src.device, dtype=src.dtype,
        )
        if weight is None:
            sum_out.index_add_(dim, index, src)
        else:
            w = weight.to(device=src.device, dtype=src.dtype)
            w_shape = [1] * src.dim()
            w_shape[dim] = -1
            sum_out.index_add_(dim, index, src * w.view(*w_shape))
        return sum_out / count.view(
            *([1] * dim), dim_size, *([1] * (src.dim() - dim - 1))
        )
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x [B, C, H], edge_index [2, E] with row=target, col=source
        B, C, H = x.shape
        receiver, sender = edge_index[0], edge_index[1]
        msg = x[:, sender, :]  # [B, E, H], since x is [B, C, H] and edge_index is [2, E]
        agg = self._scatter_mean(
            msg, receiver, dim=1, dim_size=C, weight=edge_weight
        )  # [B, C, H]
        out = self.linear_self(x) + self.linear_neigh(agg)
        return F.gelu(out)


def _build_patch_mlp(
    in_dim: int,
    out_dim: int,
    hidden_dim: int,
    n_layers: int,
    dropout: float,
) -> nn.Module:
    if n_layers <= 1:
        return nn.Linear(in_dim, out_dim)

    layers: list[nn.Module] = []
    dims = [in_dim] + [hidden_dim] * (n_layers - 1) + [out_dim]
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def _edge_softmax(logits: torch.Tensor, receiver: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Softmax over incoming edges for each target node. logits [E], receiver [E]."""
    logits = logits - logits.max()
    exp_w = torch.exp(logits)
    denom = torch.zeros(num_nodes, device=logits.device, dtype=logits.dtype)
    denom.index_add_(0, receiver, exp_w)
    return exp_w / denom[receiver].clamp(min=1e-6)


class GNNMixer(nn.Module):
    """[B,T,C] -> stacked GNN layers -> L1 patch experts + mean pool -> [B,T,out_dim]."""

    def __init__(
        self,
        n_channels: int,
        out_dim: int,
        k: int = GNN_K,
        num_gnn_layers: int = GNN_NUM_GNN_LAYERS,
        hidden_dim: int = GNN_HIDDEN_DIM,
        gnn_dropout: float = GNN_DROPOUT,
        gnn_csv_path: Path = POS_3D_CSV,
        k1: int = GNN_K1,
        patch_mlp_hidden_dim: int = GNN_PATCH_MLP_HIDDEN,
        patch_mlp_layers: int = GNN_PATCH_MLP_LAYERS,
        patch_mlp_dropout: float = GNN_PATCH_MLP_DROPOUT,
        patch_out_dim: Optional[int] = None,
        learnable_edges: bool = False,
        learnable_patches: bool = False,
        # Kept for compatibility with old constructor kwargs.
        num_levels: int = 1,
        k2: Optional[int] = None,
        total_level_dim: int = 0,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        n_gnn = int(num_gnn_layers)
        if n_gnn < 1:
            raise ValueError(f"num_gnn_layers must be >= 1, got {num_gnn_layers}")
        self._k1 = k1
        self.patch_out_dim = int(patch_out_dim) if patch_out_dim is not None else hidden_dim
        self.learnable_edges = bool(learnable_edges)
        self.learnable_patches = bool(learnable_patches)

        edge_index, pos_3d = build_knn(gnn_csv_path, k)
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("edge_receiver", edge_index[0].clone())

        pos_for_cluster = pos_3d[:n_channels] if pos_3d.shape[0] > n_channels else pos_3d
        cluster_l1 = _build_patch_assignments(pos_for_cluster, k1=k1)
        self.register_buffer("cluster_l1", torch.from_numpy(cluster_l1).long())

        if self.learnable_edges:
            self.edge_logits = nn.Parameter(torch.zeros(edge_index.shape[1]))
        else:
            self.edge_logits = None

        if self.learnable_patches:
            init_assign = F.one_hot(
                self.cluster_l1.clamp(min=0, max=k1 - 1), num_classes=k1
            ).to(dtype=torch.float32)
            self.patch_logits = nn.Parameter(init_assign * 5.0)
        else:
            self.patch_logits = None

        self.node_proj = nn.Linear(1, hidden_dim)
        self.gnn_layers = nn.ModuleList(
            [GCNLayer(hidden_dim, hidden_dim) for _ in range(n_gnn)]
        )
        self.gnn_dropout = nn.Dropout(gnn_dropout)
        self.patch_mlps = nn.ModuleList([
            _build_patch_mlp(
                in_dim=hidden_dim,
                out_dim=self.patch_out_dim,
                hidden_dim=patch_mlp_hidden_dim,
                n_layers=patch_mlp_layers,
                dropout=patch_mlp_dropout,
            )
            for _ in range(k1)
        ])
        self.out_proj = nn.Linear(self.patch_out_dim, out_dim)
        self.dropout = nn.Dropout(gnn_dropout)

    def _edge_weights(self) -> Optional[torch.Tensor]:
        if not self.learnable_edges or self.edge_logits is None:
            return None
        return _edge_softmax(self.edge_logits, self.edge_receiver, self.n_channels)

    def _patch_assign(self) -> Optional[torch.Tensor]:
        if not self.learnable_patches or self.patch_logits is None:
            return None
        return torch.softmax(self.patch_logits, dim=-1)

    def _pool_patches(self, node_feat: torch.Tensor) -> torch.Tensor:
        """node_feat [B,C,H] -> mean over patch means after patch-id specific MLPs."""
        assign = self._patch_assign()
        if assign is not None:
            return self._pool_patches_soft(node_feat, assign)
        B, C, _ = node_feat.shape
        cluster_l1 = self.cluster_l1
        K1 = self._k1
        patch_vecs = []
        for patch_id in range(K1):
            idx = torch.nonzero(cluster_l1 == patch_id, as_tuple=False).flatten()
            if idx.numel() == 0:
                patch_vecs.append(node_feat.new_zeros((B, self.patch_out_dim)))
                continue
            patch_feat = node_feat[:, idx, :]
            patch_feat = self.patch_mlps[patch_id](patch_feat)
            patch_vecs.append(patch_feat.mean(dim=1))
        patch_stack = torch.stack(patch_vecs, dim=1)
        return patch_stack.mean(dim=1)

    def _pool_patches_soft(self, node_feat: torch.Tensor, assign: torch.Tensor) -> torch.Tensor:
        """Soft patch pooling with learnable channel->patch weights. assign [C,k1]."""
        B, C, H = node_feat.shape
        assign_norm = assign / assign.sum(dim=0, keepdim=True).clamp(min=1e-6)
        patch_pooled = torch.einsum("bch,ck->bkh", node_feat, assign_norm)
        patch_vecs = []
        for patch_id in range(self._k1):
            patch_vecs.append(self.patch_mlps[patch_id](patch_pooled[:, patch_id : patch_id + 1, :]))
        patch_stack = torch.stack(patch_vecs, dim=1).squeeze(2)
        return patch_stack.mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, C_meg]. Output: [B, T, out_dim]."""
        B, T, C = x.shape
        node_feat = self.node_proj(x.unsqueeze(-1))
        node_flat = node_feat.reshape(B * T, C, -1)
        edge_weight = self._edge_weights()
        for gnn_layer in self.gnn_layers:
            node_flat = gnn_layer(node_flat, self.edge_index, edge_weight=edge_weight)
        node_feat = self.gnn_dropout(node_flat).reshape(B, T, C, -1)

        nf = node_feat.reshape(B * T, C, -1)
        h = self._pool_patches(nf)
        h = self.dropout(h)
        h = self.out_proj(h)
        return h.view(B, T, -1)
