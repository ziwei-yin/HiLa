"""Neural blocks for HiLa: MLP stacks, dilated TCNs, latent-branch encoders, subject maps.

Sections: **MLP** (``mlp``, funnel widths), **TCN** (residual TCN),
**latent** (multiband depthwise conv + branch encoder), **SubjectMap**.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------


class mlp(nn.Module):
    """Linear stack ``in_dim -> hidden_dim* -> out_dim`` with GELU and dropout."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: list | None = None,
        dropout: float = 0.1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        hd = list(hidden_dim) if hidden_dim is not None else []
        self.dims = [in_dim, *hd, out_dim]
        self.num_layers = len(self.dims) - 1
        parts: list[nn.Module] = []
        for i in range(self.num_layers):
            parts.append(nn.Linear(self.dims[i], self.dims[i + 1], bias=bias))
            parts.append(nn.GELU())
            parts.append(nn.Dropout(dropout))
        self.layers = nn.Sequential(*parts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def funnel_mlp(input_dim: int, output_dim: int, n_hidden_layers: int) -> list[int]:
    """Funnel hidden widths from ``input_dim`` toward ``output_dim`` for ``mlp`` hidden stack."""
    if n_hidden_layers <= 0:
        return []
    lo, hi = int(output_dim), int(input_dim)
    if hi <= lo:
        return [lo] * n_hidden_layers
    prev = hi
    out: list[int] = []
    for k in range(1, n_hidden_layers + 1):
        w = max(lo, min(round(hi + (lo - hi) * k / (n_hidden_layers + 1)), prev - 1))
        out.append(w)
        prev = w
    return out


# ---------------------------------------------------------------------------
# TCN
# ---------------------------------------------------------------------------


def _causal_pad_1d(x: torch.Tensor, pad: int) -> torch.Tensor:
    if pad <= 0:
        return x
    return F.pad(x, (pad, 0))


class TCN(nn.Module):
    """Residual dilated Conv1d for ``[B, T, C]``. Uses GroupNorm for small batches."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        kernel_sizes: list | None = None,
        dilations: list | None = None,
        strides: list | None = None,
        dropout: float = 0.1,
        causal: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if strides is None:
            strides = [1]
        if kernel_sizes is None:
            kernel_sizes = [3]
        if dilations is None:
            dilations = [1]
        self.num_layers = len(dilations)
        self.dims = [in_dim] * self.num_layers + [out_dim]
        self.causal = causal

        self.blocks = nn.ModuleList()
        for i in range(self.num_layers):
            channels = self.dims[i]
            groups = 8 if channels % 8 == 0 else 4 if channels % 4 == 0 else 1
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "norm": nn.GroupNorm(groups, self.dims[i]),
                        "act": nn.GELU(),
                        "drop": nn.Dropout(dropout),
                        "conv": nn.Conv1d(
                            in_channels=self.dims[i],
                            out_channels=self.dims[i + 1],
                            kernel_size=kernel_sizes[i],
                            dilation=dilations[i],
                            stride=strides[i],
                            padding=0,
                            bias=bias,
                        ),
                    }
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.transpose(x, 1, 2)
        for block in self.blocks:
            residual = x
            x = block["norm"](x)
            x = block["act"](x)
            x = block["drop"](x)
            if self.causal:
                pad = (block["conv"].kernel_size[0] - 1) * block["conv"].dilation[0]
                x = _causal_pad_1d(x, pad)
            else:
                pad = ((block["conv"].kernel_size[0] - 1) * block["conv"].dilation[0]) // 2
                if pad > 0:
                    x = F.pad(x, (pad, pad))
            x = block["conv"](x)
            if x.shape[1] == residual.shape[1] and x.shape[2] == residual.shape[2]:
                x = x + residual
        return torch.transpose(x, 1, 2)

# ---------------------------------------------------------------------------
# Multiband conv + latent branch (uses mlp + TCN above)
# ---------------------------------------------------------------------------


class MultibandTemporalConv(nn.Module):
    """Depthwise temporal Conv1d per kernel. Input ``[B, C, T]``; list of ``[B, L*C, T']``.

    ``stride`` defaults to 1 (same-length bands, as in b_encoder). With ``stride>1``,
    ``T'`` follows Conv1d length formula after the existing pad recipe.
    """

    def __init__(
        self,
        *,
        c_gnn: int,
        n_lat: int,
        kernels: Sequence[int],
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.c_gnn = int(c_gnn)
        self.n_lat = int(n_lat)
        self.stride = int(stride)
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self._pads: list[tuple[int, int]] = []
        for kk in kernels:
            k = int(kk)
            if k < 1:
                raise ValueError("All temporal kernels must be >= 1.")
            pad = (k // 2 - 1, k // 2) if k % 2 == 0 else (k // 2, k // 2)
            self._pads.append(pad)
            c_out = self.c_gnn * self.n_lat
            self.convs.append(
                nn.Conv1d(
                    self.c_gnn,
                    c_out,
                    kernel_size=k,
                    stride=self.stride,
                    padding=0,
                    groups=self.c_gnn,
                    bias=False,
                )
            )
            self.norms.append(nn.BatchNorm1d(c_out))
        self.act = nn.ELU()

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        b, c_in, _t = x.shape
        if c_in != self.c_gnn:
            raise ValueError(f"Expected C={self.c_gnn} on x [B,C,T], got {c_in}.")
        c, L = self.c_gnn, self.n_lat
        out: list[torch.Tensor] = []
        t_out: int | None = None
        for conv, norm, pad in zip(self.convs, self.norms, self._pads):
            u = self.act(norm(conv(F.pad(x, pad))))
            t_u = int(u.shape[-1])
            if t_out is None:
                t_out = t_u
            elif t_u != t_out:
                raise ValueError(
                    f"MultibandTemporalConv bands have mismatched T' ({t_u} vs {t_out}); "
                    "check kernels/stride/padding."
                )
            u = u.view(b, L, c, t_u)
            out.append(u.reshape(b, L * c, t_u))
        return out


class LatentBranchEncoder(nn.Module):
    """``[B, T, latent_dim]`` -> head-ready ``[B, cond_dim]`` (MLP flatten or TCN + pool)."""

    def __init__(
        self,
        *,
        branch_type: str = "tcn",
        latent_dim: int,
        cond_dim: int,
        latent_time_steps: int = 1,
        mlp_hidden_dim: int = 256,
        mlp_n_hidden_layers: int = 2,
        mlp_dropout: float = 0.1,
        tcn_kernel_sizes: Sequence[int] | None = None,
        tcn_dilations: Sequence[int] | None = None,
        tcn_strides: Sequence[int] | None = None,
        tcn_dropout: float = 0.1,
        tcn_causal: bool = True,
        tcn_pool: str = "mean",
    ) -> None:
        super().__init__()
        self.branch_type = str(branch_type).strip().lower()
        if self.branch_type not in {"mlp", "tcn"}:
            raise ValueError("branch_type must be 'mlp' or 'tcn'.")
        self.tcn_pool = str(tcn_pool).strip().lower()
        if self.branch_type == "tcn" and self.tcn_pool not in {"mean", "last", "attn", "stepwise"}:
            raise ValueError("tcn_pool must be 'mean', 'last', 'attn', or 'stepwise'.")

        self.mlp: nn.Module | None = None
        self.tcn: nn.Module | None = None
        self.proj: nn.Module | None = None
        self.time_pool_score: nn.Module | None = None
        self.stepwise_c1: nn.Module | None = None
        self.stepwise_t1: nn.Module | None = None

        if self.branch_type == "mlp":
            in_dim = int(latent_time_steps) * int(latent_dim)
            self.mlp = mlp(
                in_dim,
                int(cond_dim),
                hidden_dim=funnel_mlp(in_dim, int(mlp_hidden_dim), int(mlp_n_hidden_layers)),
                dropout=float(mlp_dropout),
                bias=True,
            )
        else:
            latent_dim_i = int(latent_dim)
            self.tcn = TCN(
                in_dim=latent_dim_i,
                out_dim=latent_dim_i,
                kernel_sizes=list(tcn_kernel_sizes or [3, 3, 3]),
                dilations=list(tcn_dilations or [1, 2, 4]),
                strides=list(tcn_strides or [1, 1, 1]),
                dropout=float(tcn_dropout),
                causal=bool(tcn_causal),
            )
            tcn_out_dim = latent_dim_i
            if self.tcn_pool == "attn":
                self.time_pool_score = nn.Linear(latent_dim_i, 1)
            if self.tcn_pool == "stepwise":
                c1 = max(1, latent_dim_i // 2)
                self.stepwise_t1 = nn.Conv1d(
                    latent_dim_i,
                    latent_dim_i,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    groups=latent_dim_i,
                    bias=False,
                )
                self.stepwise_c1 = nn.Linear(latent_dim_i, c1)
                tcn_out_dim = c1
            self.proj = nn.Linear(tcn_out_dim, int(cond_dim))

    def _pool_t(self, z_t: torch.Tensor) -> torch.Tensor:
        if self.tcn_pool == "last":
            return z_t[:, -1, :]
        if self.tcn_pool == "attn":
            if self.time_pool_score is None:
                raise RuntimeError("Attention pooling requires time_pool_score.")
            w = torch.softmax(self.time_pool_score(z_t), dim=1)
            return (w * z_t).sum(dim=1)
        if self.tcn_pool == "stepwise":
            if self.stepwise_t1 is None or self.stepwise_c1 is None:
                raise RuntimeError("Stepwise pooling requires stepwise channel reducers.")
            z_red = self.stepwise_t1(z_t.transpose(1, 2)).transpose(1, 2)
            z_red = torch.relu(self.stepwise_c1(z_red))
            return z_red.mean(dim=1)
        return z_t.mean(dim=1)

    def forward(self, z_t: torch.Tensor) -> torch.Tensor:
        if self.branch_type == "mlp":
            if self.mlp is None:
                raise RuntimeError("MLP branch is not initialized.")
            b, t, d = z_t.shape
            return self.mlp(z_t.reshape(b, t * d))
        if self.tcn is None or self.proj is None:
            raise RuntimeError("TCN branch is not initialized.")
        return self.proj(self._pool_t(self.tcn(z_t)))


# ---------------------------------------------------------------------------
# Subject map
# ---------------------------------------------------------------------------


class SubjectMap(nn.Module):
    """Per-subject map on the channel dimension (linear or small MLP per subject).

    Square MLP maps can use ``residual=True`` so the block starts near identity:
    ``y = x + MLP(x)`` with the last linear near zero (+ optional tiny noise).
    That keeps a wide hidden width (e.g. 640) without scrambling channels at init.
    """

    def __init__(
        self,
        n_subjects: int,
        C: int,
        hidden_dims: list | None = None,
        output_dim: int | None = None,
        dropout: float = 0.0,
        identity_noise: float = 0.1,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.n_subjects = n_subjects
        self.C = C
        self.out_dim = int(output_dim) if output_dim is not None else C
        self.identity_noise = float(identity_noise)
        hd = list(hidden_dims) if hidden_dims is not None else []
        self._is_linear_only = len(hd) == 0
        self._square_identity_init = self._is_linear_only and self.out_dim == C
        self.residual = bool(residual) and (self.out_dim == C) and (not self._is_linear_only)
        if residual and not self.residual:
            raise ValueError(
                "SubjectMap residual=True requires square MLP maps "
                f"(C={C}, out_dim={self.out_dim}, hidden_dims={hd})"
            )
        self.maps = nn.ModuleList()
        for _ in range(n_subjects):
            if self._is_linear_only:
                self.maps.append(nn.Linear(C, self.out_dim, bias=True))
            else:
                dims = [C] + hd + [self.out_dim]
                layers: list[nn.Module] = []
                for i in range(len(dims) - 1):
                    layers.append(nn.Linear(dims[i], dims[i + 1], bias=True))
                    if i < len(dims) - 2:
                        layers.append(nn.GELU())
                        if dropout > 0:
                            layers.append(nn.Dropout(dropout))
                self.maps.append(nn.Sequential(*layers))
        self._init_weights()

    def slot_parameters(self, subject_slot: int) -> list[nn.Parameter]:
        return list(self.maps[int(subject_slot)].parameters())

    def _init_weights(self) -> None:
        for m in self.maps:
            if self._square_identity_init:
                lin = m
                noise = float(self.identity_noise)
                with torch.no_grad():
                    if noise <= 0.0:
                        lin.weight.copy_(torch.eye(self.C))
                    else:
                        lin.weight.copy_(
                            torch.eye(self.C) * 0.9 + torch.randn(self.C, self.C) * noise
                        )
                nn.init.zeros_(lin.bias)
            elif self._is_linear_only:
                lin = m
                nn.init.xavier_uniform_(lin.weight, gain=0.5)
                nn.init.zeros_(lin.bias)
            elif self.residual:
                linears = [layer for layer in m if isinstance(layer, nn.Linear)]
                for layer in linears[:-1]:
                    nn.init.xavier_uniform_(layer.weight, gain=0.1)
                    nn.init.zeros_(layer.bias)
                last = linears[-1]
                nn.init.zeros_(last.bias)
                noise = float(self.identity_noise)
                with torch.no_grad():
                    if noise <= 0.0:
                        last.weight.zero_()
                    else:
                        last.weight.normal_(0.0, noise)
            else:
                for layer in m:
                    if isinstance(layer, nn.Linear):
                        nn.init.xavier_uniform_(layer.weight, gain=0.5)
                        nn.init.zeros_(layer.bias)

    def forward(self, emg: torch.Tensor, subject_idx: torch.Tensor) -> torch.Tensor:
        b, w, _ = emg.shape
        out = emg.new_zeros((b, w, self.out_dim))
        for s in subject_idx.unique().tolist():
            mask = subject_idx == s
            y = self.maps[s](emg[mask])
            out[mask] = emg[mask] + y if self.residual else y
        return out

__all__ = [
    "mlp",
    "funnel_mlp",
    "TCN",
    "MultibandTemporalConv",
    "LatentBranchEncoder",
    "SubjectMap",
]
