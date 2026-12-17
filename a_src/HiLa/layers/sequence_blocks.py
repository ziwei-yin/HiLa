"""Neural blocks for HiLa: MLP stacks, dilated TCNs, latent-branch encoders, subject maps.

Sections: **MLP** (``mlp``, funnel widths), **TCN** (causal conv stack, residual TCN),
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


_mlp_progress = funnel_mlp

# ---------------------------------------------------------------------------
# TCN
# ---------------------------------------------------------------------------


def _causal_pad_1d(x: torch.Tensor, pad: int) -> torch.Tensor:
    if pad <= 0:
        return x
    return F.pad(x, (pad, 0))


class CausalConv1d(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: list | None = None,
        strides: list | None = None,
        kernel_sizes: list | None = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim is None:
            hidden_dim = []
        if strides is None:
            strides = [3]
        if kernel_sizes is None:
            kernel_sizes = [3]
        self.dims = [in_dim, *hidden_dim, out_dim]
        self.num_layers = len(self.dims) - 1
        if len(strides) != self.num_layers:
            raise ValueError(f"Number of strides must match number of layers: {len(strides)} != {self.num_layers}")
        if len(kernel_sizes) != self.num_layers:
            raise ValueError(f"Number of kernel sizes must match number of layers: {len(kernel_sizes)} != {self.num_layers}")

        self.blocks = nn.ModuleList()
        for i in range(self.num_layers):
            self.blocks.append(
                nn.Conv1d(
                    in_channels=self.dims[i],
                    out_channels=self.dims[i + 1],
                    kernel_size=kernel_sizes[i],
                    stride=strides[i],
                    padding=0,
                    bias=bias,
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.transpose(x, 1, 2)
        for block in self.blocks:
            pad = block.kernel_size[0] - 1
            x = _causal_pad_1d(x, pad)
            x = block(x)
        return torch.transpose(x, 1, 2)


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


class stackedTCN(nn.Module):
    """Stacked TCN blocks for ``[B, T, C]``; params may be flat lists or lists-of-lists per stack."""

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
        if isinstance(kernel_sizes, list) and len(kernel_sizes) > 0 and isinstance(kernel_sizes[0], list):
            n_stack = len(kernel_sizes)
            k_list = kernel_sizes
            d_list = dilations if isinstance(dilations[0], list) else [dilations] * n_stack  # type: ignore[index]
            s_list = strides if isinstance(strides[0], list) else [strides] * n_stack  # type: ignore[index]
        else:
            n_stack = 1
            k_list = [kernel_sizes if kernel_sizes is not None else [3]]
            d_list = [dilations if dilations is not None else [1]]
            s_list = [strides if strides is not None else [1]]

        self.stacks = nn.ModuleList()
        for i in range(n_stack):
            curr_in = in_dim if i == 0 else out_dim
            self.stacks.append(
                TCN(
                    in_dim=curr_in,
                    out_dim=out_dim,
                    kernel_sizes=k_list[i],
                    dilations=d_list[i],
                    strides=s_list[i],
                    dropout=dropout,
                    causal=causal,
                    bias=bias,
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for stack in self.stacks:
            residual = x
            x = stack(x)
            if x.shape == residual.shape:
                x = x + residual
        return x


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


class SubjectMapTime(nn.Module):
    """Per-subject mix on time only. Same warp for every channel.

    Input ``[B, T, C]``. Residual bottleneck ``T → rank → T`` (GELU) applied
    on the time axis of each channel. Rank 16 is ~1.6k weights per subject.
    Last linear starts near zero so the block starts near identity.
    """

    def __init__(
        self,
        n_subjects: int,
        T: int,
        rank: int = 16,
        dropout: float = 0.2,
        identity_noise: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_subjects = int(n_subjects)
        self.T = int(T)
        self.rank = int(rank)
        if self.T <= 0 or self.rank <= 0:
            raise ValueError(f"SubjectMapTime needs T>0 and rank>0, got T={self.T} rank={self.rank}")
        self.maps = nn.ModuleList()
        for _ in range(self.n_subjects):
            parts: list[nn.Module] = [
                nn.Linear(self.T, self.rank, bias=True),
                nn.GELU(),
            ]
            if dropout > 0:
                parts.append(nn.Dropout(float(dropout)))
            parts.append(nn.Linear(self.rank, self.T, bias=True))
            self.maps.append(nn.Sequential(*parts))
        noise = float(identity_noise)
        for m in self.maps:
            linears = [layer for layer in m if isinstance(layer, nn.Linear)]
            nn.init.xavier_uniform_(linears[0].weight, gain=0.1)
            nn.init.zeros_(linears[0].bias)
            nn.init.zeros_(linears[1].bias)
            with torch.no_grad():
                if noise <= 0.0:
                    linears[1].weight.zero_()
                else:
                    linears[1].weight.normal_(0.0, noise)

    def slot_parameters(self, subject_slot: int) -> list[nn.Parameter]:
        return list(self.maps[int(subject_slot)].parameters())

    def forward(self, meg: torch.Tensor, subject_idx: torch.Tensor) -> torch.Tensor:
        if meg.ndim != 3 or meg.shape[1] != self.T:
            raise ValueError(f"SubjectMapTime expected [B,{self.T},C], got {tuple(meg.shape)}")
        out = meg.new_empty(meg.shape)
        for s in subject_idx.unique().tolist():
            mask = subject_idx == s
            x = meg[mask]
            n, t, c = x.shape
            xt = x.permute(0, 2, 1).reshape(n * c, t)
            delta = self.maps[int(s)](xt).reshape(n, c, t).permute(0, 2, 1)
            out[mask] = x + delta
        return out


class SubjectMapChannelTime(nn.Module):
    """Channel SubjectMap, then a small time SubjectMapTime. Separable, not flatten ``T*C``."""

    def __init__(
        self,
        n_subjects: int,
        T: int,
        C: int,
        hidden_dims: list | None = None,
        time_rank: int = 16,
        dropout: float = 0.2,
        identity_noise: float = 0.01,
        channel_residual: bool = False,
        skip_channel: bool = False,
        skip_time: bool = False,
    ) -> None:
        super().__init__()
        self.skip_channel = bool(skip_channel)
        self.skip_time = bool(skip_time)
        self.channel = SubjectMap(
            n_subjects,
            C,
            list(hidden_dims) if hidden_dims is not None else [],
            C,
            dropout,
            identity_noise=identity_noise,
            residual=bool(channel_residual),
        )
        self.time = SubjectMapTime(
            n_subjects,
            T=T,
            rank=time_rank,
            dropout=dropout,
            identity_noise=identity_noise,
        )
        self.maps = self.channel.maps

    def slot_parameters(self, subject_slot: int) -> list[nn.Parameter]:
        return self.channel.slot_parameters(subject_slot) + self.time.slot_parameters(subject_slot)

    def forward(self, meg: torch.Tensor, subject_idx: torch.Tensor) -> torch.Tensor:
        x = meg if self.skip_channel else self.channel(meg, subject_idx)
        return x if self.skip_time else self.time(x, subject_idx)


class SubjectFiLM(nn.Module):
    """Per-subject scale and shift on the last dim. Identity at init: γ=1, β=0.

    Works on ``[B, C]``, ``[B, T, C]``, or ``[B, T, K, C]``. The same γ, β apply
    at every time step (time-shared affine, not a per-t matrix).
    """

    def __init__(self, n_subjects: int, C: int) -> None:
        super().__init__()
        self.n_subjects = int(n_subjects)
        self.C = int(C)
        self.gamma = nn.ParameterList(
            [nn.Parameter(torch.ones(self.C)) for _ in range(self.n_subjects)]
        )
        self.beta = nn.ParameterList(
            [nn.Parameter(torch.zeros(self.C)) for _ in range(self.n_subjects)]
        )

    def slot_parameters(self, subject_slot: int) -> list[nn.Parameter]:
        s = int(subject_slot)
        return [self.gamma[s], self.beta[s]]

    def forward(self, x: torch.Tensor, subject_idx: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.C:
            raise ValueError(f"SubjectFiLM expected last dim C={self.C}, got {tuple(x.shape)}")
        if int(subject_idx.shape[0]) != int(x.shape[0]):
            raise ValueError(
                f"SubjectFiLM batch mismatch: x {tuple(x.shape)} vs idx {tuple(subject_idx.shape)}"
            )
        view = (1,) * (x.ndim - 1) + (self.C,)
        out = x.new_empty(x.shape)
        for s in subject_idx.unique().tolist():
            mask = subject_idx == s
            g = self.gamma[int(s)].view(view)
            b = self.beta[int(s)].view(view)
            out[mask] = x[mask] * g + b
        return out


class SubjectMapLoRA(nn.Module):
    """Per-subject channel-wise LoRA on ``[B, T, C]``: ``y = x + (x @ A.T) @ B.T + bias``.

    Each subject has ``A [r, C]``, ``B [C, r]``. ``B`` starts near zero so the block
    begins near identity (same role as residual SubjectMap init).
    """

    def __init__(
        self,
        n_subjects: int,
        C: int,
        rank: int = 16,
        output_dim: int | None = None,
        dropout: float = 0.0,
        identity_noise: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_subjects = int(n_subjects)
        self.C = int(C)
        self.rank = int(rank)
        self.out_dim = int(output_dim) if output_dim is not None else self.C
        if self.out_dim != self.C:
            raise ValueError(
                f"SubjectMapLoRA requires square maps (C={self.C}, out_dim={self.out_dim})"
            )
        if self.rank <= 0:
            raise ValueError(f"SubjectMapLoRA rank must be positive, got {self.rank}")
        self.identity_noise = float(identity_noise)
        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity()
        self.A = nn.ParameterList(
            [nn.Parameter(torch.empty(self.rank, self.C)) for _ in range(self.n_subjects)]
        )
        self.B = nn.ParameterList(
            [nn.Parameter(torch.empty(self.C, self.rank)) for _ in range(self.n_subjects)]
        )
        self.bias = nn.ParameterList(
            [nn.Parameter(torch.zeros(self.C)) for _ in range(self.n_subjects)]
        )
        self._init_weights()

    def _init_weights(self) -> None:
        noise = float(self.identity_noise)
        for a, b in zip(self.A, self.B, strict=True):
            with torch.no_grad():
                if noise <= 0.0:
                    a.zero_()
                else:
                    a.normal_(0.0, noise)
                b.zero_()

    def forward(self, emg: torch.Tensor, subject_idx: torch.Tensor) -> torch.Tensor:
        b, w, c = emg.shape
        if c != self.C:
            raise ValueError(f"SubjectMapLoRA expected C={self.C}, got {c}")
        out = emg.new_zeros((b, w, self.out_dim))
        for s in subject_idx.unique().tolist():
            mask = subject_idx == s
            x = emg[mask]
            h = torch.matmul(x, self.A[s].T)
            h = self.dropout(h)
            delta = torch.matmul(h, self.B[s].T) + self.bias[s]
            out[mask] = x + delta
        return out


class SubjectMapLoRACayley(nn.Module):
    """Per-subject LoRA residual then Cayley rotation on ``[B, T, C]``.

    ``y = (x + (x @ A.T) @ B.T + bias) @ R.T``

    LoRA handles low-rank linear warp; ``R`` is orthogonal (rank-``rotation_rank`` Cayley).
    Both start near identity.
    """

    def __init__(
        self,
        n_subjects: int,
        C: int,
        lora_rank: int = 32,
        rotation_rank: int = 32,
        dropout: float = 0.0,
        identity_noise: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_subjects = int(n_subjects)
        self.C = int(C)
        self.lora_rank = int(lora_rank)
        self.rotation_rank = int(rotation_rank)
        if self.lora_rank <= 0 or self.rotation_rank <= 0:
            raise ValueError("lora_rank and rotation_rank must be positive")
        self.identity_noise = float(identity_noise)
        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity()
        self.lora_A = nn.ParameterList(
            [nn.Parameter(torch.empty(self.lora_rank, self.C)) for _ in range(self.n_subjects)]
        )
        self.lora_B = nn.ParameterList(
            [nn.Parameter(torch.empty(self.C, self.lora_rank)) for _ in range(self.n_subjects)]
        )
        self.bias = nn.ParameterList(
            [nn.Parameter(torch.zeros(self.C)) for _ in range(self.n_subjects)]
        )
        self.rot_A = nn.ParameterList(
            [nn.Parameter(torch.empty(self.rotation_rank, self.C)) for _ in range(self.n_subjects)]
        )
        self.rot_B = nn.ParameterList(
            [nn.Parameter(torch.empty(self.rotation_rank, self.C)) for _ in range(self.n_subjects)]
        )
        self._init_weights()

    def _init_weights(self) -> None:
        noise = float(self.identity_noise)
        for a, b in zip(self.lora_A, self.lora_B, strict=True):
            with torch.no_grad():
                if noise <= 0.0:
                    a.zero_()
                else:
                    a.normal_(0.0, noise)
                b.zero_()
        for a, b in zip(self.rot_A, self.rot_B, strict=True):
            with torch.no_grad():
                if noise <= 0.0:
                    a.zero_()
                else:
                    a.normal_(0.0, noise)
                b.zero_()

    def _rotation_matrix(self, slot: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        a = self.rot_A[int(slot)]
        b = self.rot_B[int(slot)]
        s = a.T @ b - b.T @ a
        eye = torch.eye(self.C, device=device, dtype=dtype)
        return torch.linalg.solve(eye + s, eye - s)

    def forward(self, emg: torch.Tensor, subject_idx: torch.Tensor) -> torch.Tensor:
        if emg.ndim != 3 or emg.shape[2] != self.C:
            raise ValueError(f"SubjectMapLoRACayley expected [B,T,{self.C}], got {tuple(emg.shape)}")
        out = emg.new_zeros(emg.shape)
        for s in subject_idx.unique().tolist():
            mask = subject_idx == s
            x = emg[mask]
            h = torch.matmul(x, self.lora_A[s].T)
            h = self.dropout(h)
            x_lora = x + torch.matmul(h, self.lora_B[s].T) + self.bias[s]
            r = self._rotation_matrix(int(s), device=x.device, dtype=x.dtype)
            out[mask] = torch.matmul(x_lora, r.T)
        return out


class SubjectMapCayleyLoRA(nn.Module):
    """Per-subject Cayley rotation then LoRA residual on ``[B, T, C]``.

    ``y = (x @ R.T) + ((x @ R.T) @ A.T) @ B.T + bias``

    ``R`` is orthogonal (rank-``rotation_rank`` Cayley); LoRA warps the rotated space.
    Both start near identity.
    """

    def __init__(
        self,
        n_subjects: int,
        C: int,
        lora_rank: int = 32,
        rotation_rank: int = 32,
        dropout: float = 0.0,
        identity_noise: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_subjects = int(n_subjects)
        self.C = int(C)
        self.lora_rank = int(lora_rank)
        self.rotation_rank = int(rotation_rank)
        if self.lora_rank <= 0 or self.rotation_rank <= 0:
            raise ValueError("lora_rank and rotation_rank must be positive")
        self.identity_noise = float(identity_noise)
        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity()
        self.lora_A = nn.ParameterList(
            [nn.Parameter(torch.empty(self.lora_rank, self.C)) for _ in range(self.n_subjects)]
        )
        self.lora_B = nn.ParameterList(
            [nn.Parameter(torch.empty(self.C, self.lora_rank)) for _ in range(self.n_subjects)]
        )
        self.bias = nn.ParameterList(
            [nn.Parameter(torch.zeros(self.C)) for _ in range(self.n_subjects)]
        )
        self.rot_A = nn.ParameterList(
            [nn.Parameter(torch.empty(self.rotation_rank, self.C)) for _ in range(self.n_subjects)]
        )
        self.rot_B = nn.ParameterList(
            [nn.Parameter(torch.empty(self.rotation_rank, self.C)) for _ in range(self.n_subjects)]
        )
        self._init_weights()

    def _init_weights(self) -> None:
        noise = float(self.identity_noise)
        for a, b in zip(self.lora_A, self.lora_B, strict=True):
            with torch.no_grad():
                if noise <= 0.0:
                    a.zero_()
                else:
                    a.normal_(0.0, noise)
                b.zero_()
        for a, b in zip(self.rot_A, self.rot_B, strict=True):
            with torch.no_grad():
                if noise <= 0.0:
                    a.zero_()
                else:
                    a.normal_(0.0, noise)
                b.zero_()

    def _rotation_matrix(self, slot: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        a = self.rot_A[int(slot)]
        b = self.rot_B[int(slot)]
        s = a.T @ b - b.T @ a
        eye = torch.eye(self.C, device=device, dtype=dtype)
        return torch.linalg.solve(eye + s, eye - s)

    def forward(self, emg: torch.Tensor, subject_idx: torch.Tensor) -> torch.Tensor:
        if emg.ndim != 3 or emg.shape[2] != self.C:
            raise ValueError(f"SubjectMapCayleyLoRA expected [B,T,{self.C}], got {tuple(emg.shape)}")
        out = emg.new_zeros(emg.shape)
        for s in subject_idx.unique().tolist():
            mask = subject_idx == s
            x = emg[mask]
            r = self._rotation_matrix(int(s), device=x.device, dtype=x.dtype)
            x_rot = torch.matmul(x, r.T)
            h = torch.matmul(x_rot, self.lora_A[s].T)
            h = self.dropout(h)
            out[mask] = x_rot + torch.matmul(h, self.lora_B[s].T) + self.bias[s]
        return out


class SubjectMapStructured(nn.Module):
    """Per-subject structured map: scale, rotation (Cayley), shift (composable ablations).

    Row-vector channels ``[B,T,C]``. Active transform (when all enabled)::

        y = (gamma * x) @ R.T + bias

    ``kind`` selects which factors are trainable: ``shift``, ``scale``, ``shift_scale``,
    ``rotation``, ``rotation_shift`` (R then bias), ``affine`` / ``rotation_affine`` (all three).
    """

    _VALID_KINDS = frozenset({
        "shift",
        "scale",
        "shift_scale",
        "rotation",
        "rotation_shift",
        "affine",
        "rotation_affine",
    })

    def __init__(
        self,
        n_subjects: int,
        C: int,
        kind: str = "affine",
        rank: int = 32,
        identity_noise: float = 0.01,
    ) -> None:
        super().__init__()
        kind_n = str(kind).strip().lower()
        if kind_n == "rotation_affine":
            kind_n = "affine"
        if kind_n not in self._VALID_KINDS:
            raise ValueError(f"SubjectMapStructured kind must be one of {sorted(self._VALID_KINDS)}, got {kind!r}")
        self.kind = kind_n
        self.n_subjects = int(n_subjects)
        self.C = int(C)
        self.rank = int(rank)
        self.use_shift = kind_n in {"shift", "shift_scale", "rotation_shift", "affine"}
        self.use_scale = kind_n in {"scale", "shift_scale", "affine"}
        self.use_rotation = kind_n in {"rotation", "rotation_shift", "affine"}
        if self.use_rotation and self.rank <= 0:
            raise ValueError(f"rotation kinds require rank > 0, got {self.rank}")

        if self.use_shift:
            self.bias = nn.Parameter(torch.zeros(self.n_subjects, self.C))
        else:
            self.register_parameter("bias", None)

        if self.use_scale:
            self.log_gamma = nn.Parameter(torch.zeros(self.n_subjects, self.C))
        else:
            self.register_parameter("log_gamma", None)

        if self.use_rotation:
            self.rot_A = nn.ParameterList(
                [nn.Parameter(torch.empty(self.rank, self.C)) for _ in range(self.n_subjects)]
            )
            self.rot_B = nn.ParameterList(
                [nn.Parameter(torch.empty(self.rank, self.C)) for _ in range(self.n_subjects)]
            )
            self._init_rotation(float(identity_noise))
        else:
            self.rot_A = None
            self.rot_B = None

    def _init_rotation(self, noise: float) -> None:
        assert self.rot_A is not None and self.rot_B is not None
        for a, b in zip(self.rot_A, self.rot_B, strict=True):
            with torch.no_grad():
                if noise <= 0.0:
                    a.zero_()
                else:
                    a.normal_(0.0, noise)
                b.zero_()

    def _rotation_matrix(self, slot: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        assert self.rot_A is not None and self.rot_B is not None
        a = self.rot_A[int(slot)]
        b = self.rot_B[int(slot)]
        s = a.T @ b - b.T @ a
        eye = torch.eye(self.C, device=device, dtype=dtype)
        return torch.linalg.solve(eye + s, eye - s)

    def forward(self, meg: torch.Tensor, subject_idx: torch.Tensor) -> torch.Tensor:
        if meg.ndim != 3 or meg.shape[2] != self.C:
            raise ValueError(f"SubjectMapStructured expected [B,T,{self.C}], got {tuple(meg.shape)}")
        out = meg.new_zeros(meg.shape)
        for s in subject_idx.unique().tolist():
            mask = subject_idx == s
            x = meg[mask]
            y = x
            if self.use_scale:
                gamma = torch.exp(self.log_gamma[int(s)]).view(1, 1, self.C)
                y = y * gamma
            if self.use_rotation:
                r = self._rotation_matrix(int(s), device=y.device, dtype=y.dtype)
                y = torch.matmul(y, r.T)
            if self.use_shift:
                y = y + self.bias[int(s)].view(1, 1, self.C)
            out[mask] = y
        return out


__all__ = [
    "mlp",
    "funnel_mlp",
    "_mlp_progress",
    "CausalConv1d",
    "TCN",
    "stackedTCN",
    "MultibandTemporalConv",
    "LatentBranchEncoder",
    "SubjectMap",
    "SubjectMapLoRA",
    "SubjectMapLoRACayley",
    "SubjectMapCayleyLoRA",
    "SubjectMapStructured",
]
