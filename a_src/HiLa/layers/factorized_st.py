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


class FactorizedST3Block(nn.Module):
    """Axial block over feature-channel, band-latent, then time.

    Input layout ``[B, T, P, C, D]`` where ``C`` is the mixer feature axis
    (same ``C`` as info5 tokens ``[B,T,P,C]``), ``P`` is band×latent tokens.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        dropout: float,
        skip_channel: bool = False,
        skip_band: bool = False,
        skip_temporal: bool = False,
    ) -> None:
        super().__init__()
        self.skip_channel = bool(skip_channel)
        self.skip_band = bool(skip_band)
        self.skip_temporal = bool(skip_temporal)
        # Keep old attribute names for smoke tests / logging.
        self.skip_sensor = self.skip_channel
        layer_kwargs = dict(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.channel = nn.TransformerEncoderLayer(**layer_kwargs)
        self.band = nn.TransformerEncoderLayer(**layer_kwargs)
        self.temporal = nn.TransformerEncoderLayer(**layer_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, P, C, D] -> [B, T, P, C, D]."""
        b, t, p, c, d = x.shape
        if not self.skip_channel:
            xc = x.reshape(b * t * p, c, d)
            xc = self.channel(xc)
            x = xc.reshape(b, t, p, c, d)
        if not self.skip_band:
            xb = x.permute(0, 1, 3, 2, 4).reshape(b * t * c, p, d)
            xb = self.band(xb)
            x = xb.reshape(b, t, c, p, d).permute(0, 1, 3, 2, 4)
        if not self.skip_temporal:
            xt = x.permute(0, 2, 3, 1, 4).reshape(b * p * c, t, d)
            xt = self.temporal(xt)
            x = xt.reshape(b, p, c, t, d).permute(0, 3, 1, 2, 4)
        return x


class FactorizedST3Encoder(nn.Module):
    """ST-only upgrade on info5 tokens: ``[B,T,P,C]`` -> attend C, then P, then T."""

    def __init__(
        self,
        d_model: int,
        n_band_tokens: int,
        n_channels: int,
        in_channels: int | None = None,
        n_blocks: int = 2,
        n_heads: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_time: int = 64,
        use_time_embed: bool = True,
        embed_init_std: float = 0.02,
        skip_channel: bool = False,
        skip_band: bool = False,
        skip_temporal: bool = False,
        # Backward-compatible aliases from the sensor-patch pilot.
        n_sensors: int | None = None,
        skip_sensor: bool | None = None,
    ) -> None:
        super().__init__()
        if n_sensors is not None:
            n_channels = int(n_sensors)
        if skip_sensor is not None:
            skip_channel = bool(skip_sensor)
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_band_tokens = int(n_band_tokens)
        self.n_channels = int(n_channels)
        self.in_channels = int(self.n_channels if in_channels is None else in_channels)
        self.n_sensors = self.n_channels  # alias
        self.use_time_embed = bool(use_time_embed)
        self.channel_mix = (
            nn.Linear(self.in_channels, self.n_channels)
            if self.in_channels != self.n_channels
            else None
        )
        self.in_proj = nn.Linear(1, self.d_model)
        self.band_embed = nn.Embedding(self.n_band_tokens, self.d_model)
        self.channel_embed = nn.Embedding(self.n_channels, self.d_model)
        self.sensor_embed = self.channel_embed  # alias
        self.time_embed = nn.Embedding(int(max_time), self.d_model) if self.use_time_embed else None
        embed_std = float(embed_init_std)
        if embed_std <= 0:
            nn.init.zeros_(self.band_embed.weight)
            nn.init.zeros_(self.channel_embed.weight)
            if self.time_embed is not None:
                nn.init.zeros_(self.time_embed.weight)
        else:
            nn.init.normal_(self.band_embed.weight, mean=0.0, std=embed_std)
            nn.init.normal_(self.channel_embed.weight, mean=0.0, std=embed_std)
            if self.time_embed is not None:
                nn.init.normal_(self.time_embed.weight, mean=0.0, std=embed_std)
        self.blocks = nn.ModuleList(
            [
                FactorizedST3Block(
                    d_model=self.d_model,
                    n_heads=n_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    skip_channel=bool(skip_channel),
                    skip_band=bool(skip_band),
                    skip_temporal=bool(skip_temporal),
                )
                for _ in range(int(n_blocks))
            ]
        )
        self.norm = nn.LayerNorm(self.d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [B, T, P, in_channels] -> [B, T, P, n_channels, d_model]."""
        if tokens.ndim != 4:
            raise ValueError(f"Expected tokens [B,T,P,C], got {tuple(tokens.shape)}")
        b, t, p, c = tokens.shape
        if p != self.n_band_tokens:
            raise ValueError(f"Expected P={self.n_band_tokens}, got {p}")
        if c != self.in_channels:
            raise ValueError(f"Expected C={self.in_channels}, got {c}")
        if self.channel_mix is not None:
            tokens = self.channel_mix(tokens)
            c = tokens.shape[-1]
        x = self.in_proj(tokens.unsqueeze(-1))
        band_ids = torch.arange(p, device=tokens.device)
        channel_ids = torch.arange(c, device=tokens.device)
        x = x + self.band_embed(band_ids).view(1, 1, p, 1, self.d_model)
        x = x + self.channel_embed(channel_ids).view(1, 1, 1, c, self.d_model)
        if self.time_embed is not None:
            if t > self.time_embed.num_embeddings:
                raise ValueError(
                    f"T={t} exceeds max_time={self.time_embed.num_embeddings}; raise attention.max_time."
                )
            time_ids = torch.arange(t, device=tokens.device)
            x = x + self.time_embed(time_ids).view(1, t, 1, 1, self.d_model)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class GridChannelEncoder(nn.Module):
    """40 channel tokens. Each token vector is the flattened time x band grid.

    Input ``[B, T, P, in_channels]`` is mixed to ``n_channels``, then viewed as
    ``[B, n_channels, T*P]``. Attention runs over the ``n_channels`` tokens.
    The vector length stays ``T*P``. There is no Linear from that length down.
    """

    def __init__(
        self,
        in_channels: int,
        n_channels: int,
        grid_len: int,
        n_blocks: int = 2,
        n_heads: int = 5,
        dim_feedforward: int = 1500,
        dropout: float = 0.1,
        embed_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.n_channels = int(n_channels)
        self.grid_len = int(grid_len)
        self.d_model = self.grid_len
        if self.d_model % int(n_heads) != 0:
            raise ValueError(f"grid_len={self.d_model} must be divisible by n_heads={n_heads}")
        self.channel_mix = nn.Linear(self.in_channels, self.n_channels)
        self.channel_embed = nn.Embedding(self.n_channels, self.d_model)
        embed_std = float(embed_init_std)
        if embed_std <= 0:
            nn.init.zeros_(self.channel_embed.weight)
        else:
            nn.init.normal_(self.channel_embed.weight, mean=0.0, std=embed_std)
        layer_kwargs = dict(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.ModuleList(
            [nn.TransformerEncoderLayer(**layer_kwargs) for _ in range(int(n_blocks))]
        )
        self.norm = nn.LayerNorm(self.d_model)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, int]:
        """tokens: [B, T, P, in_channels] -> ([B, n_channels, T*P], T)."""
        if tokens.ndim != 4:
            raise ValueError(f"Expected tokens [B,T,P,C], got {tuple(tokens.shape)}")
        b, t, p, c = tokens.shape
        if c != self.in_channels:
            raise ValueError(f"Expected C={self.in_channels}, got {c}")
        if t * p != self.grid_len:
            raise ValueError(f"Expected T*P={self.grid_len}, got {t}*{p}")
        x = self.channel_mix(tokens)
        x = x.permute(0, 3, 1, 2).reshape(b, self.n_channels, self.grid_len)
        ids = torch.arange(self.n_channels, device=tokens.device)
        x = x + self.channel_embed(ids).view(1, self.n_channels, self.d_model)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x), t


def _softmax_pool(x: torch.Tensor, score: nn.Linear) -> torch.Tensor:
    """x: [N, S, D] -> [N, K, D], K = score.out_features."""
    weights = torch.softmax(score(x), dim=1)
    return torch.einsum("nsk,nsd->nkd", weights, x)


class AxisSqueezeEncoder(nn.Module):
    """Attend an axis, then shorten it, for band, time, and channel.

    ``[B, 25, 15, 96]`` -> mix to 40 -> band 15→8 -> time 25→12 ->
    40 tokens with vector 12×8 -> channel 40→16 -> ``[B, 12, 8, 16]``.
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int = 40,
        n_band: int = 15,
        n_time: int = 25,
        n_band_out: int = 8,
        n_time_out: int = 12,
        n_channel_out: int = 16,
        n_heads: int = 4,
        dim_feedforward: int = 160,
        dropout: float = 0.1,
        embed_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.n_band = int(n_band)
        self.n_time = int(n_time)
        self.n_band_out = int(n_band_out)
        self.n_time_out = int(n_time_out)
        self.n_channel_out = int(n_channel_out)
        self.out_dim = self.n_channel_out
        grid_len = self.n_time_out * self.n_band_out
        if self.d_model % int(n_heads) != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={n_heads}")
        if grid_len % int(n_heads) != 0:
            raise ValueError(f"time_out*band_out={grid_len} must be divisible by n_heads={n_heads}")
        self.channel_mix = nn.Linear(self.in_channels, self.d_model)
        self.band_embed = nn.Embedding(self.n_band, self.d_model)
        self.time_embed = nn.Embedding(self.n_time, self.d_model)
        self.channel_embed = nn.Embedding(self.d_model, grid_len)
        embed_std = float(embed_init_std)
        for emb in (self.band_embed, self.time_embed, self.channel_embed):
            if embed_std <= 0:
                nn.init.zeros_(emb.weight)
            else:
                nn.init.normal_(emb.weight, mean=0.0, std=embed_std)
        layer = dict(
            nhead=int(n_heads),
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )
        self.band_attn = nn.TransformerEncoderLayer(
            d_model=self.d_model, dim_feedforward=int(dim_feedforward), **layer
        )
        self.time_attn = nn.TransformerEncoderLayer(
            d_model=self.d_model, dim_feedforward=int(dim_feedforward), **layer
        )
        self.channel_attn = nn.TransformerEncoderLayer(
            d_model=grid_len, dim_feedforward=int(grid_len * 4), **layer
        )
        self.band_score = nn.Linear(self.d_model, self.n_band_out)
        self.time_score = nn.Linear(self.d_model, self.n_time_out)
        self.channel_score = nn.Linear(grid_len, self.n_channel_out)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [B, T, P, C] -> [B, time_out, band_out, channel_out]."""
        if tokens.ndim != 4:
            raise ValueError(f"Expected tokens [B,T,P,C], got {tuple(tokens.shape)}")
        b, t, p, c = tokens.shape
        if t != self.n_time or p != self.n_band or c != self.in_channels:
            raise ValueError(
                f"Expected [B,{self.n_time},{self.n_band},{self.in_channels}], got {tuple(tokens.shape)}"
            )
        x = self.channel_mix(tokens)
        band_ids = torch.arange(p, device=tokens.device)
        time_ids = torch.arange(t, device=tokens.device)
        x = x + self.band_embed(band_ids).view(1, 1, p, self.d_model)
        x = x + self.time_embed(time_ids).view(1, t, 1, self.d_model)
        x = self.drop(x)

        xb = x.reshape(b * t, p, self.d_model)
        xb = self.band_attn(xb)
        xb = _softmax_pool(xb, self.band_score)
        x = xb.reshape(b, t, self.n_band_out, self.d_model)

        xt = x.permute(0, 2, 1, 3).reshape(b * self.n_band_out, t, self.d_model)
        xt = self.time_attn(xt)
        xt = _softmax_pool(xt, self.time_score)
        x = xt.reshape(b, self.n_band_out, self.n_time_out, self.d_model).permute(0, 2, 1, 3)

        grid = self.n_time_out * self.n_band_out
        xc = x.permute(0, 3, 1, 2).reshape(b, self.d_model, grid)
        chan_ids = torch.arange(self.d_model, device=tokens.device)
        xc = xc + self.channel_embed(chan_ids).view(1, self.d_model, grid)
        xc = self.channel_attn(xc)
        xc = _softmax_pool(xc, self.channel_score)
        return xc.reshape(b, self.n_channel_out, self.n_time_out, self.n_band_out).permute(0, 2, 3, 1)


class ThreeAxisEncoder(nn.Module):
    """Three attentions, no axis shortening.

    ``[B, 25, 15, 96]`` -> ``Linear(96→40)`` -> attend axes in ``axis_order``
    (default band→time→channel) -> ``[B, 25, 15, 40]``.
    """

    _VALID_AXES = ("band", "time", "channel")

    def __init__(
        self,
        in_channels: int,
        d_model: int = 40,
        n_band: int = 15,
        n_time: int = 25,
        n_heads: int = 4,
        channel_heads: int = 5,
        dim_feedforward: int = 160,
        dropout: float = 0.1,
        embed_init_std: float = 0.02,
        skip_band: bool = False,
        skip_time: bool = False,
        skip_channel: bool = False,
        axis_order: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.n_band = int(n_band)
        self.n_time = int(n_time)
        self.skip_band = bool(skip_band)
        self.skip_time = bool(skip_time)
        self.skip_channel = bool(skip_channel)
        order = list(axis_order) if axis_order is not None else ["band", "time", "channel"]
        order = [str(a).strip().lower() for a in order]
        if sorted(order) != sorted(self._VALID_AXES):
            raise ValueError(
                f"axis_order must be a permutation of {self._VALID_AXES}, got {order}"
            )
        self.axis_order = tuple(order)
        self.grid_len = self.n_time * self.n_band
        if self.d_model % int(n_heads) != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={n_heads}")
        if self.grid_len % int(channel_heads) != 0:
            raise ValueError(
                f"T*P={self.grid_len} must be divisible by channel_heads={channel_heads}"
            )
        self.channel_mix = nn.Linear(self.in_channels, self.d_model)
        self.band_embed = nn.Embedding(self.n_band, self.d_model)
        self.time_embed = nn.Embedding(self.n_time, self.d_model)
        self.channel_embed = nn.Embedding(self.d_model, self.grid_len)
        embed_std = float(embed_init_std)
        for emb in (self.band_embed, self.time_embed, self.channel_embed):
            if embed_std <= 0:
                nn.init.zeros_(emb.weight)
            else:
                nn.init.normal_(emb.weight, mean=0.0, std=embed_std)
        common = dict(dropout=float(dropout), batch_first=True, norm_first=True)
        self.band_attn = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(dim_feedforward),
            **common,
        )
        self.time_attn = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(dim_feedforward),
            **common,
        )
        self.channel_attn = nn.TransformerEncoderLayer(
            d_model=self.grid_len,
            nhead=int(channel_heads),
            dim_feedforward=int(self.grid_len * 4),
            **common,
        )
        self.drop = nn.Dropout(float(dropout))

    def _apply_band(self, x: torch.Tensor, b: int, t: int, p: int) -> torch.Tensor:
        xb = x.reshape(b * t, p, self.d_model)
        xb = self.band_attn(xb)
        return xb.reshape(b, t, p, self.d_model)

    def _apply_time(self, x: torch.Tensor, b: int, t: int, p: int) -> torch.Tensor:
        xt = x.permute(0, 2, 1, 3).reshape(b * p, t, self.d_model)
        xt = self.time_attn(xt)
        return xt.reshape(b, p, t, self.d_model).permute(0, 2, 1, 3)

    def _apply_channel(self, x: torch.Tensor, b: int, t: int, p: int) -> torch.Tensor:
        xc = x.permute(0, 3, 1, 2).reshape(b, self.d_model, self.grid_len)
        chan_ids = torch.arange(self.d_model, device=x.device)
        xc = xc + self.channel_embed(chan_ids).view(1, self.d_model, self.grid_len)
        xc = self.channel_attn(xc)
        return xc.reshape(b, self.d_model, t, p).permute(0, 2, 3, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [B, T, P, C] -> [B, T, P, d_model]."""
        if tokens.ndim != 4:
            raise ValueError(f"Expected tokens [B,T,P,C], got {tuple(tokens.shape)}")
        b, t, p, c = tokens.shape
        if t != self.n_time or p != self.n_band or c != self.in_channels:
            raise ValueError(
                f"Expected [B,{self.n_time},{self.n_band},{self.in_channels}], got {tuple(tokens.shape)}"
            )
        x = self.channel_mix(tokens)
        band_ids = torch.arange(p, device=tokens.device)
        time_ids = torch.arange(t, device=tokens.device)
        x = x + self.band_embed(band_ids).view(1, 1, p, self.d_model)
        x = x + self.time_embed(time_ids).view(1, t, 1, self.d_model)
        x = self.drop(x)

        for axis in self.axis_order:
            if axis == "band" and not self.skip_band:
                x = self._apply_band(x, b, t, p)
            elif axis == "time" and not self.skip_time:
                x = self._apply_time(x, b, t, p)
            elif axis == "channel" and not self.skip_channel:
                x = self._apply_channel(x, b, t, p)
        return x


class _AxisTokenMlp(nn.Module):
    """Pre-norm MLP that mixes one axis. Weights are shared across the other axes."""

    def __init__(self, n_tokens: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(n_tokens))
        self.fc1 = nn.Linear(int(n_tokens), int(hidden))
        self.fc2 = nn.Linear(int(hidden), int(n_tokens))
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.fc2(self.act(self.fc1(self.norm(x))))
        return x + self.drop(y)


class AxisMlpMixer(nn.Module):
    """Three MLP mixers, no attention.

    ``[B, 25, 15, 96]`` -> ``Linear(96→40)`` -> mix 15 bands -> mix 25 times
    -> mix 40 channels -> ``[B, 25, 15, 40]``.
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int = 40,
        n_band: int = 15,
        n_time: int = 25,
        expansion: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.n_band = int(n_band)
        self.n_time = int(n_time)
        expansion = int(expansion)
        self.proj = nn.Linear(self.in_channels, self.d_model)
        self.band_mlp = _AxisTokenMlp(self.n_band, expansion * self.n_band, dropout)
        self.time_mlp = _AxisTokenMlp(self.n_time, expansion * self.n_time, dropout)
        self.channel_mlp = _AxisTokenMlp(self.d_model, expansion * self.d_model, dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [B, T, P, C] -> [B, T, P, d_model]."""
        if tokens.ndim != 4:
            raise ValueError(f"Expected tokens [B,T,P,C], got {tuple(tokens.shape)}")
        b, t, p, c = tokens.shape
        if t != self.n_time or p != self.n_band or c != self.in_channels:
            raise ValueError(
                f"Expected [B,{self.n_time},{self.n_band},{self.in_channels}], got {tuple(tokens.shape)}"
            )
        x = self.proj(tokens)
        x = self.band_mlp(x.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)
        x = self.time_mlp(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.channel_mlp(x)


class AxisMlpBandAttn(nn.Module):
    """Band attention, time MLP, channel MLP.

    ``[B, 25, 15, 96]`` -> ``Linear(96→40)`` -> attend 15 bands -> mix 25 times
    -> mix 40 channels -> ``[B, 25, 15, 40]``.
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int = 40,
        n_band: int = 15,
        n_time: int = 25,
        n_heads: int = 4,
        dim_feedforward: int = 160,
        expansion: int = 4,
        dropout: float = 0.1,
        embed_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.n_band = int(n_band)
        self.n_time = int(n_time)
        if self.d_model % int(n_heads) != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={n_heads}")
        expansion = int(expansion)
        self.proj = nn.Linear(self.in_channels, self.d_model)
        self.time_mlp = _AxisTokenMlp(self.n_time, expansion * self.n_time, dropout)
        self.channel_mlp = _AxisTokenMlp(self.d_model, expansion * self.d_model, dropout)
        self.band_embed = nn.Embedding(self.n_band, self.d_model)
        embed_std = float(embed_init_std)
        if embed_std <= 0:
            nn.init.zeros_(self.band_embed.weight)
        else:
            nn.init.normal_(self.band_embed.weight, mean=0.0, std=embed_std)
        self.band_attn = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [B, T, P, C] -> [B, T, P, d_model]."""
        if tokens.ndim != 4:
            raise ValueError(f"Expected tokens [B,T,P,C], got {tuple(tokens.shape)}")
        b, t, p, c = tokens.shape
        if t != self.n_time or p != self.n_band or c != self.in_channels:
            raise ValueError(
                f"Expected [B,{self.n_time},{self.n_band},{self.in_channels}], got {tuple(tokens.shape)}"
            )
        x = self.proj(tokens)
        band_ids = torch.arange(p, device=tokens.device)
        x = x + self.band_embed(band_ids).view(1, 1, p, self.d_model)
        xb = x.reshape(b * t, p, self.d_model)
        xb = self.band_attn(xb)
        x = xb.reshape(b, t, p, self.d_model)
        x = self.time_mlp(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.channel_mlp(x)


class AxisMlpBandTimeAttn(nn.Module):
    """Band attention, time attention, channel MLP.

    ``[B, 25, 15, 96]`` -> ``Linear(96→40)`` -> attend 15 bands -> attend 25 times
    -> mix 40 channels -> ``[B, 25, 15, 40]``.
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int = 40,
        n_band: int = 15,
        n_time: int = 25,
        n_heads: int = 4,
        dim_feedforward: int = 160,
        expansion: int = 4,
        dropout: float = 0.1,
        embed_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.n_band = int(n_band)
        self.n_time = int(n_time)
        if self.d_model % int(n_heads) != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={n_heads}")
        expansion = int(expansion)
        self.proj = nn.Linear(self.in_channels, self.d_model)
        self.channel_mlp = _AxisTokenMlp(self.d_model, expansion * self.d_model, dropout)
        self.band_embed = nn.Embedding(self.n_band, self.d_model)
        self.time_embed = nn.Embedding(self.n_time, self.d_model)
        embed_std = float(embed_init_std)
        for emb in (self.band_embed, self.time_embed):
            if embed_std <= 0:
                nn.init.zeros_(emb.weight)
            else:
                nn.init.normal_(emb.weight, mean=0.0, std=embed_std)
        common = dict(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )
        self.band_attn = nn.TransformerEncoderLayer(**common)
        self.time_attn = nn.TransformerEncoderLayer(**common)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [B, T, P, C] -> [B, T, P, d_model]."""
        if tokens.ndim != 4:
            raise ValueError(f"Expected tokens [B,T,P,C], got {tuple(tokens.shape)}")
        b, t, p, c = tokens.shape
        if t != self.n_time or p != self.n_band or c != self.in_channels:
            raise ValueError(
                f"Expected [B,{self.n_time},{self.n_band},{self.in_channels}], got {tuple(tokens.shape)}"
            )
        x = self.proj(tokens)
        band_ids = torch.arange(p, device=tokens.device)
        time_ids = torch.arange(t, device=tokens.device)
        x = x + self.band_embed(band_ids).view(1, 1, p, self.d_model)
        x = x + self.time_embed(time_ids).view(1, t, 1, self.d_model)
        xb = x.reshape(b * t, p, self.d_model)
        xb = self.band_attn(xb)
        x = xb.reshape(b, t, p, self.d_model)
        xt = x.permute(0, 2, 1, 3).reshape(b * p, t, self.d_model)
        xt = self.time_attn(xt)
        x = xt.reshape(b, p, t, self.d_model).permute(0, 2, 1, 3)
        return self.channel_mlp(x)


class AxisMlpTimeAttn(nn.Module):
    """Band MLP, time attention, channel MLP.

    ``[B, 25, 15, 96]`` -> ``Linear(96→40)`` -> mix 15 bands -> attend 25 times
    -> mix 40 channels -> ``[B, 25, 15, 40]``.
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int = 40,
        n_band: int = 15,
        n_time: int = 25,
        n_heads: int = 4,
        dim_feedforward: int = 160,
        expansion: int = 4,
        dropout: float = 0.1,
        embed_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.n_band = int(n_band)
        self.n_time = int(n_time)
        if self.d_model % int(n_heads) != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={n_heads}")
        expansion = int(expansion)
        self.proj = nn.Linear(self.in_channels, self.d_model)
        self.band_mlp = _AxisTokenMlp(self.n_band, expansion * self.n_band, dropout)
        self.channel_mlp = _AxisTokenMlp(self.d_model, expansion * self.d_model, dropout)
        self.time_embed = nn.Embedding(self.n_time, self.d_model)
        embed_std = float(embed_init_std)
        if embed_std <= 0:
            nn.init.zeros_(self.time_embed.weight)
        else:
            nn.init.normal_(self.time_embed.weight, mean=0.0, std=embed_std)
        self.time_attn = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [B, T, P, C] -> [B, T, P, d_model]."""
        if tokens.ndim != 4:
            raise ValueError(f"Expected tokens [B,T,P,C], got {tuple(tokens.shape)}")
        b, t, p, c = tokens.shape
        if t != self.n_time or p != self.n_band or c != self.in_channels:
            raise ValueError(
                f"Expected [B,{self.n_time},{self.n_band},{self.in_channels}], got {tuple(tokens.shape)}"
            )
        x = self.proj(tokens)
        x = self.band_mlp(x.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)
        time_ids = torch.arange(t, device=tokens.device)
        x = x + self.time_embed(time_ids).view(1, t, 1, self.d_model)
        xt = x.permute(0, 2, 1, 3).reshape(b * p, t, self.d_model)
        xt = self.time_attn(xt)
        x = xt.reshape(b, p, t, self.d_model).permute(0, 2, 1, 3)
        return self.channel_mlp(x)


class AxisMlpChannelAttn(nn.Module):
    """Band MLP, time MLP, channel attention.

    ``[B, 25, 15, 96]`` -> ``Linear(96→40)`` -> mix 15 bands -> mix 25 times
    -> attend 40 channels -> ``[B, 25, 15, 40]``.
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int = 40,
        n_band: int = 15,
        n_time: int = 25,
        channel_heads: int = 5,
        expansion: int = 4,
        dropout: float = 0.1,
        embed_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.n_band = int(n_band)
        self.n_time = int(n_time)
        self.grid_len = self.n_time * self.n_band
        if self.grid_len % int(channel_heads) != 0:
            raise ValueError(
                f"T*P={self.grid_len} must be divisible by channel_heads={channel_heads}"
            )
        expansion = int(expansion)
        self.proj = nn.Linear(self.in_channels, self.d_model)
        self.band_mlp = _AxisTokenMlp(self.n_band, expansion * self.n_band, dropout)
        self.time_mlp = _AxisTokenMlp(self.n_time, expansion * self.n_time, dropout)
        self.channel_embed = nn.Embedding(self.d_model, self.grid_len)
        embed_std = float(embed_init_std)
        if embed_std <= 0:
            nn.init.zeros_(self.channel_embed.weight)
        else:
            nn.init.normal_(self.channel_embed.weight, mean=0.0, std=embed_std)
        self.channel_attn = nn.TransformerEncoderLayer(
            d_model=self.grid_len,
            nhead=int(channel_heads),
            dim_feedforward=int(self.grid_len * 4),
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [B, T, P, C] -> [B, T, P, d_model]."""
        if tokens.ndim != 4:
            raise ValueError(f"Expected tokens [B,T,P,C], got {tuple(tokens.shape)}")
        b, t, p, c = tokens.shape
        if t != self.n_time or p != self.n_band or c != self.in_channels:
            raise ValueError(
                f"Expected [B,{self.n_time},{self.n_band},{self.in_channels}], got {tuple(tokens.shape)}"
            )
        x = self.proj(tokens)
        x = self.band_mlp(x.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)
        x = self.time_mlp(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        xc = x.permute(0, 3, 1, 2).reshape(b, self.d_model, self.grid_len)
        chan_ids = torch.arange(self.d_model, device=tokens.device)
        xc = xc + self.channel_embed(chan_ids).view(1, self.d_model, self.grid_len)
        xc = self.channel_attn(xc)
        return xc.reshape(b, self.d_model, t, p).permute(0, 2, 3, 1)


class Flat375Then40Encoder(nn.Module):
    """Attend the 15×25 grid, then the 40 channels. No axis shortening.

    ``[B, 25, 15, 96]`` -> ``Linear(96→40)`` -> 375 tokens of length 40
    -> 40 tokens of length 375 -> ``[B, 25, 15, 40]``.
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int = 40,
        n_band: int = 15,
        n_time: int = 25,
        n_heads: int = 4,
        channel_heads: int = 5,
        dim_feedforward: int = 160,
        dropout: float = 0.1,
        embed_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.n_band = int(n_band)
        self.n_time = int(n_time)
        self.grid_len = self.n_time * self.n_band
        if self.d_model % int(n_heads) != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={n_heads}")
        if self.grid_len % int(channel_heads) != 0:
            raise ValueError(
                f"T*P={self.grid_len} must be divisible by channel_heads={channel_heads}"
            )
        self.channel_mix = nn.Linear(self.in_channels, self.d_model)
        self.band_embed = nn.Embedding(self.n_band, self.d_model)
        self.time_embed = nn.Embedding(self.n_time, self.d_model)
        self.channel_embed = nn.Embedding(self.d_model, self.grid_len)
        embed_std = float(embed_init_std)
        for emb in (self.band_embed, self.time_embed, self.channel_embed):
            if embed_std <= 0:
                nn.init.zeros_(emb.weight)
            else:
                nn.init.normal_(emb.weight, mean=0.0, std=embed_std)
        common = dict(dropout=float(dropout), batch_first=True, norm_first=True)
        self.grid_attn = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(dim_feedforward),
            **common,
        )
        self.channel_attn = nn.TransformerEncoderLayer(
            d_model=self.grid_len,
            nhead=int(channel_heads),
            dim_feedforward=int(self.grid_len * 4),
            **common,
        )
        self.drop = nn.Dropout(float(dropout))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [B, T, P, C] -> [B, T, P, d_model]."""
        if tokens.ndim != 4:
            raise ValueError(f"Expected tokens [B,T,P,C], got {tuple(tokens.shape)}")
        b, t, p, c = tokens.shape
        if t != self.n_time or p != self.n_band or c != self.in_channels:
            raise ValueError(
                f"Expected [B,{self.n_time},{self.n_band},{self.in_channels}], got {tuple(tokens.shape)}"
            )
        x = self.channel_mix(tokens)
        band_ids = torch.arange(p, device=tokens.device)
        time_ids = torch.arange(t, device=tokens.device)
        x = x + self.band_embed(band_ids).view(1, 1, p, self.d_model)
        x = x + self.time_embed(time_ids).view(1, t, 1, self.d_model)
        x = self.drop(x)

        xg = x.reshape(b, t * p, self.d_model)
        xg = self.grid_attn(xg)
        xc = xg.reshape(b, t, p, self.d_model).permute(0, 3, 1, 2).reshape(b, self.d_model, self.grid_len)
        chan_ids = torch.arange(self.d_model, device=tokens.device)
        xc = xc + self.channel_embed(chan_ids).view(1, self.d_model, self.grid_len)
        xc = self.channel_attn(xc)
        return xc.reshape(b, self.d_model, t, p).permute(0, 2, 3, 1)


class WideAxisEncoder(nn.Module):
    """Wide-feature time attention, wide-feature band attention, then 40-token attention.

    ``[B, 25, 15, 96]`` -> ``Linear(96→40)`` -> time attention on ``[B,25,600]`` ->
    band attention on ``[B,15,1000]`` -> channel attention on ``[B,40,375]`` ->
    ``[B, 25, 15, 40]``.
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int = 40,
        n_band: int = 15,
        n_time: int = 25,
        time_heads: int = 5,
        band_heads: int = 5,
        channel_heads: int = 5,
        time_ff: int = 2400,
        band_ff: int = 4000,
        channel_ff: int = 1500,
        dropout: float = 0.1,
        embed_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.n_band = int(n_band)
        self.n_time = int(n_time)
        self.grid_len = self.n_time * self.n_band
        self.time_dim = self.n_band * self.d_model
        self.band_dim = self.n_time * self.d_model
        if self.time_dim % int(time_heads) != 0:
            raise ValueError(f"time_dim={self.time_dim} must be divisible by time_heads={time_heads}")
        if self.band_dim % int(band_heads) != 0:
            raise ValueError(f"band_dim={self.band_dim} must be divisible by band_heads={band_heads}")
        if self.grid_len % int(channel_heads) != 0:
            raise ValueError(
                f"T*P={self.grid_len} must be divisible by channel_heads={channel_heads}"
            )
        self.channel_mix = nn.Linear(self.in_channels, self.d_model)
        self.band_embed = nn.Embedding(self.n_band, self.d_model)
        self.time_embed = nn.Embedding(self.n_time, self.d_model)
        self.channel_embed = nn.Embedding(self.d_model, self.grid_len)
        embed_std = float(embed_init_std)
        for emb in (self.band_embed, self.time_embed, self.channel_embed):
            if embed_std <= 0:
                nn.init.zeros_(emb.weight)
            else:
                nn.init.normal_(emb.weight, mean=0.0, std=embed_std)
        self.time_attn = nn.TransformerEncoderLayer(
            d_model=self.time_dim,
            nhead=int(time_heads),
            dim_feedforward=int(time_ff),
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )
        self.band_attn = nn.TransformerEncoderLayer(
            d_model=self.band_dim,
            nhead=int(band_heads),
            dim_feedforward=int(band_ff),
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )
        self.channel_attn = nn.TransformerEncoderLayer(
            d_model=self.grid_len,
            nhead=int(channel_heads),
            dim_feedforward=int(channel_ff),
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )
        self.drop = nn.Dropout(float(dropout))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [B, T, P, C] -> [B, T, P, d_model]."""
        if tokens.ndim != 4:
            raise ValueError(f"Expected tokens [B,T,P,C], got {tuple(tokens.shape)}")
        b, t, p, c = tokens.shape
        if t != self.n_time or p != self.n_band or c != self.in_channels:
            raise ValueError(
                f"Expected [B,{self.n_time},{self.n_band},{self.in_channels}], got {tuple(tokens.shape)}"
            )
        x = self.channel_mix(tokens)
        band_ids = torch.arange(p, device=tokens.device)
        time_ids = torch.arange(t, device=tokens.device)
        x = x + self.band_embed(band_ids).view(1, 1, p, self.d_model)
        x = x + self.time_embed(time_ids).view(1, t, 1, self.d_model)
        x = self.drop(x)

        xt = x.reshape(b, t, p * self.d_model)
        xt = self.time_attn(xt)
        x = xt.reshape(b, t, p, self.d_model)

        xb = x.permute(0, 2, 1, 3).reshape(b, p, t * self.d_model)
        xb = self.band_attn(xb)
        x = xb.reshape(b, p, t, self.d_model).permute(0, 2, 1, 3)

        xc = x.permute(0, 3, 1, 2).reshape(b, self.d_model, self.grid_len)
        chan_ids = torch.arange(self.d_model, device=tokens.device)
        xc = xc + self.channel_embed(chan_ids).view(1, self.d_model, self.grid_len)
        xc = self.channel_attn(xc)
        return xc.reshape(b, self.d_model, t, p).permute(0, 2, 3, 1)


class TimeTokenEncoder(nn.Module):
    """Flatten 15×96 into the feature axis, then attend the 25 time tokens.

    ``[B, 25, 15, 96]`` -> ``[B, 25, 1440]`` -> time attention -> ``[B, 25, 1440]``.
    """

    def __init__(
        self,
        in_channels: int,
        n_band: int = 15,
        n_time: int = 25,
        n_heads: int = 4,
        dim_feedforward: int = 5760,
        dropout: float = 0.1,
        embed_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.n_band = int(n_band)
        self.n_time = int(n_time)
        self.out_dim = self.n_band * self.in_channels
        if self.out_dim % int(n_heads) != 0:
            raise ValueError(f"out_dim={self.out_dim} must be divisible by n_heads={n_heads}")
        self.time_embed = nn.Embedding(self.n_time, self.out_dim)
        if float(embed_init_std) <= 0:
            nn.init.zeros_(self.time_embed.weight)
        else:
            nn.init.normal_(self.time_embed.weight, mean=0.0, std=float(embed_init_std))
        self.time_attn = nn.TransformerEncoderLayer(
            d_model=self.out_dim,
            nhead=int(n_heads),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )
        self.drop = nn.Dropout(float(dropout))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [B, T, P, C] -> [B, T, P*C]."""
        if tokens.ndim != 4:
            raise ValueError(f"Expected tokens [B,T,P,C], got {tuple(tokens.shape)}")
        b, t, p, c = tokens.shape
        if t != self.n_time or p != self.n_band or c != self.in_channels:
            raise ValueError(
                f"Expected [B,{self.n_time},{self.n_band},{self.in_channels}], got {tuple(tokens.shape)}"
            )
        x = tokens.reshape(b, t, p * c)
        time_ids = torch.arange(t, device=tokens.device)
        x = x + self.time_embed(time_ids).view(1, t, self.out_dim)
        x = self.drop(x)
        return self.time_attn(x)
