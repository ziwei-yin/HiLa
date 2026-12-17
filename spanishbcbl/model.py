"""SpanishBCBL encoder: subject align, channel mix, multiband conv, latent branches."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from HiLa.layers.channel_transformer import LinearChannelMixer
from HiLa.layers.factorized_st import FactorizedSTEncoder
from HiLa.layers.sequence_blocks import (
    LatentBranchEncoder,
    MultibandTemporalConv,
    SubjectMap,
    funnel_mlp,
    mlp,
)

def _require_int(obj: Any, name: str, *, where: str) -> int:
    value = getattr(obj, name, None)
    if value is None:
        raise ValueError(f"{where}.{name} is required")
    return int(value)


def _resolve_three_branch_latent(latent: Any) -> tuple[int, int, int, int]:
    """Return (total_dim, context_dim, key_dim, order_dim)."""
    total = _require_int(latent, "total_dim", where="encoder.latent")
    context = _require_int(latent, "context_dim", where="encoder.latent")
    key = _require_int(latent, "key_dim", where="encoder.latent")
    order = _require_int(latent, "order_dim", where="encoder.latent")
    if total <= 0:
        raise ValueError("encoder.latent.total_dim must be > 0")
    if context + key + order != total:
        raise ValueError(
            "encoder.latent.total_dim must equal context_dim + key_dim + order_dim "
            f"(got total={total}, context={context}, key={key}, order={order})."
        )
    return total, context, key, order


class Model(nn.Module):
    """Subject align, linear channel mix, multiband conv, factorized ST, VAE, three TCN branches."""

    def __init__(self, config) -> None:
        super().__init__()
        self.window_len = int(getattr(config.data, "window_len_steps", 50))
        self.n_meg = int(getattr(config.data, "n_meg_channels", 273))
        self.n_subjects = len(config.data.subject_ids)
        self.n_sessions = int(config.data.n_sessions)
        self.n_finger_classes = int(config.model.n_finger_classes)
        self.n_sentence_classes = int(config.model.n_sentence_classes)
        self.n_order_classes = int(config.model.n_order_classes)
        self.n_word_classes = int(config.model.n_word_classes)
        loss_cfg = config.training.loss
        word_mode = str(loss_cfg.word_mode).strip().lower()
        sentence_mode = str(loss_cfg.sentence_mode).strip().lower()
        if sentence_mode != "ce":
            raise ValueError(
                f"training.loss.sentence_mode={sentence_mode!r} is not supported. Use sentence_mode: ce."
            )
        if word_mode != "mse":
            raise ValueError(
                f"training.loss.word_mode={word_mode!r} is not supported. Use word_mode: mse."
            )
        self.word_embed_dim = int(config.model.word_embed_dim)
        mc = config.model

        sa = mc.subject_alignment
        self.meg_subject_align_enabled = bool(getattr(sa, "enabled", False))
        if not self.meg_subject_align_enabled:
            raise ValueError("subject_alignment.enabled must be true for the seed-0 model.")
        kind = str(getattr(sa, "kind", "channel") or "channel").strip().lower()
        if kind != "channel":
            raise ValueError(
                f"subject_alignment.kind={kind!r} is not supported. Use kind: channel."
            )
        self.meg_subject_align = SubjectMap(
            self.n_subjects,
            self.n_meg,
            list(sa.hidden_dims),
            self.n_meg,
            float(sa.dropout),
            identity_noise=float(sa.identity_noise),
            residual=False,
        )

        ec = mc.encoder
        self.latent_structure = str(getattr(mc, "latent_structure", "three_branch"))
        if self.latent_structure != "three_branch":
            raise ValueError(
                f"model.latent_structure={self.latent_structure!r} is not supported. "
                "Use latent_structure: three_branch."
            )
        self.latent_d = _require_int(ec.latent, "total_dim", where="encoder.latent")
        if self.latent_d <= 0:
            raise ValueError("encoder.latent.total_dim must be > 0")

        gnn_cfg = ec.gnn
        self.c_gnn = int(gnn_cfg.out_dim)
        mixer_kind = str(gnn_cfg.kind).strip().lower()
        if mixer_kind != "linear_channel":
            raise ValueError(
                f"encoder.gnn.kind={mixer_kind!r} is not supported. Use kind: linear_channel."
            )
        self.gnn = LinearChannelMixer(
            n_channels=self.n_meg,
            out_dim=self.c_gnn,
            bias=False,
        )

        self.n_band = int(getattr(ec.mb_conv, "n_frequency", 5))
        self.L = int(getattr(ec.mb_conv, "latents_per_frequency", 3))
        self.kernels = tuple(int(x) for x in getattr(ec.mb_conv, "kernels", [3, 7, 10, 17, 32]))
        self.mb_conv = MultibandTemporalConv(c_gnn=self.c_gnn, n_lat=self.L, kernels=self.kernels)

        self.pool_k = int(getattr(ec.first_pool, "kernel", 2))
        self.pool_s = int(getattr(ec.first_pool, "stride", 2))
        self.t_pool = nn.AvgPool1d(kernel_size=self.pool_k, stride=self.pool_s)

        mix_w = self.n_band * self.L * self.c_gnn
        self.ch_mix = nn.Sequential(
            nn.Conv1d(mix_w, mix_w, kernel_size=1, bias=False),
            nn.BatchNorm1d(mix_w),
            nn.SiLU(),
        )

        attn = ec.attention
        attn_kind = str(attn.kind).strip().lower()
        if attn_kind != "factorized_st":
            raise ValueError(
                f"encoder.attention.kind={attn_kind!r} is not supported. Use kind: factorized_st."
            )
        self.n_tokens = self.n_band * self.L
        self.tok_heads = int(getattr(attn, "n_heads", 4))
        self.tok_depth = int(getattr(attn, "layers", 1))
        if self.tok_depth < 0:
            raise ValueError(f"encoder.attention.layers must be >= 0, got {self.tok_depth}")
        self.tok_ff = int(getattr(attn, "ff", 256))
        self.tok_do = float(getattr(attn, "dropout", 0.1))
        self.d_model = int(getattr(attn, "d_model", self.c_gnn))
        self.st_encoder = FactorizedSTEncoder(
            patch_dim=self.c_gnn,
            d_model=self.d_model,
            n_patches=self.n_tokens,
            n_blocks=self.tok_depth,
            n_heads=self.tok_heads,
            dim_feedforward=self.tok_ff,
            dropout=self.tok_do,
            max_time=int(getattr(attn, "max_time", 64)),
            use_time_embed=bool(getattr(attn, "use_time_embed", True)),
            embed_init_std=float(getattr(attn, "embed_init_std", 0.02)),
        )

        self.token_summary_count = max(int(getattr(attn, "summary_count", 3)), 1)
        self.token_pool_score = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.Tanh(),
            nn.Linear(self.d_model, self.token_summary_count),
        )

        self.stats_in_dim = self.d_model * self.token_summary_count
        self.vae_trunk = int(getattr(ec.vae_mlp, "hidden", 256))
        self.vae_n_mid = int(getattr(ec.vae_mlp, "n_hidden_layers", 1))
        self.vae_do = float(getattr(ec.vae_mlp, "dropout", 0.1))
        self.stats_mlp = mlp(
            self.stats_in_dim,
            2 * self.latent_d,
            hidden_dim=funnel_mlp(self.stats_in_dim, self.vae_trunk, self.vae_n_mid),
            dropout=self.vae_do,
            bias=True,
        )
        d_z = int(self.latent_d)
        linears = [m for m in self.stats_mlp.modules() if isinstance(m, nn.Linear)]
        last_lin = linears[-1] if linears else None
        if last_lin is None or last_lin.out_features != 2 * d_z:
            raise ValueError("Expected stats_mlp to end with Linear(out_features=2*latent_d).")
        nn.init.xavier_uniform_(last_lin.weight)
        nn.init.zeros_(last_lin.bias)
        with torch.no_grad():
            last_lin.weight[:d_z].mul_(0.5)
            last_lin.weight[d_z:].mul_(0.25)
            last_lin.bias[d_z:].fill_(-2.0)

        self._build_heads(config)

    def _token_transformer(self, bands: list[torch.Tensor]) -> torch.Tensor:
        """Convert multiband features to per-time token summaries."""
        b = bands[0].shape[0]
        t_in = bands[0].shape[-1]
        c, L, n_f = self.c_gnn, self.L, self.n_band
        t_out = (t_in - self.pool_k) // self.pool_s + 1

        tok_time = torch.cat(bands, dim=1).transpose(1, 2).reshape(b, t_in, n_f * L, c)
        pooled_flat = self.t_pool(tok_time.reshape(b, t_in, n_f * L * c).transpose(1, 2))
        tok = pooled_flat.transpose(1, 2).reshape(b, t_out, n_f * L, c)
        tok = self.ch_mix(tok.reshape(b, t_out, n_f * L * c).transpose(1, 2)).transpose(1, 2)
        tok = tok.reshape(b, t_out, n_f * L, c)
        tok_out = self.st_encoder(tok)
        token_scores = self.token_pool_score(tok_out)
        token_weights = torch.softmax(token_scores, dim=2)
        return torch.einsum("btsk,btsd->btkd", token_weights, tok_out)

    def _encode(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Backbone [B,T,n_meg] -> variational mean ``z_t`` and KL."""
        if x.ndim != 3 or x.shape[2] != self.n_meg:
            raise ValueError(f"Expected x [B, T, {self.n_meg}], got {tuple(x.shape)}")
        b, t_in, _ = x.shape
        t_out = (t_in - self.pool_k) // self.pool_s + 1
        if t_out <= 0:
            raise ValueError(
                f"Invalid T'={t_out} for T={t_in}, pool kernel={self.pool_k}, stride={self.pool_s}."
            )

        h_gnn = self.gnn(x).transpose(1, 2)
        bands = self.mb_conv(h_gnn)
        pooled_multi = self._token_transformer(bands)
        stats = self.stats_mlp(pooled_multi.reshape(b, t_out, self.stats_in_dim))
        mu, logvar = torch.chunk(stats, 2, dim=-1)
        kl = (0.5 * (torch.exp(logvar) + mu.pow(2) - 1.0 - logvar)).sum(dim=(1, 2)).mean()
        return {
            "z_t": mu,
            "kl_encoder": kl,
            "mu": mu,
            "logvar": logvar,
            "time_steps": x.new_tensor(float(t_out)),
        }

    def _build_heads(self, config) -> None:
        """Split z_t into context, key, and order, then build the branch heads."""
        mc = config.model
        _, context, key, order = _resolve_three_branch_latent(mc.encoder.latent)
        self.z_context_dim = context
        self.z_key_dim = key
        self.z_order_dim = order
        self._z_splits = (context, key, order)

        self.context_cond_dim = _require_int(mc.cond, "sequence", where="model.cond")
        self.key_cond_dim = _require_int(mc.cond, "finger", where="model.cond")
        self.order_cond_dim = _require_int(mc.cond, "order", where="model.cond")
        tcn_cfg = mc.branch_heads
        branch_kind = str(getattr(tcn_cfg, "kind", "tcn") or "tcn").strip().lower()
        if branch_kind != "tcn":
            raise ValueError(
                f"model.branch_heads.kind={branch_kind!r} is not supported. Use kind: tcn."
            )
        self.z_time_steps = (int(self.window_len) - self.pool_k) // self.pool_s + 1
        kernel_sizes = list(getattr(tcn_cfg, "kernel_sizes", [2, 5, 7]))
        dilations = list(getattr(tcn_cfg, "dilations", [1, 2, 4]))
        strides = list(getattr(tcn_cfg, "strides", [2, 2, 2]))
        tcn_dropout = float(getattr(tcn_cfg, "dropout", 0.1))

        def _latent_branch(latent_dim: int, cond_dim: int) -> LatentBranchEncoder:
            return LatentBranchEncoder(
                branch_type="tcn",
                latent_dim=latent_dim,
                cond_dim=cond_dim,
                latent_time_steps=int(self.z_time_steps),
                tcn_kernel_sizes=kernel_sizes,
                tcn_dilations=dilations,
                tcn_strides=strides,
                tcn_dropout=tcn_dropout,
                tcn_causal=False,
                tcn_pool="mean",
            )

        self.context_tcn = _latent_branch(self.z_context_dim, self.context_cond_dim)
        self.order_encoder = _latent_branch(self.z_order_dim, self.order_cond_dim)
        self.key_tcn = _latent_branch(self.z_key_dim, self.key_cond_dim)

        self.sequence_head = nn.Linear(self.context_cond_dim, self.n_sentence_classes)
        self.word_head = nn.Linear(self.context_cond_dim, self.word_embed_dim)
        self.word_proj = self.word_head
        self.order_head = nn.Linear(self.order_cond_dim, self.n_order_classes)
        self.finger_head = nn.Linear(self.key_cond_dim, self.n_finger_classes)
        self.session_head = nn.Linear(self.context_cond_dim, self.n_sessions)
        self.subject_head = nn.Linear(self.context_cond_dim, self.n_subjects)

    def _branch_latents(
        self,
        meg: torch.Tensor,
        subject_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Align, encode, split z_t, and run the three branch TCNs."""
        x_aligned = self.meg_subject_align(meg, subject_indices)
        enc = self._encode(x_aligned)
        z_t = enc["z_t"]
        z_context_t, z_key_t, z_order_t = torch.split(z_t, self._z_splits, dim=-1)
        return (
            z_t,
            z_context_t,
            z_key_t,
            z_order_t,
            self.context_tcn(z_context_t),
            self.order_encoder(z_order_t),
            self.key_tcn(z_key_t),
            enc["kl_encoder"],
        )

    def forward(
        self,
        meg: torch.Tensor,
        subject_indices: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        (
            z_t,
            z_context_t,
            z_key_t,
            z_order_t,
            h_context,
            h_order,
            h_key,
            kl,
        ) = self._branch_latents(meg, subject_indices)
        sentence_out = self.sequence_head(h_context)
        word_out = self.word_head(h_context)
        return {
            "z_t": z_t,
            "sentence_logits": sentence_out,
            "word_embed": word_out,
            "finger_logits": self.finger_head(h_key),
            "order_logits": self.order_head(h_order),
            "session_logits": self.session_head(h_context),
            "subject_logits": self.subject_head(h_context),
            "kl_encoder": kl,
            "h_context": h_context,
            "h_order": h_order,
            "h_key": h_key,
            "z_context_t": z_context_t,
            "z_key_t": z_key_t,
            "z_order_t": z_order_t,
        }
