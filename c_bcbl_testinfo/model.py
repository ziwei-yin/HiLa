# Copy of f_hila_spanishbcbl/model.py for c_bcbl_testinfo (edit here for info sweeps).
from __future__ import annotations

from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from HiLa.layers.channel_transformer import LinearChannelMixer
from HiLa.layers.factorized_st import FactorizedSTEncoder
from HiLa.layers.gnnMixer import GNNMixer
from HiLa.layers.sequence_blocks import (
    LatentBranchEncoder,
    MultibandTemporalConv,
    SubjectMap,
    SubjectMapChannelTime,
    funnel_mlp,
    mlp,
)


def _latent_int(latent: Any, *names: str) -> int | None:
    for name in names:
        if hasattr(latent, name):
            value = getattr(latent, name, None)
            if value is not None:
                return int(value)
    return None


def _cond_int(cond: Any, primary: str, *legacy: str, default: int = 256) -> int:
    if hasattr(cond, primary):
        return int(getattr(cond, primary))
    for name in legacy:
        if hasattr(cond, name):
            return int(getattr(cond, name))
    return int(default)


def _resolve_three_branch_latent(latent: Any) -> tuple[int, int, int, int]:
    """Return (total_dim, context_dim, key_dim, order_dim). Word aux uses context only."""
    total = _latent_int(latent, "total_dim")
    if total is None or total <= 0:
        raise ValueError("three_branch requires encoder.latent.total_dim > 0")
    word_dim = _latent_int(latent, "word_dim")
    if word_dim is not None and word_dim > 0:
        raise ValueError(
            "encoder.latent.word_dim is not supported. "
            "Use three_branch splits context_dim + key_dim + order_dim; word loss uses context."
        )
    context = _latent_int(latent, "context_dim", "sequence_dim")
    key = _latent_int(latent, "key_dim", "finger_dim")
    order = _latent_int(latent, "order_dim")
    if context is None or key is None or order is None:
        raise ValueError(
            "three_branch requires encoder.latent context_dim, key_dim, order_dim "
            "(legacy aliases sequence_dim, finger_dim)."
        )
    if context + key + order != total:
        raise ValueError(
            "encoder.latent.total_dim must equal context_dim + key_dim + order_dim "
            f"(got total={total}, context={context}, key={key}, order={order})."
        )
    return total, context, key, order


class Model(nn.Module):
    """GTA backbone: subject align → linear/GNN mixer → MB conv → FST/token → VAE → heads."""

    def __init__(self, config) -> None:
        super().__init__()
        self.root = Path(config.paths.root)
        self.window_len = int(getattr(config.data, "window_len_steps", 50))
        self.n_meg = int(getattr(config.data, "n_meg_channels", 273))
        self.n_subjects = len(config.data.subject_ids)
        self.n_sessions = int(
            getattr(config.data, "n_sessions", None)
            or getattr(config.model, "n_session_classes", None)
            or len(getattr(config.data, "session_ids", None) or [])
            or 2
        )
        self.n_finger_classes = int(getattr(config.model, "n_finger_classes", 27))
        self.n_sequence_classes = int(
            getattr(config.model, "n_sentence_classes", None)
            or getattr(config.model, "n_sequence_classes", 225)
        )
        self.n_sentence_classes = self.n_sequence_classes
        self.n_order_classes = int(getattr(config.model, "n_order_classes", 40))
        self.n_word_classes = int(getattr(config.model, "n_word_classes", 596))
        loss_cfg = getattr(config.training, "loss", None)
        self.word_mode = str(getattr(loss_cfg, "word_mode", "ce") or "ce").strip().lower()
        self.sentence_mode = str(
            getattr(loss_cfg, "sentence_mode", None)
            or getattr(loss_cfg, "sequence_mode", "ce")
            or "ce"
        ).strip().lower()
        self.word_embed_kind = str(getattr(loss_cfg, "word_embed", "isolated") or "isolated").strip().lower()
        self.word_embed_dim = int(getattr(config.model, "word_embed_dim", 2048))
        self.sentence_embed_dim = int(getattr(config.model, "sentence_embed_dim", 1024))
        mc = config.model

        def _uses_embed_head(mode: str) -> bool:
            return mode in {
                "contrastive",
                "siglip",
                "nce",
                "mse",
                "cosine",
                "regression",
                "l2",
            }
        
        # Step 0: Subject alignment
        self.meg_subject_align_enabled = bool(getattr(mc.subject_alignment, "enabled", False))
        if self.meg_subject_align_enabled:
            sa = mc.subject_alignment
            kind = str(getattr(sa, "kind", "mlp") or "mlp").strip().lower()
            drop = float(getattr(sa, "dropout", 0.1))
            id_noise = float(getattr(sa, "identity_noise", 0.1))
            if kind in {"channel_time", "factorized", "channel_then_time"}:
                T = int(getattr(config.data, "window_len_steps", self.window_len))
                self.meg_subject_align = SubjectMapChannelTime(
                    self.n_subjects,
                    T=T,
                    C=self.n_meg,
                    hidden_dims=list(getattr(sa, "hidden_dims", []) or []),
                    time_rank=int(getattr(sa, "time_rank", 16)),
                    dropout=drop,
                    identity_noise=id_noise,
                    channel_residual=bool(getattr(sa, "channel_residual", False)),
                )
            else:
                self.meg_subject_align = SubjectMap(
                    self.n_subjects,
                    self.n_meg,
                    list(getattr(sa, "hidden_dims", [])),
                    self.n_meg,
                    drop,
                    identity_noise=id_noise,
                    residual=bool(getattr(sa, "residual", False)),
                )
        else:
            self.meg_subject_align = None

        # Latent layout:
        #   one_branch — single z_t; all task heads read the same trajectory.
        #   three_branch — z_t split into context | key | order (word/sentence on context).
        ec = mc.encoder
        self.latent_structure = str(getattr(mc, "latent_structure", "three_branch"))
        valid_structures = {"one_branch", "three_branch"}
        if self.latent_structure not in valid_structures:
            raise ValueError(
                f"Unsupported model.latent_structure={self.latent_structure!r}. "
                f"Expected one of {sorted(valid_structures)}."
            )
        if self.latent_structure == "one_branch":
            self.latent_d = _latent_int(ec.latent, "total_dim") or 0
            if self.latent_d <= 0:
                raise ValueError("one_branch requires encoder.latent.total_dim > 0")
            for name in (
                "context_dim",
                "key_dim",
                "order_dim",
                "sequence_dim",
                "finger_dim",
                "word_dim",
            ):
                if _latent_int(ec.latent, name) is not None:
                    raise ValueError(
                        f"one_branch must not set encoder.latent.{name}; use total_dim only."
                    )
            self._z_splits = None
            self.z_context_dim = self.z_key_dim = self.z_order_dim = 0
        else:
            self.latent_d, self.z_context_dim, self.z_key_dim, self.z_order_dim = (
                _resolve_three_branch_latent(ec.latent)
            )
            self._z_splits = (self.z_context_dim, self.z_key_dim, self.z_order_dim)
        
        # Step 1: Channel mixer: [B, T, C] -> [B, T, c_gnn]
        gnn_cfg = ec.gnn
        self.c_gnn = int(getattr(gnn_cfg, "out_dim", 64))
        self.gnn_do = float(getattr(gnn_cfg, "dropout", 0.1))
        mixer_kind = str(getattr(gnn_cfg, "kind", "gnn") or "gnn").strip().lower()
        if mixer_kind in {"linear_channel", "channel_linear", "linear"}:
            self.gnn = LinearChannelMixer(
                n_channels=self.n_meg,
                out_dim=self.c_gnn,
                bias=bool(getattr(gnn_cfg, "bias", False)),
            )
        else:
            gnn_csv = getattr(config.paths, "pos_3d_csv", None)
            if gnn_csv is None or not str(gnn_csv).strip():
                gnn_csv_path = Path(__file__).resolve().parents[1] / "a_data" / "SpanishBCBL" / "neuromag306_pos_3D.csv"
            else:
                gnn_csv_path = Path(str(gnn_csv))
                if not gnn_csv_path.is_absolute():
                    gnn_csv_path = self.root / gnn_csv_path
            self.gnn = GNNMixer(
                n_channels=self.n_meg,
                out_dim=self.c_gnn,
                k=int(getattr(gnn_cfg, "k", 8)),
                num_gnn_layers=int(getattr(gnn_cfg, "num_layers", 2)),
                hidden_dim=int(getattr(gnn_cfg, "hidden_dim", 32)),
                gnn_dropout=self.gnn_do,
                gnn_csv_path=gnn_csv_path,
                k1=int(getattr(gnn_cfg, "k1", 16)),
                patch_mlp_hidden_dim=int(getattr(gnn_cfg, "patch_mlp_hidden_dim", 32)),
                patch_mlp_layers=int(getattr(gnn_cfg, "patch_mlp_layers", 1)),
                patch_mlp_dropout=float(getattr(gnn_cfg, "patch_mlp_dropout", 0.0)),
                patch_out_dim=int(getattr(gnn_cfg, "patch_out_dim", self.c_gnn)),
            )

        # Step 2: Multiband conv: [B, c_gnn, T] -> per-kernel [B, L*c_gnn, T] (list length n_frequency)
        self.n_band = int(getattr(ec.mb_conv, "n_frequency", 5))
        self.L = int(getattr(ec.mb_conv, "latents_per_frequency", 3))
        self.kernels = tuple(int(x) for x in getattr(ec.mb_conv, "kernels", [3, 7, 10, 17, 32]))
        self.mb_conv = MultibandTemporalConv(c_gnn=self.c_gnn, n_lat=self.L, kernels=self.kernels)

        # Step 3: Temporal pooling — one AvgPool1d on cat(bands, dim=1) == pool each band then stack
        self.pool_k = int(getattr(ec.first_pool, "kernel", 2))
        self.pool_s = int(getattr(ec.first_pool, "stride", 2))
        self.t_pool = nn.AvgPool1d(kernel_size=self.pool_k, stride=self.pool_s)

        # Step 4: 1x1 channel mix across flattened band×latent×chan
        mix_w = self.n_band * self.L * self.c_gnn
        self.ch_mix = nn.Sequential(
            nn.Conv1d(mix_w, mix_w, kernel_size=1, bias=False),
            nn.BatchNorm1d(mix_w),
            nn.SiLU(),
        )

        # Step 5: Per-time token embedding + Transformer encoder (or factorized ST)
        attn = ec.attention
        self.attention_kind = str(getattr(attn, "kind", "token") or "token").strip().lower()
        if self.attention_kind in {"factorized_st", "factorized", "orthogonal_st", "orthogonal"}:
            self.attention_kind = "factorized_st"
        elif self.attention_kind not in {"token", "tok_tx", "spatial_only"}:
            raise ValueError(
                f"Unknown encoder.attention.kind={self.attention_kind!r}; "
                "supported: token, factorized_st"
            )
        else:
            self.attention_kind = "token"

        self.n_tokens = self.n_band * self.L
        self.tok_heads = int(getattr(attn, "n_heads", 4))
        self.tok_depth = int(getattr(attn, "layers", 1))
        if self.tok_depth < 0:
            raise ValueError(f"encoder.attention.layers must be >= 0, got {self.tok_depth}")
        self.tok_ff = int(getattr(attn, "ff", 256))
        self.tok_do = float(getattr(attn, "dropout", 0.1))
        self.d_model = int(getattr(attn, "d_model", self.c_gnn))

        if self.attention_kind == "factorized_st":
            self.tok_tx = None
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
        else:
            self.st_encoder = None
            self.d_model = self.c_gnn
            self.tok_tx = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        d_model=self.c_gnn,
                        nhead=self.tok_heads,
                        dim_feedforward=self.tok_ff,
                        dropout=self.tok_do,
                        batch_first=True,
                        norm_first=True,
                    )
                    for _ in range(self.tok_depth)
                ]
            )

        # Step 6: Token-axis softmax pooling (S tokens → K summaries per time step)
        self.token_summary_count = int(getattr(attn, "summary_count", 3))
        self.token_summary_count = max(self.token_summary_count, 1)
        self.token_pool_score = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.Tanh(),
            nn.Linear(self.d_model, self.token_summary_count),
        )

        # Step 7: VAE stats MLP (pooled tokens → μ, logσ²) + init on the final Linear only (tames early KL).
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

        # Step 8: Task readouts — context (sentence+word), key, order branches.
        self.context_cond_dim = _cond_int(mc.cond, "context", "sequence")
        self.key_cond_dim = _cond_int(mc.cond, "key", "finger")
        self.order_cond_dim = _cond_int(mc.cond, "order")
        tcn_cfg = config.model.branch_heads
        branch_kind = str(getattr(tcn_cfg, "kind", "tcn") or "tcn").strip().lower()
        if branch_kind not in {"tcn", "mlp"}:
            raise ValueError(f"model.branch_heads.kind must be 'tcn' or 'mlp', got {branch_kind!r}")
        self.z_time_steps = (int(self.window_len) - self.pool_k) // self.pool_s + 1
        kernel_sizes = list(getattr(tcn_cfg, "kernel_sizes", [2, 5, 7]))
        dilations = list(getattr(tcn_cfg, "dilations", [1, 2, 4]))
        strides = list(getattr(tcn_cfg, "strides", [2, 2, 2]))
        tcn_dropout = float(getattr(tcn_cfg, "dropout", 0.1))
        mlp_hidden = int(getattr(tcn_cfg, "mlp_hidden", 512))
        mlp_n_hidden = int(getattr(tcn_cfg, "mlp_n_hidden_layers", 1))
        mlp_dropout = float(getattr(tcn_cfg, "mlp_dropout", tcn_dropout))

        def _latent_branch(latent_dim: int, cond_dim: int) -> LatentBranchEncoder:
            return LatentBranchEncoder(
                branch_type=branch_kind,
                latent_dim=latent_dim,
                cond_dim=cond_dim,
                latent_time_steps=int(self.z_time_steps),
                mlp_hidden_dim=mlp_hidden,
                mlp_n_hidden_layers=mlp_n_hidden,
                mlp_dropout=mlp_dropout,
                tcn_kernel_sizes=kernel_sizes,
                tcn_dilations=dilations,
                tcn_strides=strides,
                tcn_dropout=tcn_dropout,
                tcn_causal=False,
                tcn_pool="mean",
            )

        if self.latent_structure == "one_branch":
            d = self.latent_d
            self.context_tcn = _latent_branch(d, self.context_cond_dim)
            self.order_encoder = _latent_branch(d, self.order_cond_dim)
            self.key_tcn = _latent_branch(d, self.key_cond_dim)
        else:
            self.context_tcn = _latent_branch(self.z_context_dim, self.context_cond_dim)
            self.order_encoder = _latent_branch(self.z_order_dim, self.order_cond_dim)
            self.key_tcn = _latent_branch(self.z_key_dim, self.key_cond_dim)

        # Step 9: Task heads (sentence CE + word on context; key; order)
        self.sequence_head = nn.Linear(self.context_cond_dim, self.n_sentence_classes)
        self.sentence_proj = None
        if _uses_embed_head(self.word_mode):
            self.word_head = nn.Linear(self.context_cond_dim, self.word_embed_dim)
            self.word_proj = self.word_head
        else:
            self.word_head = nn.Linear(self.context_cond_dim, self.n_word_classes)
            self.word_proj = None
        self.order_head = nn.Linear(self.order_cond_dim, self.n_order_classes)
        self.finger_head = nn.Linear(self.key_cond_dim, self.n_finger_classes)
        # Visit / person CE on context branch, not raw aligned MEG.
        self.session_head = nn.Linear(self.context_cond_dim, self.n_sessions)
        self.subject_head = nn.Linear(self.context_cond_dim, self.n_subjects)

    # ------------------------------------------------------------------
    # GTA encoder: MEG [B,T,C] -> latent trajectory z_t + KL
    # ------------------------------------------------------------------

    def _token_transformer(self, bands: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert multiband features to per-time token summaries and weights."""
        b = bands[0].shape[0]
        t_in = bands[0].shape[-1]
        c, L, n_f = self.c_gnn, self.L, self.n_band
        t_out = (t_in - self.pool_k) // self.pool_s + 1

        tok_time = torch.cat(bands, dim=1).transpose(1, 2).reshape(b, t_in, n_f * L, c)
        pooled_flat = self.t_pool(tok_time.reshape(b, t_in, n_f * L * c).transpose(1, 2))
        tok = pooled_flat.transpose(1, 2).reshape(b, t_out, n_f * L, c)
        tok = self.ch_mix(tok.reshape(b, t_out, n_f * L * c).transpose(1, 2)).transpose(1, 2)
        tok = tok.reshape(b, t_out, n_f * L, c)

        s, d = tok.shape[2], tok.shape[3]
        if self.attention_kind == "factorized_st":
            tok_out = self.st_encoder(tok)
        elif self.tok_depth == 0:
            tok_out = tok
        else:
            tok_bt = tok.reshape(b * t_out, s, d)
            for layer in self.tok_tx:
                tok_bt = layer(tok_bt)
            tok_out = tok_bt.reshape(b, t_out, s, d)

        token_scores = self.token_pool_score(tok_out)
        token_weights = torch.softmax(token_scores, dim=2)
        pooled_multi = torch.einsum("btsk,btsd->btkd", token_weights, tok_out)
        return pooled_multi, token_weights

    # step 1: encode
    def _encode(self, x: torch.Tensor, *, use_mu: bool) -> dict[str, torch.Tensor]:
        """Backbone [B,T,n_meg] -> variational ``z_t`` and KL."""
        # check input shape
        if x.ndim != 3 or x.shape[2] != self.n_meg:
            raise ValueError(f"Expected x [B, T, {self.n_meg}], got {tuple(x.shape)}")
        b, t_in, _ = x.shape
        # check output shape
        t_out = (t_in - self.pool_k) // self.pool_s + 1
        if t_out <= 0:
            raise ValueError(
                f"Invalid T'={t_out} for T={t_in}, pool kernel={self.pool_k}, stride={self.pool_s}."
            )

        # step 2: GNN mixer
        h_gnn = self.gnn(x).transpose(1, 2)
        # step 3: multiband temporal conv
        bands = self.mb_conv(h_gnn)
        # step 4: token Transformer + token soft pooling
        pooled_multi, _token_weights = self._token_transformer(bands)
        # step 5: VAE stats MLP -> shared latent trajectory (before branch split)
        stats = self.stats_mlp(pooled_multi.reshape(b, t_out, self.stats_in_dim))
        mu, logvar = torch.chunk(stats, 2, dim=-1)
        kl = (0.5 * (torch.exp(logvar) + mu.pow(2) - 1.0 - logvar)).sum(dim=(1, 2)).mean()
        if use_mu:
            z_t = mu
        else:
            std = torch.exp(0.5 * logvar)
            z_t = mu + std * torch.randn_like(std)
        return {
            "z_t": z_t,
            "kl_encoder": kl,
            "mu": mu,
            "logvar": logvar,
            "time_steps": x.new_tensor(float(t_out)),
        }
    
    def _stats_to_latents(self, z_t: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Split shared latent into context | key | order (three_branch only)."""
        if self._z_splits is None:
            raise RuntimeError("_stats_to_latents is only valid for three_branch")
        return tuple(torch.split(z_t, self._z_splits, dim=-1))

    def _task_conditions(
        self, z_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(h_context, h_order, h_key)`` branch features."""
        if self.latent_structure == "one_branch":
            return (
                self.context_tcn(z_t),
                self.order_encoder(z_t),
                self.key_tcn(z_t),
            )

        z_context_t, z_key_t, z_order_t = self._stats_to_latents(z_t)
        return (
            self.context_tcn(z_context_t),
            self.order_encoder(z_order_t),
            self.key_tcn(z_key_t),
        )

    def forward(
        self,
        meg: torch.Tensor,
        subject_indices: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # 1) Subject align
        x_aligned = meg if not self.meg_subject_align_enabled else self.meg_subject_align(meg, subject_indices)

        # 2) Backbone encode
        enc = self._encode(x_aligned, use_mu=True)
        z_t = enc["z_t"]
        kl = enc["kl_encoder"]

        # 3) Task conditions → heads
        h_context, h_order, h_key = self._task_conditions(z_t)
        # Branch TCN/MLP returns [B, cond_dim]; only pool if a time axis remains.
        ctx_pool = h_context.mean(dim=1) if h_context.ndim == 3 else h_context
        session_logits = self.session_head(ctx_pool)
        subject_logits = self.subject_head(ctx_pool)
        word_out = self.word_head(ctx_pool)
        sentence_out = self.sequence_head(ctx_pool)

        out = {
            "z_t": z_t,
            "z_subject": z_t.flatten(1),
            "sequence_logits": sentence_out if self.sentence_proj is None else None,
            "sentence_logits": sentence_out if self.sentence_proj is None else None,
            "sentence_embed": sentence_out if self.sentence_proj is not None else None,
            "word_logits": word_out if self.word_proj is None else None,
            "word_embed": word_out if self.word_proj is not None else None,
            "finger_logits": self.finger_head(h_key),
            "order_logits": self.order_head(h_order),
            "session_logits": session_logits,
            "subject_logits": subject_logits,
            "kl_encoder": kl,
            "h_context": h_context,
            "h_sequence": h_context,
            "h_order": h_order,
            "h_key": h_key,
            "h_finger": h_key,
        }

        if self.latent_structure == "three_branch":
            z_context_t, z_key_t, z_order_t = self._stats_to_latents(z_t)
            out["z_context_t"] = z_context_t
            out["z_key_t"] = z_key_t
            out["z_order_t"] = z_order_t
            out["z_context"] = z_context_t.flatten(1)
            out["z_key"] = z_key_t.flatten(1)
            out["z_order"] = z_order_t.flatten(1)
            # Legacy probe keys
            out["z_seq_t"] = z_context_t
            out["z_finger_t"] = z_key_t
            out["z_sequence"] = out["z_context"]
            out["z_finger"] = out["z_key"]
        return out

    def encode_latent_branches(
        self, meg: torch.Tensor, subject_indices: torch.Tensor, use_mu_z: bool = True
    ) -> tuple[torch.Tensor, ...]:
        """Return branch-condition features for probe extraction.

        ``(z_t, h_context, h_order, h_key, kl_encoder)`` — word/sentence use ``h_context``.
        """
        meg_in = meg if not self.meg_subject_align_enabled else self.meg_subject_align(meg, subject_indices)
        enc = self._encode(meg_in, use_mu=use_mu_z)
        z_t = enc["z_t"]
        kl = enc["kl_encoder"]
        h_context, h_order, h_key = self._task_conditions(z_t)
        return z_t, h_context, h_order, h_key, kl

    @torch.no_grad()
    def get_condition(self, meg: torch.Tensor, subject_indices: torch.Tensor) -> torch.Tensor:
        meg_in = meg if not self.meg_subject_align_enabled else self.meg_subject_align(meg, subject_indices)
        enc = self._encode(meg_in, use_mu=True)
        return self._task_conditions(enc["z_t"])[2]
