"""Train HiLa on SpanishBCBL keypress windows (sentence CE, word MSE, key, order)."""

from __future__ import annotations

import argparse
import logging
import numbers
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

_SCRIPT_DIR = Path(os.path.relpath(Path(__file__).resolve().parent))
_PROJECT_ROOT = Path(os.path.relpath(Path(__file__).resolve().parents[1]))
for candidate in [Path.cwd(), _PROJECT_ROOT]:
    asrc = candidate / "src"
    if (asrc / "HiLa").exists():
        if str(asrc) not in sys.path:
            sys.path.insert(0, str(asrc))
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break
else:
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from HiLa.base.config import Config, as_relative
from HiLa.base.trainer import StepOutput, Trainer
from HiLa.utils import create_experiment_dir, save_metrics, set_seed, setup_logging

from spanishbcbl.data import (
    build_spanish_datasets_from_cache,
    load_label_maps,
    load_text_embeddings,
)
from spanishbcbl.model import Model

_DEFAULT_CONFIG = _SCRIPT_DIR / "configs" / "3branch_seed0.yaml"

_VAL_HIT_KEYS: tuple[str, ...] = (
    "sequence",
    "word",
    "word_top5",
    "order",
    "order_valid",
    "finger",
    "finger_valid",
    "session",
    "session_valid",
    "subject",
    "subject_valid",
)


def _loss_scalar(name: str, value: Any, *, default: float | None = None) -> float:
    if value is None:
        if default is None:
            raise ValueError(f"training.loss.{name} is required")
        return float(default)
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return float(value)
    raise TypeError(f"training.loss.{name} must be a number, got {type(value).__name__}")


def _scheduled_beta_weight(cfg: Any, epoch: int) -> float:
    first_epochs = int(getattr(cfg, "first_epochs", 0))
    transition_epochs = int(getattr(cfg, "transition_epochs", 0))
    start_weight = float(getattr(cfg, "start_weight", 0.0))
    end_weight = float(getattr(cfg, "end_weight", start_weight))
    if epoch < first_epochs:
        return start_weight
    if transition_epochs > 0 and epoch < (first_epochs + transition_epochs):
        frac = float(epoch - first_epochs + 1) / float(transition_epochs)
        frac = max(0.0, min(1.0, frac))
        return start_weight + (end_weight - start_weight) * frac
    return end_weight


def _mode(loss_cfg: Any, *names: str, default: str = "ce") -> str:
    for name in names:
        raw = getattr(loss_cfg, name, None)
        if raw is not None:
            return str(raw).strip().lower()
    return default


def _require_mse(mode: str) -> None:
    if mode != "mse":
        raise ValueError(
            f"training.loss.word_mode={mode!r} is not supported. Use word_mode: mse."
        )


def _require_sentence_ce(mode: str) -> None:
    if mode != "ce":
        raise ValueError(
            f"training.loss.sentence_mode={mode!r} is not supported. Use sentence_mode: ce."
        )


def _embed_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE on L2-normalized embeddings."""
    pred_n = F.normalize(pred.float(), dim=-1)
    tgt_n = F.normalize(target.float(), dim=-1)
    return F.mse_loss(pred_n, tgt_n)


def _retrieval_pred(pred: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    sims = F.normalize(pred.float(), dim=-1) @ F.normalize(bank.float(), dim=-1).T
    return sims.argmax(dim=-1)


def _retrieval_topk_hits(
    pred: torch.Tensor, bank: torch.Tensor, word_id: torch.Tensor, *, k: int = 5
) -> torch.Tensor:
    sims = F.normalize(pred.float(), dim=-1) @ F.normalize(bank.float(), dim=-1).T
    k = min(int(k), int(sims.shape[-1]))
    topk = sims.topk(k, dim=-1).indices
    targets = word_id.long().unsqueeze(-1)
    return (topk == targets).any(dim=-1).sum().float()


def _class_logits(logits: torch.Tensor) -> torch.Tensor:
    """Collapse per-timestep logits to one vector per batch row for CE / top-1."""
    if logits.ndim == 3:
        return logits.mean(dim=1)
    if logits.ndim > 2:
        return logits.reshape(logits.shape[0], -1)
    return logits


def _pred_hit_counts(
    out: dict[str, torch.Tensor],
    finger_id: torch.Tensor,
    sentence_id: torch.Tensor,
    word_id: torch.Tensor,
    order_id: torch.Tensor | None,
    session_id: torch.Tensor | None = None,
    subject_id: torch.Tensor | None = None,
    *,
    word_pred: torch.Tensor | None = None,
    word_top5_hits: torch.Tensor | None = None,
    sentence_pred: torch.Tensor | None = None,
) -> dict[str, float]:
    with torch.no_grad():
        if sentence_pred is not None:
            seq_hits = (sentence_pred == sentence_id.long()).sum().float()
        elif out.get("sentence_logits") is not None or out.get("sequence_logits") is not None:
            logits = out.get("sentence_logits")
            if logits is None:
                logits = out["sequence_logits"]
            seq_hits = (
                _class_logits(logits).argmax(dim=-1) == sentence_id.long()
            ).sum().float()
        else:
            seq_hits = finger_id.new_tensor(0.0)

        if word_pred is not None:
            word_hits = (word_pred == word_id.long()).sum().float()
        elif out.get("word_logits") is not None:
            word_hits = (
                _class_logits(out["word_logits"]).argmax(dim=-1) == word_id.long()
            ).sum().float()
        else:
            word_hits = finger_id.new_tensor(0.0)

        if word_top5_hits is not None:
            word5_hits = word_top5_hits
        else:
            word5_hits = finger_id.new_tensor(0.0)

        vf = finger_id >= 0
        if bool(vf.any()):
            finger_pred = out["finger_logits"][vf].argmax(dim=-1)
            finger_hits = (finger_pred == finger_id[vf].long()).sum().float()
            finger_valid = vf.sum().float()
        else:
            finger_hits = finger_id.new_tensor(0.0)
            finger_valid = finger_id.new_tensor(0.0)
        order_hits = finger_id.new_tensor(0.0)
        order_valid = finger_id.new_tensor(0.0)
        if order_id is not None and out.get("order_logits") is not None:
            vp = order_id >= 0
            if bool(vp.any()):
                order_hits = (
                    out["order_logits"][vp].argmax(dim=-1) == order_id[vp].long()
                ).sum().float()
                order_valid = vp.sum().float()
        session_hits = finger_id.new_tensor(0.0)
        session_valid = finger_id.new_tensor(0.0)
        if session_id is not None and out.get("session_logits") is not None:
            session_hits = (
                out["session_logits"].argmax(dim=-1) == session_id.long()
            ).sum().float()
            session_valid = session_id.new_tensor(float(session_id.numel()))
        subject_hits = finger_id.new_tensor(0.0)
        subject_valid = finger_id.new_tensor(0.0)
        if subject_id is not None and out.get("subject_logits") is not None:
            subject_hits = (
                out["subject_logits"].argmax(dim=-1) == subject_id.long()
            ).sum().float()
            subject_valid = subject_id.new_tensor(float(subject_id.numel()))
    return {
        "sequence": float(seq_hits),
        "word": float(word_hits),
        "word_top5": float(word5_hits),
        "finger": float(finger_hits),
        "finger_valid": float(finger_valid),
        "order": float(order_hits),
        "order_valid": float(order_valid),
        "session": float(session_hits),
        "session_valid": float(session_valid),
        "subject": float(subject_hits),
        "subject_valid": float(subject_valid),
    }


def _subject_align_l2_penalty(model: Model) -> torch.Tensor:
    """Mean squared value over subject-alignment weights (stable across align width)."""
    align = getattr(model, "meg_subject_align", None)
    if align is None or not bool(getattr(model, "meg_subject_align_enabled", False)):
        ref = next(model.parameters())
        return ref.new_tensor(0.0)
    numel = 0
    acc: torch.Tensor | None = None
    for p in align.parameters():
        if not p.requires_grad:
            continue
        term = p.pow(2).sum()
        acc = term if acc is None else acc + term
        numel += int(p.numel())
    if acc is None or numel <= 0:
        return next(model.parameters()).new_tensor(0.0)
    return acc / float(numel)


def _compute_loss(
    model: Model,
    meg: torch.Tensor,
    subject_id: torch.Tensor,
    finger_id: torch.Tensor,
    sentence_id: torch.Tensor,
    word_id: torch.Tensor,
    order_id: torch.Tensor | None,
    ctx_word_index: torch.Tensor | None,
    epoch: int,
    loss_cfg: Any,
    *,
    word_bank: torch.Tensor | None = None,
    word_retrieval_bank: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float], dict[str, float]]:
    w_seq = _loss_scalar("sentence", getattr(loss_cfg, "sentence", None), default=0.0)
    w_word = _loss_scalar("word", getattr(loss_cfg, "word", None), default=0.5)
    key_cfg = getattr(loss_cfg, "key", None)
    if key_cfg is None:
        key_cfg = getattr(loss_cfg, "finger", None)
    w_key = _loss_scalar("key", key_cfg, default=3.0)
    w_order = _loss_scalar("order", getattr(loss_cfg, "order", None), default=1.0)
    w_subject = _loss_scalar("subject", getattr(loss_cfg, "subject", None), default=0.0)
    w_subject_align_l2 = _loss_scalar(
        "subject_align_l2", getattr(loss_cfg, "subject_align_l2", None), default=0.0
    )
    beta_cfg = getattr(loss_cfg, "beta", None)
    if beta_cfg is None:
        raise ValueError("training.loss.beta is required")
    w_kl = _scheduled_beta_weight(beta_cfg, epoch)

    word_mode = _mode(loss_cfg, "word_mode", default="mse")
    sentence_mode = _mode(loss_cfg, "sentence_mode", "sequence_mode", default="ce")

    out = model(meg, subject_id)

    loss_seq = meg.new_tensor(0.0)
    sentence_pred = None
    _require_sentence_ce(sentence_mode)
    logits = out.get("sentence_logits")
    if logits is None:
        logits = out.get("sequence_logits")
    if logits is not None:
        logits_2d = _class_logits(logits)
        loss_seq = F.cross_entropy(logits_2d, sentence_id.long())
        with torch.no_grad():
            sentence_pred = logits_2d.argmax(dim=-1)

    loss_word = meg.new_tensor(0.0)
    word_pred = None
    word_top5_hits = None
    _require_mse(word_mode)
    if word_bank is None or out.get("word_embed") is None:
        if w_word > 0.0:
            raise RuntimeError("word mse requires an embedding bank and a word_embed head")
    else:
        kind = str(getattr(loss_cfg, "word_embed", "isolated") or "isolated").strip().lower()
        if kind in {"contextual", "ctx"}:
            if ctx_word_index is None:
                if w_word > 0.0:
                    raise RuntimeError("contextual word mse needs ctx_word_index")
            else:
                valid = ctx_word_index >= 0
                if bool(valid.any()):
                    loss_word = _embed_mse_loss(
                        out["word_embed"][valid],
                        word_bank[ctx_word_index[valid].long()],
                    )
        else:
            valid = word_id >= 0
            loss_word = _embed_mse_loss(
                out["word_embed"][valid],
                word_bank[word_id[valid].long()],
            )
        ret_bank = word_retrieval_bank if word_retrieval_bank is not None else word_bank
        with torch.no_grad():
            if ret_bank is not None and ret_bank.shape[0] == int(model.n_word_classes):
                word_pred = _retrieval_pred(out["word_embed"], ret_bank)
                word_top5_hits = _retrieval_topk_hits(out["word_embed"], ret_bank, word_id)

    valid_finger = finger_id >= 0
    if bool(valid_finger.any()):
        logits = out["finger_logits"][valid_finger]
        targets = finger_id[valid_finger].long()
        loss_key = F.cross_entropy(logits, targets)
    else:
        loss_key = meg.new_tensor(0.0)
    loss_order = meg.new_tensor(0.0)
    if order_id is not None and out.get("order_logits") is not None:
        valid_order = order_id >= 0
        if bool(valid_order.any()):
            loss_order = F.cross_entropy(
                out["order_logits"][valid_order],
                order_id[valid_order].long(),
            )
    if w_subject > 0.0 and out.get("subject_logits") is not None:
        loss_subject = F.cross_entropy(out["subject_logits"], subject_id.long())
    else:
        loss_subject = meg.new_tensor(0.0)
    kl_enc = out["kl_encoder"]

    total = (
        w_seq * loss_seq
        + w_word * loss_word
        + w_key * loss_key
        + w_order * loss_order
        + w_subject * loss_subject
    )
    if w_kl > 0:
        total = total + w_kl * kl_enc
    kl_term = (w_kl * kl_enc) if (w_kl > 0) else kl_enc.new_tensor(0.0)

    loss_subject_align_l2 = meg.new_tensor(0.0)
    if w_subject_align_l2 > 0.0:
        loss_subject_align_l2 = _subject_align_l2_penalty(model)
        total = total + w_subject_align_l2 * loss_subject_align_l2

    scalars = {
        "sequence_ce": float(loss_seq.detach().item()),
        "sentence_ce": float(loss_seq.detach().item()),
        "word_ce": float(loss_word.detach().item()),
        "key_ce": float(loss_key.detach().item()),
        "order_ce": float(loss_order.detach().item()),
        "subject_ce": float(loss_subject.detach().item()),
        "kl_encoder": float(kl_enc.detach().item()),
        "kl_term": float(kl_term.detach().item()),
        "subject_align_l2": float(loss_subject_align_l2.detach().item()),
        "w_subject_align_l2": float(w_subject_align_l2),
        "w_seq": float(w_seq),
        "w_word": float(w_word),
        "w_key": float(w_key),
        "w_order": float(w_order),
        "w_subject": float(w_subject),
        "w_kl": float(w_kl),
    }
    hits = _pred_hit_counts(
        out,
        finger_id,
        sentence_id,
        word_id,
        order_id,
        None,
        subject_id if w_subject > 0 else None,
        word_pred=word_pred,
        word_top5_hits=word_top5_hits,
        sentence_pred=sentence_pred,
    )
    return total, scalars, hits


class EncoderTrainer(Trainer):
    def __init__(
        self,
        model: Model,
        optimizer: torch.optim.Optimizer,
        config: Config,
        device: torch.device,
        logger: logging.Logger,
        *,
        word_bank: torch.Tensor | None = None,
        word_retrieval_bank: torch.Tensor | None = None,
    ) -> None:
        super().__init__(model, optimizer, None, config, device)
        self.logger = logger
        self._loss_cfg = config.training.loss
        self._word_bank = word_bank
        self._word_retrieval_bank = word_retrieval_bank

    def _batch_tensors(self, batch: Any):
        inputs, targets = batch
        order_id = targets.get("char_in_word")
        if order_id is None:
            order_id = targets.get("press_order")
        sentence_id = targets.get("sentence_id")
        if sentence_id is None:
            sentence_id = targets["sequence_id"]
        return (
            inputs["meg"],
            inputs["subject_id"],
            targets["finger_id"],
            sentence_id,
            targets["word_id"],
            targets["trial_id"],
            order_id,
            targets.get("ctx_word_index"),
        )

    def _loss_from_batch(self, batch: Any) -> tuple[torch.Tensor, dict[str, float], dict[str, float], int]:
        (
            meg,
            subject_id,
            finger_id,
            sentence_id,
            word_id,
            _trial,
            order_id,
            ctx_word_index,
        ) = self._batch_tensors(batch)
        loss, metrics, hits = _compute_loss(
            self.model,
            meg,
            subject_id,
            finger_id,
            sentence_id,
            word_id,
            order_id,
            ctx_word_index,
            self.current_epoch,
            self._loss_cfg,
            word_bank=self._word_bank,
            word_retrieval_bank=self._word_retrieval_bank,
        )
        return loss, metrics, hits, int(meg.shape[0])

    def compute_train_step(self, batch: Any) -> StepOutput:
        loss, metrics, hits, bs = self._loss_from_batch(batch)
        scalars = {"train_loss": float(loss.item())}
        for k, v in metrics.items():
            scalars[f"train_{k}"] = float(v)
        return StepOutput(
            loss=loss, scalars=scalars, batch_size=int(bs), artifacts={"_train_hits": hits}
        )

    def train_epoch(self, train_loader: DataLoader) -> dict[str, float]:
        self.model.train()
        sums: dict[str, float] = {}
        n_batches = 0
        n_samples = 0
        h_acc = {k: 0.0 for k in _VAL_HIT_KEYS}
        for batch_idx, batch in enumerate(train_loader):
            batch = self._prepare_batch(batch)
            self.optimizer.zero_grad()
            out = self.compute_train_step(batch)
            out.loss.backward()
            self.optimizer.step()
            th = (out.artifacts or {}).get("_train_hits")
            if isinstance(th, dict):
                for k in _VAL_HIT_KEYS:
                    h_acc[k] += float(th.get(k, 0.0))
            for k, v in out.scalars.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            n_batches += 1
            n_samples += int(out.batch_size)
            self._call_callbacks(
                "on_batch_end",
                {"batch_idx": batch_idx, "loss": float(out.loss.item()), "scalars": dict(out.scalars)},
            )
        if n_batches == 0:
            return {}
        metrics = {k: sums[k] / n_batches for k in sums}
        fv = h_acc["finger_valid"]
        metrics["train_key_acc"] = h_acc["finger"] / fv if fv > 0.0 else float("nan")
        metrics["train_finger_acc"] = metrics["train_key_acc"]
        sv = h_acc["session_valid"]
        metrics["train_session_acc"] = h_acc["session"] / sv if sv > 0.0 else float("nan")
        subv = h_acc["subject_valid"]
        metrics["train_subject_acc"] = h_acc["subject"] / subv if subv > 0.0 else float("nan")
        ns = max(n_samples, 1)
        metrics["train_sentence_acc"] = h_acc["sequence"] / ns
        metrics["train_word_acc"] = h_acc["word"] / ns
        metrics["train_word_top5_acc"] = h_acc["word_top5"] / ns
        return metrics

    def compute_val_step(self, batch: Any) -> StepOutput:
        loss, metrics, hits, bs = self._loss_from_batch(batch)
        scalars = {"val_loss": float(loss.item()) * bs}
        for k, v in metrics.items():
            scalars[f"val_{k}"] = float(v) * bs
        return StepOutput(loss=loss, scalars=scalars, batch_size=bs, artifacts={"_val_hits": hits})

    def validate_epoch(self, val_loader: DataLoader) -> tuple[dict[str, float], list[dict[str, Any]]]:
        self.model.eval()
        sums: dict[str, float] = {}
        n_samples = 0
        artifact_parts: list[dict[str, Any]] = []
        h_acc = {k: 0.0 for k in _VAL_HIT_KEYS}
        with torch.no_grad():
            for batch in val_loader:
                batch = self._prepare_batch(batch)
                out = self.compute_val_step(batch)
                bs = int(out.batch_size)
                vh = (out.artifacts or {}).get("_val_hits")
                if isinstance(vh, dict):
                    for k in _VAL_HIT_KEYS:
                        h_acc[k] += float(vh.get(k, 0.0))
                if bs > 0:
                    n_samples += bs
                for k, v in out.scalars.items():
                    sums[k] = sums.get(k, 0.0) + float(v)
                if out.artifacts:
                    artifact_parts.append(out.artifacts)
        ns = max(n_samples, 1)
        metrics = {k: sums[k] / ns for k in sums}
        fv, fo = h_acc["finger_valid"], h_acc["order_valid"]
        metrics["val_sentence_acc"] = h_acc["sequence"] / ns
        metrics["val_sequence_acc"] = metrics["val_sentence_acc"]
        metrics["val_word_acc"] = h_acc["word"] / ns
        metrics["val_word_top5_acc"] = h_acc["word_top5"] / ns
        metrics["val_key_acc"] = h_acc["finger"] / fv if fv > 0.0 else float("nan")
        metrics["val_finger_acc"] = metrics["val_key_acc"]
        metrics["val_order_acc"] = h_acc["order"] / fo if fo > 0.0 else float("nan")
        sv = h_acc["session_valid"]
        metrics["val_session_acc"] = h_acc["session"] / sv if sv > 0.0 else float("nan")
        subv = h_acc["subject_valid"]
        metrics["val_subject_acc"] = h_acc["subject"] / subv if subv > 0.0 else float("nan")
        return metrics, artifact_parts

    def best_epoch_summary(self) -> dict[str, Any] | None:
        scores = list(self.val_losses)
        if not scores:
            return None
        mode = str(self.monitor_mode or "min").strip().lower()
        idx = int(max(range(len(scores)), key=lambda i: scores[i])) if mode == "max" else int(
            min(range(len(scores)), key=lambda i: scores[i])
        )
        train_losses = list(self.train_losses)
        tl = float(train_losses[idx]) if idx < len(train_losses) else float("nan")
        return {
            "best_epoch_0based": idx,
            "best_epoch_1based": idx + 1,
            "best_score": float(scores[idx]),
            "train_loss_at_best": tl,
            "n_epochs_validated": len(scores),
            "monitor": self.monitor,
            "monitor_mode": mode,
        }

    def _log_epoch(
        self,
        epoch: int,
        _num_epochs: int,
        train_metrics: dict[str, float],
        val_metrics: dict[str, float] | None,
    ) -> None:
        vm = val_metrics or {}
        nan = float("nan")

        def tm(k: str) -> float:
            return float(train_metrics.get("train_" + k, 0.0))

        def vmf(k: str, default: float = 0.0) -> float:
            return float(vm.get(k, default))

        def vma(k: str) -> float:
            return float(vm.get(k, nan))

        self.logger.info(
            "Epoch %d\n"
            "  weights[seq=%.3f, word=%.3f, key=%.3f, order=%.3f, kl=%.6f]\n"
            "  train[total=%.6f, seq=%.6f, word=%.6f, key=%.6f, order=%.6f, kl=%.6f]\n"
            "  val  [total=%.6f, seq=%.6f, word=%.6f, key=%.6f, order=%.6f, kl=%.6f]\n"
            "  train/val acc [key=%.4f/%.4f, sentence=%.4f, word=%.4f, order=%.4f]\n",
            epoch + 1,
            tm("w_seq"),
            tm("w_word"),
            tm("w_key"),
            tm("w_order"),
            tm("w_kl"),
            tm("loss"),
            tm("sequence_ce"),
            tm("word_ce"),
            tm("key_ce"),
            tm("order_ce"),
            tm("kl_encoder"),
            vmf("val_loss"),
            vmf("val_sequence_ce"),
            vmf("val_word_ce"),
            vmf("val_key_ce"),
            vmf("val_order_ce"),
            vmf("val_kl_encoder"),
            float(train_metrics.get("train_key_acc", nan)),
            vma("val_key_acc"),
            vma("val_sentence_acc"),
            vma("val_word_acc"),
            vma("val_order_acc"),
        )


def _session_subject_ids(maps: dict[str, Any]) -> list[str]:
    slots = maps.get("session_slots")
    if not slots:
        n = int(maps.get("n_subjects", 46))
        return [f"session_{i}" for i in range(n)]
    return list(slots)


def run_training(config: Config, seed: int) -> dict[str, Any]:
    set_seed(int(seed))
    setattr(config.data, "seed", int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = create_experiment_dir(config=config, create_subdirs=True)
    logger = setup_logging(config.paths.exp_dir, log_file="train.log")
    logger.info("SpanishBCBL HiLa training seed=%d device=%s", int(seed), device)

    w = config.data.window
    cache_npz = Path(str(getattr(w, "cache_npz", "") or "").strip())
    if not cache_npz.is_absolute():
        cache_npz = Path(config.paths.root) / cache_npz
    cache_npz = as_relative(cache_npz)
    if not cache_npz.exists():
        raise FileNotFoundError(f"Cache npz not found: {cache_npz}")

    maps = load_label_maps(cache_npz)
    person_ids = [str(s) for s in (maps.get("subject_ids") or [])]
    if not person_ids:
        person_ids = [f"S{i}" for i in range(int(maps.get("n_subjects", 0) or 0))]
    requested = [str(s) for s in (getattr(config.data, "subject_ids", None) or [])]
    all_slots = _session_subject_ids(maps)
    if requested and set(requested).issubset(set(person_ids)):
        active_people = requested
        logger.info("Subject filter: %d/%d people", len(active_people), len(person_ids))
    elif (
        requested
        and set(requested).issubset(set(all_slots))
        and len(set(requested)) < len(all_slots)
    ):
        setattr(config.data, "active_session_slots", requested)
        active_people = person_ids
        logger.info("Session-slot filter: %d slots", len(requested))
    else:
        active_people = person_ids
    setattr(config.data, "subject_ids", active_people)

    train_ds, val_ds, test_ds, info = build_spanish_datasets_from_cache(config, cache_npz, logger)
    setattr(config.data, "subject_ids", list(info.get("person_ids") or active_people))
    setattr(config.data, "window_len_steps", int(info["window_len_steps"]))
    setattr(config.data, "n_meg_channels", int(info["n_meg_channels"]))
    n_sessions = int(info.get("n_sessions", maps.get("n_sessions", 2)))
    setattr(config.data, "n_sessions", n_sessions)
    setattr(
        config.data,
        "session_ids",
        list(maps.get("session_ids") or [f"session_{i + 1}" for i in range(n_sessions)]),
    )
    setattr(config.model, "n_session_classes", n_sessions)
    n_sent = int(maps.get("n_sentence_classes") or maps["n_sequence_classes"])
    setattr(config.model, "n_sentence_classes", n_sent)
    setattr(config.model, "n_sequence_classes", n_sent)
    setattr(config.model, "n_word_classes", int(maps["n_word_classes"]))
    setattr(config.model, "n_finger_classes", int(maps["n_key_classes"]))
    order_arr = np.asarray(info.get("char_in_word", info["press_order"]), dtype=np.int64)
    order_pos = order_arr[order_arr >= 0]
    n_order = int(order_pos.max() + 1) if order_pos.size else 1
    setattr(config.model, "n_order_classes", n_order)

    loss_cfg = config.training.loss
    word_mode = _mode(loss_cfg, "word_mode", default="mse")
    sentence_mode = _mode(loss_cfg, "sentence_mode", "sequence_mode", default="ce")
    _require_sentence_ce(sentence_mode)
    _require_mse(word_mode)
    emb_rel = str(getattr(getattr(config.data, "text_embeddings", None), "npz", "") or "").strip()
    if not emb_rel:
        emb_rel = str(getattr(config.data, "text_embeddings_npz", "") or "").strip()
    if not emb_rel:
        raise ValueError("data.text_embeddings.npz is required for word_mode mse")
    emb_path = Path(emb_rel)
    if not emb_path.is_absolute():
        emb_path = Path(config.paths.root) / emb_path
    emb_path = as_relative(emb_path)
    emb = load_text_embeddings(emb_path)
    kind = str(getattr(loss_cfg, "word_embed", "isolated") or "isolated").strip().lower()
    if kind in {"contextual", "ctx"}:
        word_bank_arr = emb["word_contextual"]
    else:
        word_bank_arr = emb["word_isolated"]
    setattr(config.model, "word_embed_dim", int(word_bank_arr.shape[1]))
    if kind in {"contextual", "ctx"}:
        word_bank = torch.tensor(emb["word_contextual"], dtype=torch.float32, device=device)
    else:
        word_bank = torch.tensor(emb["word_isolated"], dtype=torch.float32, device=device)
    word_retrieval_bank = torch.tensor(emb["word_isolated"], dtype=torch.float32, device=device)
    logger.info(
        "Text embeddings: %s word_mode=%s word_embed=%s sentence_mode=%s",
        emb_path,
        word_mode,
        kind,
        sentence_mode,
    )

    logger.info(
        "Classes: key=%d sentence=%d word=%d char_in_word=%d subjects=%d sessions=%d "
        "word_mode=%s sentence_mode=%s",
        int(config.model.n_finger_classes),
        int(config.model.n_sentence_classes),
        int(config.model.n_word_classes),
        int(config.model.n_order_classes),
        len(config.data.subject_ids),
        n_sessions,
        word_mode,
        sentence_mode,
    )
    config.to_yaml(Path(config.paths.exp_dir) / "config.yaml")

    batch_size = int(config.training.batch_size)
    max_windows_per_epoch = int(getattr(config.training, "max_windows_per_epoch", 0) or 0)
    if max_windows_per_epoch > 0:
        n_train = len(train_ds)
        num_samples = min(max_windows_per_epoch, n_train)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=RandomSampler(train_ds, replacement=False, num_samples=num_samples),
            num_workers=0,
        )
        logger.info("Capping train windows/epoch: %d/%d", num_samples, n_train)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)

    max_val = int(getattr(config.training, "max_val_windows_per_epoch", 0) or 0)
    val_batch_size = min(batch_size, len(val_ds)) if len(val_ds) > 0 else batch_size
    if max_val > 0:
        n_take = min(max_val, len(val_ds))
        val_loader = DataLoader(
            val_ds,
            batch_size=min(val_batch_size, n_take),
            sampler=RandomSampler(val_ds, replacement=False, num_samples=n_take),
            num_workers=0,
        )
        logger.info("Capping val windows/epoch: %d/%d", n_take, len(val_ds))
    else:
        val_loader = DataLoader(val_ds, batch_size=val_batch_size, shuffle=False, num_workers=0)

    model = Model(config).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(
        params,
        lr=float(config.training.learning_rate),
        weight_decay=float(getattr(config.training, "weight_decay", 0)),
    )
    trainer = EncoderTrainer(
        model=model,
        optimizer=optimizer,
        config=config,
        device=device,
        logger=logger,
        word_bank=word_bank,
        word_retrieval_bank=word_retrieval_bank,
    )
    mon = str(getattr(config.training, "monitor", "val_key_acc") or "val_key_acc").strip().lower()
    mode = str(getattr(config.training, "monitor_mode", "max") or "max").strip().lower()
    trainer.monitor = mon
    trainer.monitor_mode = mode
    trainer.save_last = False
    trainer.train(
        train_loader,
        val_loader,
        num_epochs=int(getattr(config.training, "num_epochs", 50)),
        verbose=True,
    )

    bes = trainer.best_epoch_summary()
    full_val_loader = DataLoader(val_ds, batch_size=val_batch_size, shuffle=False, num_workers=0)
    full_val_metrics, _ = trainer.validate_epoch(full_val_loader)
    train_aux_cap = int(getattr(config.training, "max_train_aux_metric_windows", 8192) or 8192)
    if train_aux_cap > 0 and len(train_ds) > 0:
        n_aux = min(train_aux_cap, len(train_ds))
        train_aux_loader = DataLoader(
            train_ds,
            batch_size=min(batch_size, n_aux),
            sampler=RandomSampler(train_ds, replacement=False, num_samples=n_aux),
            shuffle=False,
            num_workers=0,
        )
        logger.info("Train aux metrics: %d/%d windows (b2q val/test sentence types are held out)", n_aux, len(train_ds))
    else:
        train_aux_loader = DataLoader(
            train_ds,
            batch_size=min(batch_size, len(train_ds)),
            shuffle=False,
            num_workers=0,
        )
    full_train_aux_metrics, _ = trainer.validate_epoch(train_aux_loader)
    full_test_metrics: dict[str, float] = {}
    if test_ds is not None and len(test_ds) > 0:
        test_batch_size = min(batch_size, len(test_ds))
        full_test_loader = DataLoader(
            test_ds, batch_size=test_batch_size, shuffle=False, num_workers=0
        )
        full_test_metrics, _ = trainer.validate_epoch(full_test_loader)
        full_test_metrics = {
            (k.replace("val_", "test_", 1) if k.startswith("val_") else k): v
            for k, v in full_test_metrics.items()
        }
    metrics = {
        "seed": int(seed),
        "best_epoch": bes["best_epoch_1based"] if bes else None,
        "best_score": bes["best_score"] if bes else None,
        "checkpoint_monitor": trainer.monitor,
        "final_val_key_acc": full_val_metrics.get("val_key_acc"),
        "final_val_order_acc": full_val_metrics.get("val_order_acc"),
        "final_val_sentence_acc": full_val_metrics.get("val_sentence_acc"),
        "final_val_word_acc": full_val_metrics.get("val_word_acc"),
        "final_val_loss_full": full_val_metrics.get("val_loss"),
        "final_test_key_acc": full_test_metrics.get("test_key_acc"),
        "final_test_order_acc": full_test_metrics.get("test_order_acc"),
        "final_test_sentence_acc": full_test_metrics.get("test_sentence_acc"),
        "final_test_word_acc": full_test_metrics.get("test_word_acc"),
        "final_test_word_top5_acc": full_test_metrics.get("test_word_top5_acc"),
        "final_test_word_mse": full_test_metrics.get("test_word_ce"),
        "final_train_sentence_acc": full_train_aux_metrics.get("val_sentence_acc"),
        "final_train_word_acc": full_train_aux_metrics.get("val_word_acc"),
        "final_test_loss_full": full_test_metrics.get("test_loss"),
        "train_aux_metric_windows": min(train_aux_cap, len(train_ds)) if train_aux_cap > 0 else len(train_ds),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds) if test_ds is not None else 0,
    }
    for k, v in full_val_metrics.items():
        metrics[f"full_{k}"] = v
    for k, v in full_test_metrics.items():
        metrics[f"full_{k}"] = v
    out_path = Path(config.paths.results) / "summary.json"
    save_metrics(metrics, out_path)
    save_metrics(metrics, Path(config.paths.results) / "train_metrics.json")

    def _f(key: str) -> float:
        v = metrics.get(key)
        return float(v) if v is not None else float("nan")

    logger.info(
        "Done. val_key_acc=%.4f test_key_acc=%.4f order_val=%.4f → %s",
        _f("final_val_key_acc"),
        _f("final_test_key_acc"),
        _f("final_val_order_acc"),
        out_path,
    )
    return metrics


def main() -> Any:
    parser = argparse.ArgumentParser(description="Train HiLa on SpanishBCBL")
    parser.add_argument("--config", type=str, default=str(_DEFAULT_CONFIG))
    parser.add_argument("--seed", type=int, nargs="+", default=None)
    args = parser.parse_args()
    config = Config.from_yaml(args.config)
    seeds = [int(s) for s in args.seed] if args.seed is not None else [int(getattr(config.data, "seed", 0))]
    if len(seeds) == 1:
        return run_training(config, seeds[0])
    return [run_training(config.copy(), s) for s in seeds]


if __name__ == "__main__":
    main()
