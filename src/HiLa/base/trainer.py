"""
Base trainer for training neural networks.
Handles training loop, optimization, validation, checkpointing, and early stopping.

Subclass typically implements :meth:`compute_train_step` and :meth:`compute_val_step`
returning :class:`StepOutput` (loss tensor + optional scalars + artifacts per batch).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import Config
from HiLa.utils import move_to_device


@dataclass
class StepOutput:
    """One training or validation batch result."""

    loss: torch.Tensor
    """Scalar loss used for backward (train) or monitoring (val)."""
    scalars: Dict[str, float] = field(default_factory=dict)
    """Per-batch metrics; combined by :class:`Trainer` (see train/validate epoch)."""
    artifacts: Optional[Dict[str, Any]] = None
    """Optional payload for epoch-end aggregation (e.g. numpy preds)."""
    batch_size: int = 0
    """Batch size for sample-weighted validation aggregation."""


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: Optional[nn.Module],
        config: Optional[Config] = None,
        device: Optional[torch.device] = None,
        callbacks: Optional[List[Callable]] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.callbacks = callbacks or []

        self.config = config
        if config is None:
            raise ValueError("Trainer requires config")
        self.checkpoint_dir = Path(config.paths.checkpoints)

        t = getattr(config, "training", None)
        self.monitor = str(getattr(t, "monitor", "val_loss") or "val_loss").strip().lower()
        mode = str(getattr(t, "monitor_mode", "min") or "min").strip().lower()
        if mode not in ("min", "max"):
            raise ValueError(f"training.monitor_mode must be 'min' or 'max', got {mode!r}")
        self.monitor_mode = mode

        self.early_stopping_patience = getattr(t, "early_stopping_patience", 60)
        self.min_delta = float(getattr(t, "min_delta", 0.0))
        self.save_best = getattr(t, "save_best", True)
        self.save_last = getattr(t, "save_last", True)
        self.restore_best_weights = getattr(t, "restore_best_weights", True)

        self.current_epoch = 0
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.epoch_metrics: List[Dict[str, Any]] = []
        self._checkpoint_best_score: Optional[float] = None
        self._early_stop_best_score: Optional[float] = None
        self._early_stop_counter: int = 0
        self._early_stop_best_weights: Optional[Dict[str, torch.Tensor]] = None

    def _prepare_batch(self, batch: Any) -> Any:
        return move_to_device(batch, self.device)

    def _compute_loss(self, batch: Any) -> torch.Tensor:
        """Legacy hook: if overridden, default train/val steps delegate here."""
        raise NotImplementedError("Override compute_train_step / compute_val_step or _compute_loss")

    def compute_train_step(self, batch: Any) -> StepOutput:
        loss = self._compute_loss(batch)
        return StepOutput(
            loss=loss,
            scalars={"train_loss": float(loss.item()), "loss": float(loss.item())},
            batch_size=0,
        )

    def compute_val_step(self, batch: Any) -> StepOutput:
        loss = self._compute_loss(batch)
        return StepOutput(
            loss=loss,
            scalars={"val_loss": float(loss.item())},
            batch_size=0,
        )

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        self.model.train()
        sums: Dict[str, float] = {}
        n_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            batch = self._prepare_batch(batch)
            self.optimizer.zero_grad()
            out = self.compute_train_step(batch)
            out.loss.backward()
            self.optimizer.step()

            for k, v in out.scalars.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            n_batches += 1

            self._call_callbacks(
                "on_batch_end",
                {"batch_idx": batch_idx, "loss": float(out.loss.item()), "scalars": dict(out.scalars)},
            )

        if n_batches == 0:
            return {}
        return {k: sums[k] / n_batches for k in sums}

    def validate_epoch(self, val_loader: DataLoader) -> tuple[Dict[str, float], List[Dict[str, Any]]]:
        self.model.eval()
        sums: Dict[str, float] = {}
        n_samples = 0
        n_batches = 0
        artifact_parts: List[Dict[str, Any]] = []

        with torch.no_grad():
            for batch in val_loader:
                batch = self._prepare_batch(batch)
                out = self.compute_val_step(batch)
                bs = int(out.batch_size)
                if bs > 0:
                    n_samples += bs
                    for k, v in out.scalars.items():
                        sums[k] = sums.get(k, 0.0) + float(v)
                else:
                    n_batches += 1
                    for k, v in out.scalars.items():
                        sums[k] = sums.get(k, 0.0) + float(v)
                if out.artifacts:
                    artifact_parts.append(out.artifacts)

        if n_samples > 0:
            metrics = {k: sums[k] / max(n_samples, 1) for k in sums}
        else:
            metrics = {k: sums[k] / max(n_batches, 1) for k in sums}
        return metrics, artifact_parts

    def _monitor_score(self, val_metrics: Optional[Dict[str, float]]) -> Optional[float]:
        if val_metrics is None:
            return None
        key = self.monitor
        if key not in val_metrics:
            # allow common alias
            if key == "val_loss" and "loss" in val_metrics:
                return float(val_metrics["loss"])
            return None
        return float(val_metrics[key])

    def _is_better(self, current: float, best: Optional[float]) -> bool:
        if best is None:
            return True
        if self.monitor_mode == "min":
            return current < best - self.min_delta
        return current > best + self.min_delta

    def _update_early_stop_state(self, score: float) -> bool:
        if self._early_stop_best_score is None:
            self._early_stop_best_score = score
            if self.restore_best_weights:
                self._early_stop_best_weights = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            return False
        if self._is_better(score, self._early_stop_best_score):
            self._early_stop_best_score = score
            self._early_stop_counter = 0
            if self.restore_best_weights:
                self._early_stop_best_weights = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            return False
        self._early_stop_counter += 1
        if self._early_stop_counter >= int(self.early_stopping_patience):
            if self.restore_best_weights and self._early_stop_best_weights is not None:
                state = {k: v.to(self.device) for k, v in self._early_stop_best_weights.items()}
                self.model.load_state_dict(state)
            return True
        return False

    def save_checkpoint(self, path: Path, epoch: int, is_best: bool = False, **kwargs: Any) -> None:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            **kwargs,
        }
        if is_best:
            checkpoint["is_best"] = True
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: Path) -> Dict[str, Any]:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if checkpoint.get("optimizer_state_dict") is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return checkpoint

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        num_epochs: int = 100,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        val_loss = None
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            train_metrics = self.train_epoch(train_loader)
            train_loss = float(train_metrics.get("train_loss", train_metrics.get("loss", 0.0)))
            self.train_losses.append(train_loss)

            val_metrics: Optional[Dict[str, float]] = None
            artifact_parts: List[Dict[str, Any]] = []
            if val_loader is not None:
                val_metrics, artifact_parts = self.validate_epoch(val_loader)
                val_loss = self._monitor_score(val_metrics)
                if val_loss is not None:
                    self.val_losses.append(val_loss)

            row: Dict[str, Any] = {
                "epoch": epoch,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "val_artifact_parts": artifact_parts,
            }
            self.epoch_metrics.append(row)

            self._after_epoch(epoch, train_metrics, val_metrics, artifact_parts)
            callback_data = self._get_epoch_callback_data(epoch, train_metrics, val_metrics)
            self._call_callbacks("on_epoch_end", callback_data)

            if verbose:
                self._log_epoch(epoch, num_epochs, train_metrics, val_metrics)

            score = self._monitor_score(val_metrics)
            if score is not None and self.checkpoint_dir:
                if self.save_last:
                    self.save_checkpoint(
                        self.checkpoint_dir / "last_checkpoint.pth",
                        epoch,
                        is_best=False,
                        **{self.monitor: score},
                    )
                if self.save_best and self._is_better(score, self._checkpoint_best_score):
                    self._checkpoint_best_score = score
                    self.save_checkpoint(
                        self.checkpoint_dir / "best_checkpoint.pth",
                        epoch,
                        is_best=True,
                        **{self.monitor: score},
                    )

            if self.early_stopping_patience is not None and score is not None:
                if self._update_early_stop_state(score):
                    if verbose:
                        logging.getLogger(__name__).info("Early stopping at epoch %d", epoch + 1)
                    break

        if self.checkpoint_dir and self.save_best:
            best_path = self.checkpoint_dir / "best_checkpoint.pth"
            if best_path.exists():
                self.load_checkpoint(best_path)

        self._call_callbacks("on_train_end", {})
        return {
            "train_loss": self.train_losses,
            "val_loss": self.val_losses,
            "epoch_metrics": self.epoch_metrics,
        }

    def _get_epoch_callback_data(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Optional[Dict[str, float]],
    ) -> Dict[str, Any]:
        return {
            "epoch": epoch,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }

    def _log_epoch(
        self,
        epoch: int,
        num_epochs: int,
        train_metrics: Dict[str, float],
        val_metrics: Optional[Dict[str, float]],
    ) -> None:
        tl = train_metrics.get("train_loss", train_metrics.get("loss", 0.0))
        vl = val_metrics.get(self.monitor) if val_metrics else None
        val_str = f"{vl:.4f}" if vl is not None else "N/A"
        logging.getLogger(__name__).info(
            "Epoch %d/%d - train_loss: %.4f, %s: %s",
            epoch + 1,
            num_epochs,
            float(tl),
            self.monitor,
            val_str,
        )

    def _call_callbacks(self, event: str, kwargs: Dict[str, Any]) -> None:
        for callback in self.callbacks:
            if hasattr(callback, event):
                getattr(callback, event)(self, **kwargs)

    def _after_epoch(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Optional[Dict[str, float]],
        artifact_parts: List[Dict[str, Any]],
    ) -> None:
        pass
