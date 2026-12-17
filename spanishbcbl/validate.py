"""Score the SpanishBCBL validation sample with the saved checkpoint."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

_SCRIPT_DIR = Path(os.path.relpath(Path(__file__).resolve().parent))
_PROJECT_ROOT = Path(os.path.relpath(Path(__file__).resolve().parents[1]))
for candidate in [Path.cwd(), _PROJECT_ROOT]:
    src = candidate / "src"
    if (src / "HiLa").exists():
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break
else:
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from HiLa.base.config import Config

from spanishbcbl.data import KeypressWindowDataset, load_spanish_cache
from spanishbcbl.model import Model

_DEFAULT_CONFIG = _SCRIPT_DIR / "configs" / "3branch_seed0.yaml"
_DEFAULT_CHECKPOINT = _SCRIPT_DIR / "checkpoints" / "best_checkpoint.pth"
_DEFAULT_NPZ = _PROJECT_ROOT / "data" / "SpanishBCBL" / "processed" / "val_trials_sample.npz"


def _hits(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    valid = target >= 0
    if not bool(valid.any()):
        return 0.0, 0.0
    hits = (pred[valid] == target[valid]).sum().item()
    return float(hits), float(valid.sum().item())


def _rate(hits: float, total: float) -> str:
    if total <= 0:
        return "n/a"
    return f"{hits / total:.4f} ({int(hits)}/{int(total)})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SpanishBCBL validation sample.")
    parser.add_argument("--config", type=str, default=str(_DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", type=str, default=str(_DEFAULT_CHECKPOINT))
    parser.add_argument("--npz", type=str, default=str(_DEFAULT_NPZ))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    config = Config.from_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    npz_path = Path(args.npz)
    normalize = bool(getattr(getattr(config.data, "preprocess", None), "normalize_meg", False))
    cache = load_spanish_cache(npz_path, normalize_meg=normalize)
    dataset = KeypressWindowDataset(
        cache.meg_windows,
        cache.finger_ids,
        cache.subject_id,
        cache.session_id,
        cache.sentence_id,
        cache.word_ids,
        cache.word_pos,
        cache.trial_id_global,
        cache.char_in_word,
        cache.char_in_sentence,
        cache.press_overlap_fraction,
    )
    loader = DataLoader(dataset, batch_size=int(args.batch_size), shuffle=False, num_workers=0)

    key_hits = order_hits = sentence_hits = 0.0
    key_n = order_n = sentence_n = 0.0
    with torch.no_grad():
        for inputs, targets in loader:
            out = model(inputs["meg"].to(device), inputs["subject_id"].to(device))
            finger = targets["finger_id"].to(device)
            order = targets["char_in_word"].to(device)
            sentence = targets["sentence_id"].to(device)
            hits, total = _hits(out["finger_logits"].argmax(dim=-1), finger)
            key_hits += hits
            key_n += total
            hits, total = _hits(out["order_logits"].argmax(dim=-1), order)
            order_hits += hits
            order_n += total
            hits, total = _hits(out["sentence_logits"].argmax(dim=-1), sentence)
            sentence_hits += hits
            sentence_n += total

    n_trials = int(np.unique(cache.trial_id_global).size)
    saved = checkpoint.get("val_key_acc")
    print(f"file: {npz_path}")
    print(f"windows: {len(dataset)}")
    print(f"trials: {n_trials}")
    print(f"device: {device}")
    print(f"key_acc: { _rate(key_hits, key_n) }")
    print(f"order_acc: { _rate(order_hits, order_n) }")
    print(f"sentence_acc: { _rate(sentence_hits, sentence_n) }")
    if saved is not None:
        print(f"checkpoint val_key_acc: {float(saved):.4f} (full validation split, epoch {checkpoint.get('epoch')})")


if __name__ == "__main__":
    main()
