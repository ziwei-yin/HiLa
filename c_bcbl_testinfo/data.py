"""Local SpanishBCBL cache loading and sentence-instance train/val split."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SpanishCache:
    meg_windows: np.ndarray
    finger_ids: np.ndarray
    subject_id: np.ndarray  # 0-based merged person (19)
    session_id: np.ndarray  # 0-based visit within recording (0|1)
    slot_indices: np.ndarray  # 1-based (recording, visit) slot; trial uniqueness
    recording_subject: np.ndarray  # original folder "S18", ...
    subject_name: np.ndarray  # merged name "S1", ...
    sentence_id: np.ndarray  # categorical sentence type
    word_ids: np.ndarray
    word_pos: np.ndarray  # word index inside sentence (-1 = space/other)
    trial_id_global: np.ndarray
    char_in_word: np.ndarray  # key index inside the current word
    char_in_sentence: np.ndarray  # key index inside the sentence
    press_overlap_fraction: np.ndarray
    ch_names: np.ndarray
    sentence: np.ndarray  # str per window (Brain2Qwerty sentence text)

    @property
    def sequence_id(self) -> np.ndarray:
        """Legacy alias for sentence_id."""
        return self.sentence_id

    @property
    def subject_indices(self) -> np.ndarray:
        """Legacy alias for slot_indices."""
        return self.slot_indices

    @property
    def press_order(self) -> np.ndarray:
        """Legacy alias for char_in_word."""
        return self.char_in_word


class KeypressWindowDataset(Dataset):
    """One sample = one keypress-centered MEG window with multi-task labels."""

    def __init__(
        self,
        meg_windows: np.ndarray,
        finger_ids: np.ndarray,
        subject_id: np.ndarray,
        session_id: np.ndarray,
        sentence_id: np.ndarray,
        word_ids: np.ndarray,
        word_pos: np.ndarray,
        trial_id: np.ndarray,
        char_in_word: np.ndarray,
        char_in_sentence: np.ndarray,
        press_overlap_fraction: np.ndarray,
        ctx_word_index: np.ndarray | None = None,
    ) -> None:
        self.meg_windows = np.asarray(meg_windows, dtype=np.float32)
        self.finger_ids = np.asarray(finger_ids, dtype=np.int64).ravel()
        self.subject_id = np.asarray(subject_id, dtype=np.int64).ravel()
        self.session_id = np.asarray(session_id, dtype=np.int64).ravel()
        self.sentence_id = np.asarray(sentence_id, dtype=np.int64).ravel()
        self.word_ids = np.asarray(word_ids, dtype=np.int64).ravel()
        self.word_pos = np.asarray(word_pos, dtype=np.int64).ravel()
        self.trial_id = np.asarray(trial_id, dtype=np.int64).ravel()
        self.char_in_word = np.asarray(char_in_word, dtype=np.int64).ravel()
        self.char_in_sentence = np.asarray(char_in_sentence, dtype=np.int64).ravel()
        self.press_overlap_fraction = np.asarray(press_overlap_fraction, dtype=np.float32).ravel()
        n = self.meg_windows.shape[0]
        if ctx_word_index is None:
            self.ctx_word_index = np.full(n, -1, dtype=np.int64)
        else:
            self.ctx_word_index = np.asarray(ctx_word_index, dtype=np.int64).ravel()
        for name, arr in (
            ("finger_ids", self.finger_ids),
            ("subject_id", self.subject_id),
            ("session_id", self.session_id),
            ("sentence_id", self.sentence_id),
            ("word_ids", self.word_ids),
            ("word_pos", self.word_pos),
            ("trial_id", self.trial_id),
            ("char_in_word", self.char_in_word),
            ("char_in_sentence", self.char_in_sentence),
            ("press_overlap_fraction", self.press_overlap_fraction),
            ("ctx_word_index", self.ctx_word_index),
        ):
            if arr.shape[0] != n:
                raise ValueError(f"{name} length {arr.shape[0]} != meg_windows {n}")

    def __len__(self) -> int:
        return int(self.meg_windows.shape[0])

    def __getitem__(self, idx: int):
        inputs = {
            "meg": torch.tensor(self.meg_windows[idx], dtype=torch.float32),
            "subject_id": torch.tensor(int(self.subject_id[idx]), dtype=torch.int64),
            "session_id": torch.tensor(int(self.session_id[idx]), dtype=torch.int64),
        }
        targets = {
            "finger_id": torch.tensor(int(self.finger_ids[idx]), dtype=torch.int64),
            "sentence_id": torch.tensor(int(self.sentence_id[idx]), dtype=torch.int64),
            "sequence_id": torch.tensor(int(self.sentence_id[idx]), dtype=torch.int64),
            "word_id": torch.tensor(int(self.word_ids[idx]), dtype=torch.int64),
            "word_pos": torch.tensor(int(self.word_pos[idx]), dtype=torch.int64),
            "trial_id": torch.tensor(int(self.trial_id[idx]), dtype=torch.int64),
            "char_in_word": torch.tensor(int(self.char_in_word[idx]), dtype=torch.int64),
            "char_in_sentence": torch.tensor(
                int(self.char_in_sentence[idx]), dtype=torch.int64
            ),
            "ctx_word_index": torch.tensor(int(self.ctx_word_index[idx]), dtype=torch.int64),
            "press_overlap_fraction": torch.tensor(
                float(self.press_overlap_fraction[idx]), dtype=torch.float32
            ),
        }
        return inputs, targets


def sentence_trial_group_split(
    subject_ids: np.ndarray,
    trial_ids: np.ndarray,
    train_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split by trial instance within each session-subject. No key-class balancing."""
    subject_ids = np.asarray(subject_ids, dtype=np.int64).ravel()
    trial_ids = np.asarray(trial_ids, dtype=np.int64).ravel()
    if subject_ids.shape[0] != trial_ids.shape[0]:
        raise ValueError("subject/trial arrays must have identical length")
    rng = np.random.default_rng(int(seed))
    train_keys: set[tuple[int, int]] = set()
    val_keys: set[tuple[int, int]] = set()
    for subj in np.unique(subject_ids):
        mask = subject_ids == int(subj)
        trials = np.unique(trial_ids[mask])
        if trials.size == 0:
            continue
        perm = rng.permutation(trials)
        n_train = int(round(float(train_ratio) * float(perm.size)))
        if perm.size > 1:
            n_train = min(max(1, n_train), perm.size - 1)
        else:
            n_train = perm.size
        subj_i = int(subj)
        for tid in perm[:n_train]:
            train_keys.add((subj_i, int(tid)))
        for tid in perm[n_train:]:
            val_keys.add((subj_i, int(tid)))

    train_mask = np.zeros(trial_ids.shape[0], dtype=bool)
    val_mask = np.zeros(trial_ids.shape[0], dtype=bool)
    for i in range(trial_ids.shape[0]):
        key = (int(subject_ids[i]), int(trial_ids[i]))
        if key in train_keys:
            train_mask[i] = True
        elif key in val_keys:
            val_mask[i] = True
    overlap = train_mask & val_mask
    if bool(overlap.any()):
        raise RuntimeError(f"Train/val leakage: {int(overlap.sum())} windows in both splits")
    return np.where(train_mask)[0].astype(np.int64), np.where(val_mask)[0].astype(np.int64)


def balance_windows_per_key(
    idx: np.ndarray,
    finger_ids: np.ndarray,
    seed: int,
    *,
    min_key_count: int = 500,
) -> np.ndarray:
    """Equal windows per key after sentence split (undersample only).

    Keys with fewer than ``min_key_count`` windows in this split are dropped so
    rare letters do not force the whole set down to ~70/key. Eligible keys are
    then undersampled to the same count (``min`` among eligible).
    """
    idx = np.asarray(idx, dtype=np.int64).ravel()
    if idx.size == 0:
        return idx
    finger_ids = np.asarray(finger_ids, dtype=np.int64).ravel()
    labels = finger_ids[idx]
    classes = np.sort(np.unique(labels[labels >= 0]))
    if classes.size == 0:
        return np.zeros(0, dtype=np.int64)
    min_key_count = max(int(min_key_count), 1)
    eligible = [int(c) for c in classes if int(np.sum(labels == c)) >= min_key_count]
    if not eligible:
        # Fall back to all present keys if threshold is too high for this split.
        eligible = [int(c) for c in classes]
    n_take = min(int(np.sum(labels == c)) for c in eligible)
    if n_take <= 0:
        return np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    chosen: list[np.ndarray] = []
    for c in eligible:
        cls_idx = idx[labels == c]
        pick = rng.choice(cls_idx, size=n_take, replace=False)
        chosen.append(np.asarray(pick, dtype=np.int64))
    out = np.concatenate(chosen, axis=0)
    return out[rng.permutation(out.shape[0])]


def normalize_meg_trial_wise(meg: np.ndarray, eps: float = 1e-20) -> np.ndarray:
    """Per-window, per-channel z-score over time (trial_wise / standard).

    SpanishBCBL raw windows are ~1e-12 Tesla; finger HiLa caches are already O(1).
    Must use a tiny ``eps`` (not 1e-6): otherwise Tesla-scale ``std`` is dominated by
    the floor and inputs stay ~1e-6, and training collapses to the majority key.
    """
    x = np.asarray(meg, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"Expected meg [N,T,C], got {x.shape}")
    mu = x.mean(axis=1, keepdims=True)
    sig = x.std(axis=1, keepdims=True)
    sig = np.maximum(sig, float(eps))
    return ((x - mu) / sig).astype(np.float32, copy=False)


def load_spanish_cache(npz_path: Path, *, normalize_meg: bool = False) -> SpanishCache:
    loaded = np.load(npz_path, allow_pickle=True)
    meg = np.asarray(loaded["meg_windows"], dtype=np.float32)
    if normalize_meg:
        meg = normalize_meg_trial_wise(meg)
    if "sentence" in loaded.files:
        sentence = np.asarray([str(x) for x in loaded["sentence"]], dtype=object)
    else:
        sentence = np.asarray([""] * meg.shape[0], dtype=object)
    if "char_in_word" in loaded.files:
        char_in_word = np.asarray(loaded["char_in_word"], dtype=np.int64)
    else:
        char_in_word = np.asarray(loaded["press_order"], dtype=np.int64)
    if "char_in_sentence" in loaded.files:
        char_in_sentence = np.asarray(loaded["char_in_sentence"], dtype=np.int64)
    elif "sentence_pos" in loaded.files:
        char_in_sentence = np.asarray(loaded["sentence_pos"], dtype=np.int64)
    else:
        char_in_sentence = np.full(meg.shape[0], -1, dtype=np.int64)

    if "slot_indices" in loaded.files:
        slot_indices = np.asarray(loaded["slot_indices"], dtype=np.int64)
    else:
        slot_indices = np.asarray(loaded["subject_indices"], dtype=np.int64)

    subject_id = np.asarray(loaded["subject_id"], dtype=np.int64)
    session_id = np.asarray(loaded["session_id"], dtype=np.int64)
    # Legacy caches stored session_id as visit 1|2 and subject_id as 44 slots.
    if int(subject_id.max()) >= 19 and "recording_subject" not in loaded.files:
        raise RuntimeError(
            f"{npz_path} still has slot-style subject_id (max={int(subject_id.max())}). "
            "Run: uv run python a_data/SpanishBCBL/scripts/patch_merged_subject_ids.py"
        )
    if set(np.unique(session_id).tolist()) == {1, 2}:
        session_id = session_id - 1

    if "recording_subject" in loaded.files:
        recording = np.asarray([str(s) for s in loaded["recording_subject"]], dtype=object)
    else:
        recording = np.asarray([str(s) for s in loaded["subject"]], dtype=object)
    if "subject" in loaded.files:
        subject_name = np.asarray([str(s) for s in loaded["subject"]], dtype=object)
    else:
        subject_name = recording

    if "sentence_id" in loaded.files:
        sentence_id = np.asarray(loaded["sentence_id"], dtype=np.int64)
    else:
        sentence_id = np.asarray(loaded["sequence_id"], dtype=np.int64)
    word_pos = (
        np.asarray(loaded["word_pos"], dtype=np.int64)
        if "word_pos" in loaded.files
        else np.full(meg.shape[0], -1, dtype=np.int64)
    )

    return SpanishCache(
        meg_windows=meg,
        finger_ids=np.asarray(loaded["finger_ids"], dtype=np.int64),
        subject_id=subject_id,
        session_id=session_id,
        slot_indices=slot_indices,
        recording_subject=recording,
        subject_name=subject_name,
        sentence_id=sentence_id,
        word_ids=np.asarray(loaded["word_ids"], dtype=np.int64),
        word_pos=word_pos,
        trial_id_global=np.asarray(loaded["trial_id_global"], dtype=np.int64),
        char_in_word=char_in_word,
        char_in_sentence=char_in_sentence,
        press_overlap_fraction=np.asarray(loaded["press_overlap_fraction"], dtype=np.float32),
        ch_names=np.asarray(loaded["ch_names"]),
        sentence=sentence,
    )


def load_label_maps(npz_path: Path) -> dict[str, Any]:
    maps_path = npz_path.with_name(npz_path.stem + "_label_maps.json")
    if not maps_path.exists():
        raise FileNotFoundError(f"label maps not found: {maps_path}")
    return json.loads(maps_path.read_text())


def build_contextual_word_index(
    sentence_id: np.ndarray,
    word_pos: np.ndarray,
    ctx_sentence_id: np.ndarray,
    ctx_word_order: np.ndarray,
) -> np.ndarray:
    """Map each window to a row in word_contextual; -1 if missing / space."""
    key_to_row = {
        (int(s), int(o)): i
        for i, (s, o) in enumerate(zip(ctx_sentence_id.tolist(), ctx_word_order.tolist()))
    }
    out = np.full(int(sentence_id.shape[0]), -1, dtype=np.int64)
    for i, (s, w) in enumerate(zip(sentence_id.tolist(), word_pos.tolist())):
        if int(w) < 0:
            continue
        out[i] = int(key_to_row.get((int(s), int(w)), -1))
    return out


def load_text_embeddings(npz_path: Path) -> dict[str, np.ndarray]:
    """Load frozen word/sentence embedding tables."""
    loaded = np.load(npz_path, allow_pickle=True)
    return {
        "word_isolated": np.asarray(loaded["word_isolated"], dtype=np.float32),
        "word_contextual": np.asarray(loaded["word_contextual"], dtype=np.float32),
        "sentence_roberta": np.asarray(loaded["sentence_roberta"], dtype=np.float32),
        "ctx_sentence_id": np.asarray(loaded["ctx_sentence_id"], dtype=np.int64),
        "ctx_word_order": np.asarray(loaded["ctx_word_order"], dtype=np.int64),
        "ctx_word_id": np.asarray(loaded["ctx_word_id"], dtype=np.int64),
    }


def session_slot_to_id_map(maps: dict[str, Any]) -> dict[str, int]:
    """Name → global session id (1-based in current caches; list index in legacy)."""
    raw = maps.get("session_slot_to_id")
    if isinstance(raw, dict) and raw:
        return {str(k): int(v) for k, v in raw.items()}
    slots = [str(s) for s in (maps.get("session_slots") or [])]
    return {name: i for i, name in enumerate(slots)}


def stratified_key_split(
    finger_ids: np.ndarray,
    train_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-key random 80/20 (etc.) split. Singletons go to train; no trial purity."""
    finger_ids = np.asarray(finger_ids, dtype=np.int64).ravel()
    n = int(finger_ids.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for cls in np.sort(np.unique(finger_ids)):
        idx = np.flatnonzero(finger_ids == int(cls)).astype(np.int64)
        if idx.size == 0:
            continue
        perm = rng.permutation(idx)
        if perm.size == 1:
            train_parts.append(perm)
            continue
        n_train = int(round(float(train_ratio) * float(perm.size)))
        n_train = min(max(1, n_train), perm.size - 1)
        train_parts.append(perm[:n_train])
        val_parts.append(perm[n_train:])
    train_idx = (
        np.concatenate(train_parts).astype(np.int64, copy=False)
        if train_parts
        else np.zeros(0, dtype=np.int64)
    )
    val_idx = (
        np.concatenate(val_parts).astype(np.int64, copy=False)
        if val_parts
        else np.zeros(0, dtype=np.int64)
    )
    if train_idx.size:
        train_idx = train_idx[rng.permutation(train_idx.shape[0])]
    if val_idx.size:
        val_idx = val_idx[rng.permutation(val_idx.shape[0])]
    return train_idx, val_idx


def brain2qwerty_sentence_split(
    sentences: np.ndarray,
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 1,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Brain2Qwerty V1 sentence split: TF-IDF clusters, greedy train/val/test.

    Port of ``Brain2QwertyV1Splitter`` (brain2qwerty_v1/transforms.py): cluster
    paraphrase-similar sentences, then allocate clusters to hit keystroke ratios
    so similar sentences never cross splits.

    Returns local indices ``(train_idx, val_idx, test_idx)``.
    """
    import random

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    sentences = np.asarray([str(s) for s in sentences], dtype=object).ravel()
    n = int(sentences.shape[0])
    if n == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z

    train_ratio = float(train_ratio)
    val_ratio = float(val_ratio)
    if train_ratio <= 0.0 or train_ratio >= 1.0:
        raise ValueError(f"train_ratio must be in (0,1), got {train_ratio}")
    if val_ratio < 0.0 or train_ratio + val_ratio >= 1.0:
        raise ValueError(
            f"need train_ratio+val_ratio < 1 (got {train_ratio}+{val_ratio})"
        )

    unique_sentences = list(dict.fromkeys(sentences.tolist()))  # stable unique
    random.seed(int(seed))

    tfidf = TfidfVectorizer().fit_transform(unique_sentences)
    sim = cosine_similarity(tfidf)
    clusters: list[list[int]] = []
    visited: set[int] = set()
    for i in range(sim.shape[0]):
        if i in visited:
            continue
        cluster = {i}
        expanded = True
        while expanded:
            expanded = False
            for idx in list(cluster):
                for j in range(sim.shape[1]):
                    if j not in cluster and sim[idx, j] > float(threshold):
                        cluster.add(j)
                        expanded = True
        visited.update(cluster)
        clusters.append(list(cluster))
    random.shuffle(clusters)

    # keystroke counts per unique sentence
    sent_counts = {s: 0 for s in unique_sentences}
    for s in sentences.tolist():
        sent_counts[str(s)] += 1

    total = n
    sizes = {
        "train": int(train_ratio * total),
        "val": int(val_ratio * total),
        "test": total - int(train_ratio * total) - int(val_ratio * total),
    }
    current = {"train": 0, "val": 0, "test": 0}
    sentence_to_split: dict[str, str] = {}
    for cluster in clusters:
        cluster_sents = [unique_sentences[idx] for idx in cluster]
        cluster_size = int(sum(sent_counts[s] for s in cluster_sents))
        assigned = "test"
        for split in ("train", "val", "test"):
            if current[split] + cluster_size <= sizes[split]:
                current[split] += cluster_size
                assigned = split
                break
        for s in cluster_sents:
            sentence_to_split[s] = assigned

    # Overflow: B2Q defaults leftover clusters to "test"; keep that behavior.
    for s in unique_sentences:
        sentence_to_split.setdefault(s, "test")

    labels = np.asarray([sentence_to_split[str(s)] for s in sentences.tolist()], dtype=object)
    train_idx = np.flatnonzero(labels == "train").astype(np.int64)
    val_idx = np.flatnonzero(labels == "val").astype(np.int64)
    test_idx = np.flatnonzero(labels == "test").astype(np.int64)
    if train_idx.size == 0:
        raise RuntimeError("brain2qwerty_sentence_split produced empty train set")
    return train_idx, val_idx, test_idx


def rare_label_group_split(
    group_ids: np.ndarray,
    train_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign rarest label groups wholly to val until ~(1-train_ratio) windows.

    Brain2Qwerty-style: no group leakage (each ``group_ids`` value is train XOR val).
    Prefer low-frequency groups for validation / held-out prediction.
    """
    group_ids = np.asarray(group_ids, dtype=np.int64).ravel()
    n = int(group_ids.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    # group_id -> local indices
    uniq, inv, counts = np.unique(group_ids, return_inverse=True, return_counts=True)
    order = np.argsort(counts, kind="stable")  # rarest first
    # Tie-break equal counts with a seeded permutation of the rarest block.
    # Stable sort already groups equal counts; shuffle within equal-count runs.
    start = 0
    while start < order.size:
        c = int(counts[order[start]])
        end = start + 1
        while end < order.size and int(counts[order[end]]) == c:
            end += 1
        if end - start > 1:
            block = order[start:end].copy()
            order[start:end] = block[rng.permutation(block.shape[0])]
        start = end

    n_val_target = int(round((1.0 - float(train_ratio)) * float(n)))
    if n_val_target <= 0:
        return np.arange(n, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if n_val_target >= n:
        # Keep at least one train group when possible.
        n_val_target = max(0, n - int(counts[order[-1]]))

    val_groups: set[int] = set()
    n_val = 0
    for gi in order:
        gid = int(uniq[gi])
        c = int(counts[gi])
        if n_val >= n_val_target:
            break
        # Don't move the last remaining train mass into val if this would empty train.
        if n_val + c >= n and len(val_groups) > 0:
            break
        val_groups.add(gid)
        n_val += c

    val_mask = np.array([int(g) in val_groups for g in group_ids], dtype=bool)
    train_idx = np.flatnonzero(~val_mask).astype(np.int64)
    val_idx = np.flatnonzero(val_mask).astype(np.int64)
    if train_idx.size == 0 or val_idx.size == 0:
        raise RuntimeError(
            f"rare_label_group_split produced empty split "
            f"(train={train_idx.size}, val={val_idx.size}, n={n}, n_groups={uniq.size})"
        )
    if train_idx.size:
        train_idx = train_idx[rng.permutation(train_idx.shape[0])]
    if val_idx.size:
        val_idx = val_idx[rng.permutation(val_idx.shape[0])]
    return train_idx, val_idx


def build_spanish_datasets_from_cache(
    config: Any,
    npz_path: Path,
    logger: logging.Logger,
    *,
    materialize: bool = True,
) -> tuple[
    KeypressWindowDataset | None,
    KeypressWindowDataset | None,
    KeypressWindowDataset | None,
    dict[str, Any],
]:
    # Windows are already baseline+RobustScaler'd in create_cache_windows (B2Q).
    normalize_meg = bool(getattr(config.data.preprocess, "normalize_meg", False))
    cache = load_spanish_cache(npz_path, normalize_meg=normalize_meg)
    logger.info("Loaded cache %s (normalize_meg=%s)", npz_path, normalize_meg)

    maps = load_label_maps(npz_path)
    all_slots = [str(s) for s in (maps.get("session_slots") or [])]
    slot_to_id = session_slot_to_id_map(maps)
    all_people = [str(s) for s in (maps.get("subject_ids") or [])]
    if not all_people:
        all_people = sorted({str(s) for s in cache.subject_name}, key=lambda s: int(s[1:]))
    person_id_to_name = {i: n for i, n in enumerate(all_people)}
    active_from_train = getattr(config.data, "active_session_slots", None)
    if active_from_train:
        requested = [str(s) for s in active_from_train]
    else:
        requested = [str(s) for s in (getattr(config.data, "subject_ids", None) or [])]

    pool = np.arange(cache.subject_id.shape[0], dtype=np.int64)
    if requested and all_slots and set(requested).issubset(set(all_slots)):
        keep_ids = [int(slot_to_id[s]) for s in requested]
        pool = np.flatnonzero(np.isin(cache.slot_indices, keep_ids)).astype(np.int64)
        logger.info("Session-slot filter: %d slots → %d windows", len(requested), int(pool.size))
        if pool.size == 0:
            raise RuntimeError(f"No windows for session filter {requested}")
    elif requested and set(requested).issubset(set(all_people)):
        name_set = set(requested)
        pool = np.flatnonzero(
            np.asarray([str(s) in name_set for s in cache.subject_name], dtype=bool)
        ).astype(np.int64)
        logger.info("Subject filter: %d people → %d windows", len(requested), int(pool.size))
        if pool.size == 0:
            raise RuntimeError(f"No windows for subject filter {requested}")
    elif requested:
        logger.info("Ignoring subject_ids=%s (not a subset of people or slots)", requested)

    used_subj = sorted(int(x) for x in np.unique(cache.subject_id[pool]).tolist())
    subject_remap = {old: i for i, old in enumerate(used_subj)}
    used_sess = sorted(int(x) for x in np.unique(cache.session_id[pool]).tolist())
    session_remap = {old: i for i, old in enumerate(used_sess)}
    n_subjects = len(used_subj)
    n_sessions = len(used_sess)
    person_ids = [person_id_to_name.get(i, f"subj_{i}") for i in used_subj]
    logger.info(
        "Cache IDs: n_subjects=%d n_sessions=%d people=%s",
        n_subjects,
        n_sessions,
        person_ids,
    )
    train_ratio = float(config.data.preprocess.train_ratio)
    # Fixed split seed (independent of training seed) so ablations share the same split.
    split_seed = int(getattr(config.data.preprocess, "split_seed", 0))
    split_mode = str(getattr(config.data.preprocess, "split_mode", "sentence_trial") or "sentence_trial").lower()
    test_idx: np.ndarray | None = None

    if split_mode in {"stratified_key", "key_stratified", "stratify_key"}:
        train_local, val_local = stratified_key_split(
            cache.finger_ids[pool],
            train_ratio=train_ratio,
            seed=split_seed,
        )
        train_idx = pool[train_local]
        val_idx = pool[val_local]
        n_keys = int(len(np.unique(cache.finger_ids[pool])))
        logger.info(
            "Stratified-key split: train_windows=%d val_windows=%d train_ratio=%.2f "
            "split_seed=%d n_keys_in_pool=%d (singletons→train; trial leakage allowed)",
            len(train_idx),
            len(val_idx),
            train_ratio,
            split_seed,
            n_keys,
        )
    elif split_mode in {
        "b2q_sentence",
        "brain2qwerty_sentence",
        "b2q_v1_sentence",
    }:
        # Exact Brain2Qwerty V1 splitter (TF-IDF clusters, 0.8/0.1/0.1 by default).
        # Train / val / test stay separate: val for selection, test for final report only.
        b2q_val_ratio = float(getattr(config.data.preprocess, "b2q_val_ratio", 0.1) or 0.1)
        b2q_threshold = float(getattr(config.data.preprocess, "b2q_tfidf_threshold", 0.5) or 0.5)
        # B2Q default seed is 1; honor split_seed but allow override via b2q_split_seed.
        b2q_seed = int(getattr(config.data.preprocess, "b2q_split_seed", split_seed))
        train_local, val_local, test_local = brain2qwerty_sentence_split(
            cache.sentence[pool],
            train_ratio=train_ratio,
            val_ratio=b2q_val_ratio,
            seed=b2q_seed,
            threshold=b2q_threshold,
        )
        train_idx = pool[train_local]
        val_idx = pool[val_local]
        test_idx = pool[test_local]
        tr_txt = set(str(x) for x in cache.sentence[train_idx].tolist())
        va_txt = set(str(x) for x in cache.sentence[val_idx].tolist())
        te_txt = set(str(x) for x in cache.sentence[test_idx].tolist())
        logger.info(
            "Brain2Qwerty V1 sentence split: train=%d b2q_val=%d b2q_test=%d "
            "(val only, test held out) train_ratio=%.2f val_ratio=%.2f "
            "seed=%d tfidf_thr=%.2f n_sent_train=%d n_sent_val=%d n_sent_test=%d "
            "overlap_tr_va=%d overlap_tr_te=%d overlap_va_te=%d",
            int(train_local.size),
            int(val_local.size),
            int(test_local.size),
            train_ratio,
            b2q_val_ratio,
            b2q_seed,
            b2q_threshold,
            len(tr_txt),
            len(va_txt),
            len(te_txt),
            len(tr_txt & va_txt),
            len(tr_txt & te_txt),
            len(va_txt & te_txt),
        )
        if tr_txt & va_txt or tr_txt & te_txt or va_txt & te_txt:
            raise RuntimeError(
                "Sentence text leakage across splits: "
                f"tr∩va={len(tr_txt & va_txt)} tr∩te={len(tr_txt & te_txt)} "
                f"va∩te={len(va_txt & te_txt)}"
            )
    elif split_mode in {
        "rare_sentence",
        "rare_sequence",
        "sentence_freq",
    }:
        # Whole sentence types (sequence_id) → train XOR val; rarest → val.
        train_local, val_local = rare_label_group_split(
            cache.sequence_id[pool],
            train_ratio=train_ratio,
            seed=split_seed,
        )
        train_idx = pool[train_local]
        val_idx = pool[val_local]
        tr_s = set(int(x) for x in cache.sequence_id[train_idx].tolist())
        va_s = set(int(x) for x in cache.sequence_id[val_idx].tolist())
        logger.info(
            "Rare-sentence split: train_windows=%d val_windows=%d train_ratio=%.2f "
            "split_seed=%d n_sentence_train=%d n_sentence_val=%d overlap=%d "
            "(rarest sentence types held out for val; no sentence/trial leakage)",
            len(train_idx),
            len(val_idx),
            train_ratio,
            split_seed,
            len(tr_s),
            len(va_s),
            len(tr_s & va_s),
        )
        if tr_s & va_s:
            raise RuntimeError(f"Sentence leakage across splits: {len(tr_s & va_s)} sequence ids")
    elif split_mode in {"rare_word", "word_freq"}:
        # Whole word types → train XOR val; rarest words held out for prediction.
        train_local, val_local = rare_label_group_split(
            cache.word_ids[pool],
            train_ratio=train_ratio,
            seed=split_seed,
        )
        train_idx = pool[train_local]
        val_idx = pool[val_local]
        tr_w = set(int(x) for x in cache.word_ids[train_idx].tolist() if int(x) >= 0)
        va_w = set(int(x) for x in cache.word_ids[val_idx].tolist() if int(x) >= 0)
        logger.info(
            "Rare-word split: train_windows=%d val_windows=%d train_ratio=%.2f "
            "split_seed=%d n_word_train=%d n_word_val=%d overlap=%d "
            "(rarest word types held out for val; no word-type leakage)",
            len(train_idx),
            len(val_idx),
            train_ratio,
            split_seed,
            len(tr_w),
            len(va_w),
            len(tr_w & va_w),
        )
        if tr_w & va_w:
            raise RuntimeError(f"Word leakage across splits: {len(tr_w & va_w)} word ids")
    else:
        train_local, val_local = sentence_trial_group_split(
            cache.subject_indices[pool],
            cache.trial_id_global[pool],
            train_ratio=train_ratio,
            seed=split_seed,
        )
        train_idx = pool[train_local]
        val_idx = pool[val_local]
        logger.info(
            "Sentence-trial split: train_windows=%d val_windows=%d train_ratio=%.2f split_seed=%d",
            len(train_idx),
            len(val_idx),
            train_ratio,
            split_seed,
        )

    def _trial_keys(idx: np.ndarray) -> set[tuple[int, int]]:
        return set(
            zip(
                cache.subject_indices[idx].tolist(),
                cache.trial_id_global[idx].tolist(),
            )
        )

    # Leakage check on trial ids (all modes except stratified_key, which allows it).
    if split_mode not in {"stratified_key", "key_stratified", "stratify_key"}:
        train_trials = _trial_keys(train_idx)
        val_trials = _trial_keys(val_idx)
        leak = train_trials & val_trials
        if leak:
            raise RuntimeError(f"Trial leakage across splits: {len(leak)} trial keys")
        if test_idx is not None and test_idx.size:
            test_trials = _trial_keys(test_idx)
            leak_te = (train_trials & test_trials) | (val_trials & test_trials)
            if leak_te:
                raise RuntimeError(f"Trial leakage involving test: {len(leak_te)} trial keys")
            logger.info(
                "No trial leakage (%d train trials, %d val trials, %d test trials).",
                len(train_trials),
                len(val_trials),
                len(test_trials),
            )
        else:
            logger.info(
                "No trial leakage (%d train trials, %d val trials).",
                len(train_trials),
                len(val_trials),
            )

    # Full test indices before the key-balanced draw. Training still uses the balanced sets.
    test_idx_all = None if test_idx is None else np.asarray(test_idx, dtype=np.int64).copy()

    balance_per_key = bool(getattr(config.data.preprocess, "balance_per_key", True))
    if balance_per_key:
        min_key_count = int(getattr(config.data.preprocess, "balance_key_min_count", 500))
        n_tr0, n_va0 = len(train_idx), len(val_idx)
        n_te0 = int(test_idx.size) if test_idx is not None else 0
        train_idx = balance_windows_per_key(
            train_idx, cache.finger_ids, seed=split_seed + 11, min_key_count=min_key_count
        )
        val_idx = balance_windows_per_key(
            val_idx, cache.finger_ids, seed=split_seed + 23, min_key_count=min_key_count
        )
        if test_idx is not None and test_idx.size:
            test_idx = balance_windows_per_key(
                test_idx, cache.finger_ids, seed=split_seed + 37, min_key_count=min_key_count
            )
        train_trials_b = _trial_keys(train_idx)
        val_trials_b = _trial_keys(val_idx)
        if train_trials_b & val_trials_b and split_mode not in {
            "stratified_key",
            "key_stratified",
            "stratify_key",
        }:
            raise RuntimeError("Trial leakage after per-key balance")
        if (
            test_idx is not None
            and test_idx.size
            and split_mode
            not in {
                "stratified_key",
                "key_stratified",
                "stratify_key",
            }
        ):
            test_trials_b = _trial_keys(test_idx)
            if (train_trials_b & test_trials_b) | (val_trials_b & test_trials_b):
                raise RuntimeError("Trial leakage involving test after per-key balance")
        n_key_tr = len(np.unique(cache.finger_ids[train_idx]))
        n_per = len(train_idx) // max(n_key_tr, 1)
        if test_idx is not None:
            logger.info(
                "Per-key balance (min_key_count=%d): train %d→%d val %d→%d test %d→%d "
                "(%d keys × %d windows/key in train)",
                min_key_count,
                n_tr0,
                len(train_idx),
                n_va0,
                len(val_idx),
                n_te0,
                len(test_idx),
                n_key_tr,
                n_per,
            )
        else:
            logger.info(
                "Per-key balance (min_key_count=%d): train %d→%d val %d→%d "
                "(%d keys × %d windows/key in train)",
                min_key_count,
                n_tr0,
                len(train_idx),
                n_va0,
                len(val_idx),
                n_key_tr,
                n_per,
            )

    # Contextual word embed row per window (−1 if unavailable).
    ctx_word_index_all = np.full(cache.sentence_id.shape[0], -1, dtype=np.int64)
    emb_rel = str(getattr(getattr(config.data, "text_embeddings", None), "npz", "") or "").strip()
    if not emb_rel:
        emb_rel = str(getattr(config.data, "text_embeddings_npz", "") or "").strip()
    if emb_rel:
        emb_path = Path(emb_rel)
        if not emb_path.is_absolute():
            emb_path = Path(getattr(config.paths, "root", ".")) / emb_path
        if emb_path.is_file():
            emb = load_text_embeddings(emb_path)
            ctx_word_index_all = build_contextual_word_index(
                cache.sentence_id,
                cache.word_pos,
                emb["ctx_sentence_id"],
                emb["ctx_word_order"],
            )
            n_hit = int((ctx_word_index_all >= 0).sum())
            logger.info(
                "Contextual word index: %d/%d windows matched (%s)",
                n_hit,
                int(ctx_word_index_all.shape[0]),
                emb_path,
            )
            info_emb_path = str(emb_path)
        else:
            logger.warning("text_embeddings npz missing: %s", emb_path)
            info_emb_path = ""
    else:
        info_emb_path = ""

    def _subset(idx: np.ndarray) -> KeypressWindowDataset:
        subj = np.asarray(
            [subject_remap[int(x)] for x in cache.subject_id[idx]], dtype=np.int64
        )
        sess = np.asarray(
            [session_remap[int(x)] for x in cache.session_id[idx]], dtype=np.int64
        )
        return KeypressWindowDataset(
            meg_windows=cache.meg_windows[idx],
            finger_ids=cache.finger_ids[idx],
            subject_id=subj,
            session_id=sess,
            sentence_id=cache.sentence_id[idx],
            word_ids=cache.word_ids[idx],
            word_pos=cache.word_pos[idx],
            trial_id=cache.trial_id_global[idx],
            char_in_word=cache.char_in_word[idx],
            char_in_sentence=cache.char_in_sentence[idx],
            press_overlap_fraction=cache.press_overlap_fraction[idx],
            ctx_word_index=ctx_word_index_all[idx],
        )

    info: dict[str, Any] = {
        "finger_ids": cache.finger_ids,
        "sentence_id": cache.sentence_id,
        "sequence_id": cache.sentence_id,
        "word_ids": cache.word_ids,
        "word_pos": cache.word_pos,
        "char_in_word": cache.char_in_word,
        "char_in_sentence": cache.char_in_sentence,
        "press_order": cache.char_in_word,
        "subject_id": cache.subject_id,
        "session_id": cache.session_id,
        "slot_indices": cache.slot_indices,
        "subject_indices": cache.slot_indices,
        "trial_id_global": cache.trial_id_global,
        "ctx_word_index": ctx_word_index_all,
        "text_embeddings_npz": info_emb_path,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "test_idx_all": test_idx_all,
        "subject_remap": subject_remap,
        "n_meg_channels": int(cache.meg_windows.shape[2]),
        "window_len_steps": int(cache.meg_windows.shape[1]),
        "split_mode": split_mode,
        "person_ids": person_ids,
        "n_subjects": n_subjects,
        "n_sessions": n_sessions,
    }
    if not materialize:
        # One cache array. Callers score by index. Do not copy train, val, or test windows.
        info["meg_windows"] = cache.meg_windows
        return None, None, None, info
    test_ds = _subset(test_idx) if test_idx is not None and test_idx.size else None
    return _subset(train_idx), _subset(val_idx), test_ds, info


def inverse_frequency_class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse-frequency CE weights; zeros for unused classes."""
    labels = np.asarray(labels, dtype=np.int64).ravel()
    labels = labels[labels >= 0]
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    weights = np.zeros(n_classes, dtype=np.float64)
    positive = counts > 0
    weights[positive] = counts[positive].sum() / (positive.sum() * counts[positive])
    return torch.tensor(weights, dtype=torch.float32)
