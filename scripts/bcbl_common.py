"""Shared SpanishBCBL helpers: log parsing, FIF filters, trigger alignment."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def relative_path(path: Path | str) -> Path:
    """Return ``path`` relative to the current working directory."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return Path(os.path.relpath(p))
    return p


# Dataset root: data/SpanishBCBL, relative to the working directory.
ROOT = relative_path(Path(__file__).resolve().parents[1] / "data" / "SpanishBCBL")


def ensure_local_mne_home() -> None:
    """Point MNE/HF scratch at dataset-local dirs (call before ``import mne``)."""
    mne_dir = ROOT / ".mne"
    home_dir = ROOT / ".home"
    mne_dir.mkdir(exist_ok=True)
    home_dir.mkdir(exist_ok=True)
    mne_cfg = mne_dir / "mne-python.json"
    if not mne_cfg.exists():
        mne_cfg.write_text("{}")
    os.environ.setdefault("MNE_CONFIG_PATH", str(mne_cfg))
    os.environ.setdefault("HOME", str(home_dir))


MAX_MISSED = 650


# ---------------------------------------------------------------------------
# match_list (neuralset-compatible)
# ---------------------------------------------------------------------------


def _editops_pure(a: str, b: str) -> list[tuple[str, int, int]]:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    ops: list[tuple[str, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i - 1] == b[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i -= 1
            j -= 1
            continue
        if (
            i > 0
            and j > 0
            and a[i - 1] != b[j - 1]
            and dp[i][j] == dp[i - 1][j - 1] + 1
        ):
            ops.append(("replace", i - 1, j - 1))
            i -= 1
            j -= 1
            continue
        if j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ops.append(("insert", i, j - 1))
            j -= 1
            continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("delete", i - 1, j))
            i -= 1
            continue
        if i > 0 and j > 0:
            ops.append(("replace", i - 1, j - 1))
            i -= 1
            j -= 1
        elif j > 0:
            ops.append(("insert", i, j - 1))
            j -= 1
        else:
            ops.append(("delete", i - 1, j))
            i -= 1
    ops.reverse()
    return ops


def _editops(a: str, b: str) -> list[tuple[str, int, int]]:
    try:
        from rapidfuzz.distance.Levenshtein import editops as rf_editops

        return [(op.tag, op.src_pos, op.dest_pos) for op in rf_editops(a, b)]
    except ImportError:
        return _editops_pure(a, b)


def match_list(
    A: Sequence[Any] | np.ndarray | str,
    B: Sequence[Any] | np.ndarray | str,
    on_replace: str = "delete",
) -> tuple[np.ndarray, np.ndarray]:
    """Match two sequences of different sizes; return corresponding indices."""
    if not isinstance(A, str):
        A_arr = np.asarray(A)
        B_arr = np.asarray(B)
        unique = np.unique(np.r_[A_arr, B_arr])
        label_encoder = {k: v for v, k in enumerate(unique)}

        def int_to_unicode(array: np.ndarray) -> str:
            return "".join(chr(label_encoder[ii]) for ii in array)

        A_s = int_to_unicode(A_arr)
        B_s = int_to_unicode(B_arr)
        len_a, len_b = len(A_arr), len(B_arr)
    else:
        A_s, B_s = A, B
        len_a, len_b = len(A), len(B)

    changes = _editops(A_s, B_s)
    B_sel = np.arange(len_b, dtype=float)
    A_sel = np.arange(len_a, dtype=float)
    for type_, val_a, val_b in changes:
        if type_ == "insert":
            B_sel[val_b] = np.nan
        elif type_ == "delete":
            A_sel[val_a] = np.nan
        elif on_replace == "delete":
            A_sel[val_a] = np.nan
            B_sel[val_b] = np.nan
        elif on_replace == "keep":
            pass
        else:
            raise NotImplementedError(on_replace)
    B_sel = B_sel[~np.isnan(B_sel)]
    A_sel = A_sel[~np.isnan(A_sel)]
    assert len(B_sel) == len(A_sel)
    return A_sel.astype(int), B_sel.astype(int)


# ---------------------------------------------------------------------------
# FIF / log helpers
# ---------------------------------------------------------------------------


def is_typing_block(name: str) -> bool:
    """Keep continuous typing blocks; drop tapping / split tails."""
    stem = Path(name).stem.lower()
    if "tapping" in stem or "typing" in stem or "emptyroom" in stem:
        return False
    if re.search(r"-\d+$", stem):
        return False
    if re.search(r"_\d+$", stem):
        return False
    if "fail" in stem:
        return False
    return "block" in stem


def task_name(fif_path: Path, subject: str) -> str:
    task = fif_path.stem.lower()
    if subject == "S1" and task == "block3":
        return "block2"
    if subject == "S1" and task == "block2":
        return "block2_skip"
    if "block" in task:
        m = re.search(r"(block\d+)", task)
        if m:
            task = m.group(1)
    return task


def find_log(subject: str, session: int, task: str) -> Path | None:
    """Match behavioural .mat for (subject, session, task)."""
    log_path = ROOT / "MEG" / "logs"
    if not log_path.is_dir():
        return None

    t = task.lower()
    if subject in {"S1", "S2"}:
        if "block1" in t:
            suffix = "-1"
        elif "block2" in t or "block3" in t:
            suffix = "-2"
        else:
            return None
        if session == 2:
            suffix = "-2" if suffix == "-1" else "-1"
        pattern = f"{subject}-session{session}{suffix}*.mat"
    else:
        pattern = f"{subject}-session{session}_{t}*.mat"

    hits = sorted(log_path.glob(pattern))
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        task_hits = [h for h in hits if task.lower() in h.name.lower()]
        if len(task_hits) == 1:
            return task_hits[0]
    return None


def _ascii_to_letter(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    try:
        return chr(int(x)).lower()
    except (ValueError, TypeError, OverflowError):
        return ""


def load_log_events(log_fname: Path):
    """Parse ``pr_trials`` key + rsvp events into a DataFrame."""
    from scipy.io import loadmat
    import pandas as pd

    mat = loadmat(
        log_fname,
        squeeze_me=True,
        struct_as_record=True,
        chars_as_strings=True,
    )
    struct_ = mat["pr_trials"]
    keys = list(struct_.dtype.fields.keys())
    struct = {k: struct_[k].item() for k in keys}

    rows: list[dict] = []
    for event_type in ("key", "rsvp"):
        trials = struct.get(event_type)
        if trials is None:
            continue
        n_trials = len(trials) if hasattr(trials, "__len__") else 0
        for trial_id in range(n_trials):
            trial = trials[trial_id]
            if trial is None or (isinstance(trial, float) and np.isnan(trial)):
                continue
            seq = ""
            try:
                seq = str(struct["sequence"][trial_id]).strip()
            except Exception:
                seq = ""

            if getattr(trial, "dtype", None) is None or trial.dtype.names is None:
                continue
            n_ev = trial.shape[0] if getattr(trial, "shape", None) else 0
            for i in range(n_ev):
                row = {name: trial[name][i] for name in trial.dtype.names}
                row["trial_id"] = trial_id
                row["event_type"] = event_type
                row["true_sequence"] = seq
                if event_type == "key":
                    row["key"] = _ascii_to_letter(row.get("Keycode"))
                    row["time"] = float(row.get("Time", np.nan))
                    row["pressed"] = bool(int(row.get("Pressed", 0)))
                else:
                    row["key"] = ""
                    row["stim"] = str(row.get("stim", ""))
                    row["time"] = float(row.get("t", row.get("Time", np.nan)))
                    row["pressed"] = False
                rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    keep = [
        c
        for c in (
            "event_type",
            "trial_id",
            "time",
            "pressed",
            "key",
            "stim",
            "Keycode",
            "true_sequence",
        )
        if c in df.columns
    ]
    return df[keep].sort_values("time").reset_index(drop=True)


def block_index(task: str) -> int:
    m = re.search(r"block(\d+)", task.lower())
    return int(m.group(1)) if m else -1


def prepare_log_for_align(events):
    """Add trigger column; keep RSVP + key-downs for alignment."""
    import pandas as pd

    df = events.copy()
    if "Keycode" not in df.columns:
        df["Keycode"] = np.nan
    if "stim" not in df.columns:
        df["stim"] = ""

    triggers = np.full(len(df), np.nan, dtype=np.float64)
    rsvp = df["event_type"].astype(str) == "rsvp"
    key = df["event_type"].astype(str) == "key"
    triggers[rsvp.to_numpy()] = 10.0
    key_codes = pd.to_numeric(df.loc[key, "Keycode"], errors="coerce")
    triggers[key.to_numpy()] = key_codes.to_numpy(dtype=np.float64)
    df["trigger"] = triggers

    pressed = df["pressed"].astype(bool)
    keep = rsvp | (key & pressed)
    meta = df.loc[keep].dropna(subset=["trigger"]).reset_index(drop=True)
    meta["trigger"] = meta["trigger"].astype(float)
    return meta


def assign_word_labels(meta):
    """Assign word / word_pos / sentence_pos on aligned key-down rows."""
    meta = meta.copy()
    meta["word"] = ""
    meta["word_pos"] = np.int64(-1)
    meta["sentence_pos"] = np.int64(-1)

    key_mask = (meta["event_type"].astype(str) == "key") & meta["pressed"].astype(bool)
    keys_all = meta.loc[key_mask].copy()

    for trial_id, trial_keys in keys_all.groupby("trial_id"):
        trial_meta = meta[meta["trial_id"] == trial_id]
        images = trial_meta[trial_meta["event_type"].astype(str) == "rsvp"]
        if len(images) > 1:
            words = images["stim"].astype(str).str.lower().str.strip().tolist()
            words = [w for w in words if w]
        else:
            sentence = str(trial_keys["true_sequence"].iloc[0]).strip().lower()
            words = [w for w in sentence.split() if w]
        if not words:
            for pos, idx in enumerate(trial_keys.index):
                meta.loc[idx, "sentence_pos"] = pos
            continue

        presented = " ".join(words)
        matchable = trial_keys[~trial_keys["key"].isin(["\x08", "\r"])]
        typed = "".join(matchable["key"].astype(str).tolist())
        presented_u = [ord(c) for c in presented]
        typed_u = [ord(c) for c in typed]
        if not typed_u or not presented_u:
            for pos, idx in enumerate(trial_keys.index):
                meta.loc[idx, "sentence_pos"] = pos
            continue

        i, j = match_list(presented_u, typed_u)
        char_to_word = []
        for wi, w in enumerate(words):
            char_to_word.extend([wi] * len(w))
            if wi < len(words) - 1:
                char_to_word.append(wi + 1)

        matchable_idx = matchable.index.to_numpy()
        for pi, tj in zip(i, j):
            row_idx = matchable_idx[int(tj)]
            wpos = int(char_to_word[int(pi)]) if int(pi) < len(char_to_word) else -1
            meta.loc[row_idx, "word_pos"] = wpos
            meta.loc[row_idx, "word"] = words[wpos] if 0 <= wpos < len(words) else ""

        for pos, idx in enumerate(trial_keys.index):
            meta.loc[idx, "sentence_pos"] = pos
            if meta.loc[idx, "word_pos"] < 0 and pos > 0:
                prev = trial_keys.index[pos - 1]
                if meta.loc[prev, "word_pos"] >= 0:
                    meta.loc[idx, "word_pos"] = meta.loc[prev, "word_pos"]
                    meta.loc[idx, "word"] = meta.loc[prev, "word"]

    return meta


def align_log_to_meg(log_meta, meg_events, max_missed: int = MAX_MISSED):
    """Match trigger sequences; return log rows with MEG ``start`` times."""
    import pandas as pd

    i, j = match_list(
        meg_events["trigger"].to_numpy(),
        log_meta["trigger"].to_numpy(),
    )
    missed = np.setdiff1d(np.arange(len(log_meta)), j)
    extra = np.setdiff1d(np.arange(len(meg_events)), i)
    print(
        f"  align: matched={len(i)} missed_log={len(missed)} extra_meg={len(extra)}",
        flush=True,
    )
    if len(missed) >= max_missed:
        print(
            f"  warning: high missed_log={len(missed)} (threshold {max_missed}); "
            "keeping matched events only",
            flush=True,
        )
    if len(i) == 0:
        raise RuntimeError("Trigger alignment produced zero matches")

    aligned = pd.concat(
        [
            meg_events.iloc[i].reset_index(drop=True),
            log_meta.iloc[j].reset_index(drop=True),
        ],
        axis=1,
    )
    aligned = aligned.loc[:, ~aligned.columns.duplicated()]
    return aligned


def list_hub_sessions_for_dir(fif_dir: str) -> list[tuple[str, str]]:
    """List sessions for a single FIF directory (Hub, then local)."""
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        files = api.list_repo_files("bcbl190626/SpanishBCBL", repo_type="dataset")
        sessions: set[tuple[str, str]] = set()
        prefix = f"MEG/FIF/{fif_dir}/"
        for f in files:
            if not f.startswith(prefix):
                continue
            parts = f.split("/")
            if len(parts) >= 5:
                sessions.add((parts[2], parts[3]))
        if sessions:
            return sorted(sessions)
    except Exception:
        pass
    base = ROOT / "MEG" / "FIF" / fif_dir
    if not base.is_dir():
        return []
    return [(fif_dir, p.name) for p in sorted(base.iterdir()) if p.is_dir()]


def log_session_index(fif_dir: str, session_folder: str) -> int:
    """Session number used in behavioural log filenames (Brain2Qwerty rules)."""
    if fif_dir == "08_11374":
        return 1
    if fif_dir == "8_11374":
        return 2
    pairs = list_hub_sessions_for_dir(fif_dir)
    names = [s for d, s in pairs if d == fif_dir]
    if session_folder in names:
        return names.index(session_folder) + 1
    return 1
