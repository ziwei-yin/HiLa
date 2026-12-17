#!/usr/bin/env python3
"""Download + build B2Q keypress window cache [-200, +300] ms @ 50 Hz.

These windows are cut at logged key times and include 300 ms after the key.
They are onset-aligned classification examples, not a continuous detector.
Do not overwrite this cache with a causal or stream rebuild; those writers
live in ``event_scope.py`` and use new output paths.

Pipeline: bandpass 0.1–20 Hz → resample 50 Hz → cut windows → baseline
(−200–0 ms) → RobustScaler (time) → clamp ±5. Event times use
``find_events`` samples minus ``raw.first_samp``.

Also exports a HiLa training NPZ (``--export`` / default after cohort).

Examples
--------
  python scripts/download_spanishbcbl.py --subject S1 --build-cache
  python scripts/download_spanishbcbl.py --all --build-cache
  python scripts/create_cache_windows.py --subject S1
  python scripts/create_cache_windows.py --export-only --subject S1
"""

from __future__ import annotations

import argparse
import json
import shutil
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

from bcbl_common import (  # noqa: E402
    relative_path,
    align_log_to_meg as _align_log_to_meg,
    assign_word_labels as _assign_word_labels,
    block_index as _block_index,
    ensure_local_mne_home,
    find_log as _find_log,
    is_typing_block as _is_typing_block,
    load_log_events,
    log_session_index as _log_session_index,
    prepare_log_for_align as _prepare_log_for_align,
    task_name as _task_name,
)
from bcbl_constants import (  # noqa: E402
    MERGED_SUBJECT_IDS,
    MERGED_SUBJECT_TO_ID,
    N_MERGED_SUBJECTS,
    N_SESSIONS,
    RECORDING_MERGE,
    SESSION_SLOT_NAMES,
    SLOT_NAME_TO_ID,
    global_session_id,
    merged_subject,
    merged_subject_index,
    session_index,
    slot_name,
)
from download_spanishbcbl import (  # noqa: E402
    ROOT,
    COHORT_SUBJECTS,
    SKIP_SUBJECTS,
    SUBJECT_NAMES,
    SUBJECT_TO_FIF_DIRS,
    _normalize_subject,
    download_logs,
    download_session,
    list_hub_sessions,
    local_session_dir,
)

# B2Q V1 MegExtractor-matched recipe (fix1samp timing).
SFREQ = 50.0
TMIN = -0.2
TMAX = 0.3
L_FREQ = 0.1
H_FREQ = 20.0
# Per-subject: processed/S{N}/v1_window_S{N}.npz ; optional cohort combine still uses
# COMBINED_CACHE_STEM (export to brain2qwerty_v1_window.npz is the HiLa training cache).
WINDOW_PREFIX = "v1_window"
COMBINED_CACHE_STEM = "v1_window_cache"
WINDOW_NAME = WINDOW_PREFIX  # legacy alias used in logs / wrappers
CLAMP_ABS = 5.0
DEFAULT_COMBINED = ROOT / "processed" / f"{COMBINED_CACHE_STEM}.npz"
DEFAULT_HILA_OUT = ROOT / "processed" / "brain2qwerty_v1_window.npz"


def subject_cache_stem(subject: str) -> str:
    return f"{WINDOW_PREFIX}_{_normalize_subject(subject)}"


def subject_cache_path(subject: str) -> Path:
    sid = _normalize_subject(subject)
    return ROOT / "processed" / sid / f"{subject_cache_stem(sid)}.npz"


def _require_deps() -> None:
    try:
        ensure_local_mne_home()
        import mne  # noqa: F401
        import pandas as pd  # noqa: F401
        from scipy.io import loadmat  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            "Need mne, scipy, pandas. Install with:\n"
            "  pip install mne scipy pandas numpy"
        ) from e


def _subject_index(subject: str) -> int:
    return SUBJECT_NAMES.index(subject)

def _session_id_for(subject: str, fif_dir: str, session_folder: str) -> int:
    """1-based session index over all ``(fif_dir, session)`` pairs for this subject."""
    pairs = list_hub_sessions(subject)
    key = (fif_dir, session_folder)
    if key not in pairs:
        pairs = list(pairs) + [key]
    return pairs.index(key) + 1






def _load_fif_meg_and_events(fif_path: Path, sfreq: float = SFREQ):
    """Return (data[C,T] float32, ch_names, meg_events_df, sfreq)."""
    ensure_local_mne_home()
    import mne
    import pandas as pd

    raw = mne.io.read_raw_fif(
        fif_path, preload=True, verbose="ERROR", allow_maxshield=True
    )
    events_arr = mne.find_events(raw, shortest_event=1, verbose="ERROR")
    # find_events sample indices include raw.first_samp; get_data() is 0-based.
    # Convert to seconds relative to the first stored sample (Brain2Qwerty Meg.start).
    native_sfreq = float(raw.info["sfreq"])
    first_samp = int(raw.first_samp)
    meg_events = pd.DataFrame(
        {
            "start": (events_arr[:, 0] - first_samp) / native_sfreq,
            "trigger": events_arr[:, 2].astype(float),
        }
    )

    picks = mne.pick_types(raw.info, meg=True, ref_meg=False, eeg=False, stim=False)
    raw.pick(picks)
    print(
        f"  filter {L_FREQ}-{H_FREQ} Hz @ {native_sfreq:g} Hz → resample {sfreq:g} Hz",
        flush=True,
    )
    # Bandpass on raw dynamics, then downsample (MNE anti-aliases on resample).
    raw.filter(l_freq=L_FREQ, h_freq=H_FREQ, verbose="ERROR")
    if sfreq and sfreq < raw.info["sfreq"]:
        raw.resample(sfreq, verbose="ERROR")
    data = raw.get_data().astype(np.float32)
    ch_names = list(raw.ch_names)
    return data, ch_names, meg_events, float(raw.info["sfreq"])



def _cut_windows(
    data: np.ndarray,
    ch_names: list[str],
    aligned,
    *,
    subject: str,
    subject_id: int,
    session_id: int,
    block: int,
    sfreq: float,
):
    """Cut key-down windows; return dict of arrays."""
    keys = aligned[
        (aligned["event_type"].astype(str) == "key") & aligned["pressed"].astype(bool)
    ].reset_index(drop=True)
    if keys.empty:
        return None

    n_pre = int(round(abs(TMIN) * sfreq))
    n_post = int(round(TMAX * sfreq))
    win_len = n_pre + n_post
    C, T = data.shape

    megs: list[np.ndarray] = []
    meta_rows: list[dict] = []
    for _, row in keys.iterrows():
        t0 = float(row["start"])
        t_ind = int(round(t0 * sfreq))
        start = t_ind - n_pre
        end = t_ind + n_post
        if start < 0 or end > T:
            continue
        megs.append(data[:, start:end].T.astype(np.float32, copy=False))
        meta_rows.append(
            {
                "key": str(row.get("key", "")),
                "sentence_pos": int(row.get("sentence_pos", -1)),
                "word": str(row.get("word", "")),
                "word_pos": int(row.get("word_pos", -1)),
                "sentence": str(row.get("true_sequence", "")),
                "subject": subject,
                "subject_id": int(subject_id),
                "session_id": int(session_id),
                "block": int(block),
                "trial_id": int(row.get("trial_id", -1)),
                "meg_time_s": float(t0),
            }
        )

    if not megs:
        return None

    meg_windows = _baseline_robust_scale_windows(
        np.stack(megs, axis=0), n_pre=n_pre
    )

    return {
        "meg_windows": meg_windows,
        "key": np.asarray([r["key"] for r in meta_rows], dtype=object),
        "sentence_pos": np.asarray([r["sentence_pos"] for r in meta_rows], dtype=np.int64),
        "word": np.asarray([r["word"] for r in meta_rows], dtype=object),
        "word_pos": np.asarray([r["word_pos"] for r in meta_rows], dtype=np.int64),
        "sentence": np.asarray([r["sentence"] for r in meta_rows], dtype=object),
        "subject": np.asarray([r["subject"] for r in meta_rows], dtype=object),
        "subject_id": np.asarray([r["subject_id"] for r in meta_rows], dtype=np.int64),
        "session_id": np.asarray([r["session_id"] for r in meta_rows], dtype=np.int64),
        "block": np.asarray([r["block"] for r in meta_rows], dtype=np.int64),
        "trial_id": np.asarray([r["trial_id"] for r in meta_rows], dtype=np.int64),
        "meg_time_s": np.asarray([r["meg_time_s"] for r in meta_rows], dtype=np.float32),
        "ch_names": np.asarray(ch_names, dtype=object),
        "sfreq": np.float32(sfreq),
        "tmin": np.float32(TMIN),
        "tmax": np.float32(TMAX),
        "subject_names": np.asarray(SUBJECT_NAMES, dtype=object),
        "_win_len": win_len,
    }


def _baseline_robust_scale_windows(
    meg: np.ndarray,
    *,
    n_pre: int,
    clamp_abs: float = CLAMP_ABS,
    eps: float = 1e-12,
) -> np.ndarray:
    """Brain2Qwerty window strategy: baseline (−tmin,0) + RobustScaler(time) + clamp.

    ``meg`` is ``[N, T, C]``. Baseline uses the pre-onset segment ``[:n_pre]``.
    Robust scale is per window, per channel (median/IQR over time), then clamp.
    """
    x = np.asarray(meg, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"Expected meg [N,T,C], got {x.shape}")
    if n_pre <= 0 or n_pre > x.shape[1]:
        raise ValueError(f"Invalid n_pre={n_pre} for T={x.shape[1]}")
    x = x - x[:, :n_pre, :].mean(axis=1, keepdims=True)
    med = np.median(x, axis=1, keepdims=True)
    q75 = np.percentile(x, 75.0, axis=1, keepdims=True)
    q25 = np.percentile(x, 25.0, axis=1, keepdims=True)
    iqr = np.maximum(q75 - q25, eps)
    x = (x - med) / iqr
    x = np.clip(x, -float(clamp_abs), float(clamp_abs))
    return x.astype(np.float32, copy=False)


_ARRAY_KEYS = (
    "meg_windows",
    "key",
    "sentence_pos",
    "word",
    "word_pos",
    "sentence",
    "subject",
    "subject_id",
    "session_id",
    "block",
    "trial_id",
    "meg_time_s",
)


def _empty_payload(ch_names: list[str] | None = None) -> dict:
    C = len(ch_names) if ch_names else 0
    win_len = int(round((TMAX - TMIN) * SFREQ))
    return {
        "meg_windows": np.zeros((0, win_len, C), dtype=np.float32),
        "key": np.asarray([], dtype=object),
        "sentence_pos": np.zeros(0, dtype=np.int64),
        "word": np.asarray([], dtype=object),
        "word_pos": np.zeros(0, dtype=np.int64),
        "sentence": np.asarray([], dtype=object),
        "subject": np.asarray([], dtype=object),
        "subject_id": np.zeros(0, dtype=np.int64),
        "session_id": np.zeros(0, dtype=np.int64),
        "block": np.zeros(0, dtype=np.int64),
        "trial_id": np.zeros(0, dtype=np.int64),
        "meg_time_s": np.zeros(0, dtype=np.float32),
        "ch_names": np.asarray(ch_names or [], dtype=object),
        "sfreq": np.float32(SFREQ),
        "tmin": np.float32(TMIN),
        "tmax": np.float32(TMAX),
        "subject_names": np.asarray(SUBJECT_NAMES, dtype=object),
    }


def _load_payload(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def _merge_payloads(base: dict, new: dict, *, replace_session_id: int | None) -> dict:
    out = dict(base)
    if replace_session_id is not None and np.asarray(out.get("session_id", [])).size:
        keep = np.asarray(out["session_id"]) != int(replace_session_id)
        out = {
            k: (np.asarray(v)[keep] if k in _ARRAY_KEYS else v) for k, v in out.items()
        }

    if new["meg_windows"].shape[0] == 0:
        return out
    if np.asarray(out["meg_windows"]).shape[0] == 0:
        return dict(new)

    if out["meg_windows"].shape[1:] != new["meg_windows"].shape[1:]:
        raise ValueError(
            f"Window shape mismatch: {out['meg_windows'].shape} vs {new['meg_windows'].shape}"
        )
    for k in _ARRAY_KEYS:
        out[k] = np.concatenate([np.asarray(out[k]), np.asarray(new[k])], axis=0)
    if len(np.asarray(out.get("ch_names", []))) == 0:
        out["ch_names"] = new["ch_names"]
    return out


def _save_payload(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    save = {
        k: v
        for k, v in payload.items()
        if not k.startswith("_")
    }
    np.savez_compressed(tmp, **save)
    tmp.replace(path)

    # Sidecar CSV
    import pandas as pd

    n = int(payload["meg_windows"].shape[0])
    csv_path = path.with_suffix(".csv")
    if n == 0:
        pd.DataFrame(
            columns=[
                "key",
                "sentence_pos",
                "word",
                "word_pos",
                "sentence",
                "subject",
                "subject_id",
                "session_id",
                "block",
                "trial_id",
                "meg_time_s",
            ]
        ).to_csv(csv_path, index=False)
        return
    df = pd.DataFrame(
        {
            "key": payload["key"],
            "sentence_pos": payload["sentence_pos"],
            "word": payload["word"],
            "word_pos": payload["word_pos"],
            "sentence": payload["sentence"],
            "subject": payload["subject"],
            "subject_id": payload["subject_id"],
            "session_id": payload["session_id"],
            "block": payload["block"],
            "trial_id": payload["trial_id"],
            "meg_time_s": payload["meg_time_s"],
        }
    )
    df.to_csv(csv_path, index=False)


def process_block(
    fif_path: Path,
    *,
    subject: str,
    session_id: int,
    log_session: int,
) -> dict | None:
    task = _task_name(fif_path, subject)
    if task == "block2_skip":
        print(f"  skip (official pipeline): {fif_path.name}", flush=True)
        return None
    block = _block_index(task)
    log = _find_log(subject, log_session, task)
    if log is None:
        print(
            f"  warning: no log for log_session={log_session} "
            f"(session_id={session_id}) task={task}",
            flush=True,
        )
        return None

    print(
        f"  block {fif_path.name} -> session_id={session_id} "
        f"log_session={log_session} {task} log={log.name}",
        flush=True,
    )
    data, ch_names, meg_events, sfreq = _load_fif_meg_and_events(fif_path, SFREQ)
    events = load_log_events(log)
    if events.empty:
        print("  warning: empty log events", flush=True)
        return None
    log_meta = _prepare_log_for_align(events)
    aligned = _align_log_to_meg(log_meta, meg_events)
    aligned = _assign_word_labels(aligned)
    return _cut_windows(
        data,
        ch_names,
        aligned,
        subject=subject,
        subject_id=_subject_index(subject),
        session_id=session_id,
        block=block,
        sfreq=sfreq,
    )


def process_session(
    subject: str,
    fif_dir: str,
    session_folder: str,
    *,
    delete_fif: bool,
    out_dir: Path,
) -> Path:
    _require_deps()
    subject = _normalize_subject(subject)
    session_path = local_session_dir(fif_dir, session_folder)
    if not session_path.is_dir():
        raise FileNotFoundError(
            f"Missing session dir {session_path}. Download first:\n"
            f"  python scripts/download_spanishbcbl.py --subject {subject} --build-cache"
        )

    session_id = _session_id_for(subject, fif_dir, session_folder)
    log_session = _log_session_index(fif_dir, session_folder)
    fif_files = sorted(
        p for p in session_path.glob("*.fif") if _is_typing_block(p.name)
    )
    if not fif_files:
        print(f"No typing FIF in {session_path}", flush=True)
        if delete_fif:
            shutil.rmtree(session_path, ignore_errors=True)
            print(f"Deleted empty/non-typing session {session_path}", flush=True)
        out_path = out_dir / f"{subject_cache_stem(subject)}.npz"
        return out_path

    chunks: list[dict] = []
    ch_names: list[str] | None = None
    for fif_path in fif_files:
        try:
            part = process_block(
                fif_path,
                subject=subject,
                session_id=session_id,
                log_session=log_session,
            )
        except Exception as e:
            print(f"  ERROR processing {fif_path.name}: {e}", flush=True)
            continue
        if part is None:
            continue
        ch_names = list(part["ch_names"])
        chunks.append(part)
        print(f"  windows += {part['meg_windows'].shape[0]}", flush=True)

    out_path = out_dir / f"{subject_cache_stem(subject)}.npz"
    if out_path.is_file():
        base = _load_payload(out_path)
    else:
        base = _empty_payload(ch_names)

    if chunks:
        new = chunks[0]
        for c in chunks[1:]:
            new = _merge_payloads(new, c, replace_session_id=None)
        payload = _merge_payloads(base, new, replace_session_id=session_id)
    else:
        # Still drop any previous windows for this session_id
        payload = _merge_payloads(base, _empty_payload(ch_names), replace_session_id=session_id)

    _save_payload(out_path, payload)
    print(
        f"Wrote {out_path}  N={payload['meg_windows'].shape[0]}  "
        f"shape={payload['meg_windows'].shape}",
        flush=True,
    )

    if delete_fif:
        shutil.rmtree(session_path, ignore_errors=True)
        print(f"Deleted FIF session {session_path}", flush=True)

    return out_path


def combine_subject_caches(subjects: list[str], out_path: Path) -> Path:
    """Concatenate per-subject window NPZs into one cohort file."""
    payloads = []
    for sid in subjects:
        p = subject_cache_path(sid)
        if not p.is_file():
            print(f"skip missing {p}", flush=True)
            continue
        payloads.append(_load_payload(p))
        print(f"load {p} N={payloads[-1]['meg_windows'].shape[0]}", flush=True)
    if not payloads:
        raise SystemExit("No per-subject caches to combine")
    comb = payloads[0]
    for p in payloads[1:]:
        comb = _merge_payloads(comb, p, replace_session_id=None)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _save_payload(out_path, comb)
    print(f"Combined -> {out_path} N={comb['meg_windows'].shape[0]}", flush=True)
    return out_path


LETTER_KEYS = set("abcdefghijklmnopqrstuvwxyz")
KEY_VOCAB = [" "] + list("abcdefghijklmnopqrstuvwxyz")  # space=0, a..z=1..26


def _as_str_array(arr: np.ndarray) -> np.ndarray:
    return np.asarray([str(x) for x in arr], dtype=object)


def compute_char_in_word(
    key: np.ndarray,
    sentence_pos: np.ndarray,
    subject: np.ndarray,
    session_id: np.ndarray,
    block: np.ndarray,
    trial_id: np.ndarray,
    word_pos: np.ndarray,
) -> np.ndarray:
    """Letter index within word for a–z keys; space/other → -1."""
    n = len(key)
    out = np.full(n, -1, dtype=np.int64)
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i in range(n):
        k = str(key[i])
        if k not in LETTER_KEYS:
            continue
        g = (
            str(subject[i]),
            int(session_id[i]),
            str(block[i]),
            int(trial_id[i]),
            int(word_pos[i]),
        )
        groups[g].append(i)
    for idxs in groups.values():
        idxs_sorted = sorted(idxs, key=lambda i: int(sentence_pos[i]))
        for order, i in enumerate(idxs_sorted):
            out[i] = order
    return out


def build_session_slots(subject: np.ndarray, session_id: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Map each window to the canonical 1-based global session-slot id.

    IDs come from ``constants.py`` / ``session_slot_ids.json``
    (S1_session1=1, S1_session2=2, S2_session1=3, ...).
    """
    names_present = sorted(
        {slot_name(str(s), int(sid)) for s, sid in zip(subject, session_id)},
        key=lambda n: SLOT_NAME_TO_ID[n],
    )
    unknown = [n for n in names_present if n not in SLOT_NAME_TO_ID]
    if unknown:
        raise KeyError(
            f"Unknown session slot(s) {unknown}; add them to session_slot_ids.json"
        )
    subject_indices = np.asarray(
        [global_session_id(str(s), int(sid)) for s, sid in zip(subject, session_id)],
        dtype=np.int64,
    )
    # Keep full canonical order in label maps (not only slots present in this export).
    slot_names = list(SESSION_SLOT_NAMES)
    return subject_indices, slot_names


def map_keys(key: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    key_to_id = {k: i for i, k in enumerate(KEY_VOCAB)}
    finger_ids = np.full(len(key), -1, dtype=np.int64)
    for i, k in enumerate(key):
        ks = str(k)
        if ks in key_to_id:
            finger_ids[i] = key_to_id[ks]
    return finger_ids, key_to_id


def map_strings(values: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    uniq = sorted({str(v) for v in values})
    to_id = {s: i for i, s in enumerate(uniq)}
    ids = np.asarray([to_id[str(v)] for v in values], dtype=np.int64)
    return ids, to_id


def build_trial_id_global(
    subject_indices: np.ndarray,
    block: np.ndarray,
    trial_id: np.ndarray,
) -> np.ndarray:
    """Unique trial instance id across the cohort (session-subject × block × trial)."""
    keys = [
        (int(si), str(b), int(t))
        for si, b, t in zip(subject_indices, block, trial_id)
    ]
    uniq = sorted(set(keys))
    to_id = {k: i for i, k in enumerate(uniq)}
    return np.asarray([to_id[k] for k in keys], dtype=np.int64)


def export(npz_in: Path, npz_out: Path, drop_unknown_keys: bool = True) -> dict:
    loaded = np.load(npz_in, allow_pickle=True)
    key = _as_str_array(loaded["key"])
    sentence_pos = np.asarray(loaded["sentence_pos"], dtype=np.int64)
    word = _as_str_array(loaded["word"])
    word_pos = np.asarray(loaded["word_pos"], dtype=np.int64)
    sentence = _as_str_array(loaded["sentence"])
    subject = _as_str_array(loaded["subject"])
    session_id = np.asarray(loaded["session_id"], dtype=np.int64)
    block = _as_str_array(loaded["block"])
    trial_id = np.asarray(loaded["trial_id"], dtype=np.int64)
    meg = np.asarray(loaded["meg_windows"], dtype=np.float32)
    ch_names = np.asarray(loaded["ch_names"])

    char_in_word = compute_char_in_word(
        key, sentence_pos, subject, session_id, block, trial_id, word_pos
    )
    finger_ids, key_to_id = map_keys(key)
    slot_indices, slot_names = build_session_slots(subject, session_id)
    # Brain2Qwerty V1: merge recording folders → 19 people; session_id stays visit 1|2.
    recording_subject = subject
    subject_name = np.asarray([merged_subject(str(s)) for s in recording_subject], dtype=object)
    subject_id = np.asarray(
        [merged_subject_index(str(s)) for s in recording_subject], dtype=np.int64
    )
    session_id_0 = np.asarray([session_index(int(s)) for s in session_id], dtype=np.int64)
    sentence_id, sentence_to_id = map_strings(sentence)
    word_ids, word_to_id = map_strings(word)
    trial_id_global = build_trial_id_global(slot_indices, block, trial_id)

    keep = np.ones(len(key), dtype=bool)
    if drop_unknown_keys:
        keep = finger_ids >= 0

    def _sel(a: np.ndarray) -> np.ndarray:
        return a[keep]

    payload = {
        "meg_windows": _sel(meg),
        "finger_ids": _sel(finger_ids),
        "char_in_word": _sel(char_in_word),
        "char_in_sentence": _sel(sentence_pos),
        "press_order": _sel(char_in_word),  # legacy alias
        "sentence_id": _sel(sentence_id),
        "sequence_id": _sel(sentence_id),  # legacy alias
        "sequence_id_global": _sel(sentence_id),
        "word_ids": _sel(word_ids),
        "subject_id": _sel(subject_id),  # 0..18 merged person
        "session_id": _sel(session_id_0),  # 0|1 visit within recording
        "session_id_1based": _sel(session_id),  # original visit 1|2
        "subject": _sel(subject_name),  # merged name S1..S25
        "recording_subject": _sel(recording_subject),  # folder S18 etc.
        "slot_indices": _sel(slot_indices),  # 1-based (recording, visit) slot
        "subject_indices": _sel(slot_indices),  # legacy alias of slot_indices
        "trial_id": _sel(trial_id),
        "trial_id_global": _sel(trial_id_global),
        "press_overlap_fraction": np.ones(int(keep.sum()), dtype=np.float32),
        "key": _sel(key),
        "word": _sel(word),
        "sentence": _sel(sentence),
        "word_pos": _sel(word_pos),
        "sentence_pos": _sel(sentence_pos),
        "block": _sel(block),
        "ch_names": ch_names,
        "sfreq": np.asarray(loaded["sfreq"]),
        "tmin": np.asarray(loaded["tmin"]),
        "tmax": np.asarray(loaded["tmax"]),
    }

    npz_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_out, **payload)

    label_maps = {
        "key_to_id": key_to_id,
        "id_to_key": {str(v): k for k, v in key_to_id.items()},
        "sentence_to_id": sentence_to_id,
        "word_to_id": word_to_id,
        "subject_ids": list(MERGED_SUBJECT_IDS),
        "subject_to_id": dict(MERGED_SUBJECT_TO_ID),
        "recording_merge": dict(RECORDING_MERGE),
        "session_ids": ["session_1", "session_2"],
        "session_slots": slot_names,
        "session_slot_to_id": dict(SLOT_NAME_TO_ID),
        "n_key_classes": len(key_to_id),
        "n_sentence_classes": len(sentence_to_id),
        "n_sequence_classes": len(sentence_to_id),  # legacy alias
        "n_word_classes": len(word_to_id),
        "n_subjects": int(N_MERGED_SUBJECTS),
        "n_sessions": int(N_SESSIONS),
        "n_session_slots": len(slot_names),
        "n_windows_in": int(len(key)),
        "n_windows_out": int(keep.sum()),
        "n_dropped_unknown_keys": int((~keep).sum()),
        "max_char_in_word": int(char_in_word.max()),
        "source_npz": str(relative_path(npz_in)),
        "output_npz": str(relative_path(npz_out)),
    }
    maps_path = npz_out.with_name(npz_out.stem + "_label_maps.json")
    maps_path.write_text(json.dumps(label_maps, indent=2, ensure_ascii=False) + "\n")
    return label_maps



def run_subject(
    subject: str,
    *,
    delete_fif: bool,
    local_dir: Path,
) -> Path | None:
    subject = _normalize_subject(subject)
    print(f"\n=== {subject}: download logs ===", flush=True)
    download_logs(subject, local_dir)

    sessions = list_hub_sessions(subject)
    if not sessions:
        print(f"{subject}: no sessions found", flush=True)
        return None

    out_dir = ROOT / "processed" / subject
    for fif_dir, session_folder in sessions:
        print(f"\n=== {subject} {fif_dir}/{session_folder}: download ===", flush=True)
        try:
            download_session(subject, session_folder, local_dir)
        except Exception as e:
            print(f"DOWNLOAD FAILED {subject} {session_folder}: {e}", flush=True)
            traceback.print_exc()
            continue

        print(f"=== {subject} {fif_dir}/{session_folder}: build ===", flush=True)
        try:
            process_session(
                subject,
                fif_dir,
                session_folder,
                delete_fif=delete_fif,
                out_dir=out_dir,
            )
        except Exception as e:
            print(f"BUILD FAILED {subject} {session_folder}: {e}", flush=True)
            traceback.print_exc()
            continue

    out_path = subject_cache_path(subject)
    return out_path if out_path.is_file() else None


def build_hila_cache(
    subjects: list[str],
    *,
    local_dir: Path,
    hila_out: Path = DEFAULT_HILA_OUT,
    delete_fif: bool = False,
    drop_unknown_keys: bool = True,
) -> Path:
    """Build per-subject windows, then write the HiLa training npz."""
    local_dir = relative_path(local_dir)
    hila_out = relative_path(hila_out)
    done: list[str] = []
    for sid in subjects:
        sid = _normalize_subject(sid)
        if sid not in SUBJECT_TO_FIF_DIRS:
            raise SystemExit(f"Unknown subject {sid}")
        if sid in SKIP_SUBJECTS:
            print(f"warning: {sid} is in SKIP_SUBJECTS; skipping", flush=True)
            continue
        path = run_subject(sid, delete_fif=delete_fif, local_dir=local_dir)
        if path is not None:
            done.append(sid)
            print(f"{sid} OK -> {path}", flush=True)
        else:
            print(f"{sid} DONE with no cache", flush=True)
    if not done:
        raise SystemExit("No subject caches were written")
    combined = DEFAULT_COMBINED
    combine_subject_caches(done, combined)
    maps = export(combined, hila_out, drop_unknown_keys=drop_unknown_keys)
    print(
        json.dumps(
            {
                k: maps[k]
                for k in (
                    "n_windows_in",
                    "n_windows_out",
                    "n_dropped_unknown_keys",
                    "n_key_classes",
                    "n_sequence_classes",
                    "n_word_classes",
                    "n_subjects",
                    "max_char_in_word",
                    "output_npz",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    return hila_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", "-s", nargs="+", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument(
        "--delete-fif",
        action="store_true",
        help="Delete each FIF session folder after its windows are saved.",
    )
    parser.add_argument("--no-combine", action="store_true")
    parser.add_argument("--no-export", action="store_true",
                        help="Skip HiLa NPZ export after combine")
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Only combine existing subject caches + export HiLa NPZ",
    )
    parser.add_argument(
        "--hila-out",
        type=Path,
        default=DEFAULT_HILA_OUT,
        help=f"HiLa cache output (default: {DEFAULT_HILA_OUT.name})",
    )
    parser.add_argument("--local-dir", type=Path, default=ROOT)
    parser.add_argument(
        "--keep-unknown-keys",
        action="store_true",
        help="Keep non a–z/space keys as finger_id=-1 instead of dropping them.",
    )
    args = parser.parse_args(argv)

    print(
        f"Recipe=b2q: sfreq={SFREQ:g} Hz filter={L_FREQ:g}-{H_FREQ:g} Hz "
        f"window={WINDOW_PREFIX}_S* / {COMBINED_CACHE_STEM} "
        f"t=[{TMIN:g},{TMAX:g}]s",
        flush=True,
    )

    if args.all:
        subjects = list(COHORT_SUBJECTS)
    elif args.subject:
        subjects = [_normalize_subject(s) for s in args.subject]
    else:
        parser.error("Provide --all or --subject S1 ...")

    for sid in subjects:
        if sid not in SUBJECT_TO_FIF_DIRS:
            raise SystemExit(f"Unknown subject {sid}")
        if sid in SKIP_SUBJECTS:
            print(
                f"warning: {sid} is in SKIP_SUBJECTS (B2Q exclusion); skipping",
                flush=True,
            )
    subjects = [s for s in subjects if s not in SKIP_SUBJECTS]
    if not subjects:
        raise SystemExit("No subjects left after applying SKIP_SUBJECTS")

    done: list[str] = []
    if args.export_only:
        for sid in subjects:
            p = subject_cache_path(sid)
            if p.is_file():
                done.append(sid)
            else:
                print(f"missing {p}", flush=True)
    else:
        delete_fif = bool(args.delete_fif)
        local_dir = relative_path(args.local_dir)
        for sid in subjects:
            path = run_subject(sid, delete_fif=delete_fif, local_dir=local_dir)
            if path is not None:
                done.append(sid)
                print(f"{sid} OK -> {path}", flush=True)
            else:
                print(f"{sid} DONE with no cache", flush=True)

    combined = DEFAULT_COMBINED
    if not args.no_combine and done:
        combine_subject_caches(done, combined)

    if not args.no_export and combined.is_file():
        maps = export(
            combined,
            relative_path(args.hila_out),
            drop_unknown_keys=not args.keep_unknown_keys,
        )
        print(json.dumps({k: maps[k] for k in (
            "n_windows_in", "n_windows_out", "n_dropped_unknown_keys",
            "n_key_classes", "n_sequence_classes", "n_word_classes", "n_subjects",
            "max_char_in_word", "output_npz",
        )}, indent=2), flush=True)

    print(f"\nFinished subjects with caches: {done}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
