"""Canonical SpanishBCBL session-slot and participant constants.

Global session-slot IDs are 1-based and ordered by numeric recording then session::

    S1_session1 → 1
    S1_session2 → 2
    S2_session1 → 3
    ...

Brain2Qwerty V1 merges a few recording folders into one person::

    S18 → S1, S14 → S4, S10 → S5, S21 → S5
    → 19 unique subjects (controls / S13 / S23 excluded upstream)

Source of truth: ``session_slot_ids.json`` in the SpanishBCBL dataset root.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

_ROOT = Path(os.path.relpath(Path(__file__).resolve().parents[1] / "data" / "SpanishBCBL"))
SESSION_SLOT_IDS_PATH = _ROOT / "session_slot_ids.json"

# Recording folder id → canonical Brain2Qwerty V1 participant id.
RECORDING_MERGE: dict[str, str] = {
    "S18": "S1",
    "S14": "S4",
    "S10": "S5",
    "S21": "S5",
}


def _load_slots() -> list[dict]:
    data = json.loads(SESSION_SLOT_IDS_PATH.read_text(encoding="utf-8"))
    slots = list(data["slots"])
    slots.sort(key=lambda r: int(r["id"]))
    return slots


SESSION_SLOTS: list[dict] = _load_slots()
SESSION_SLOT_NAMES: list[str] = [str(r["name"]) for r in SESSION_SLOTS]
SLOT_NAME_TO_ID: dict[str, int] = {str(r["name"]): int(r["id"]) for r in SESSION_SLOTS}
ID_TO_SLOT_NAME: dict[int, str] = {int(r["id"]): str(r["name"]) for r in SESSION_SLOTS}
N_SESSION_SLOTS: int = len(SESSION_SLOTS)


def slot_name(subject: str, session_id: int) -> str:
    return f"{subject}_session{int(session_id)}"


def global_session_id(subject: str, session_id: int) -> int:
    """Return the 1-based global id for ``(recording_subject, session_id)``."""
    name = slot_name(subject, session_id)
    try:
        return SLOT_NAME_TO_ID[name]
    except KeyError as e:
        raise KeyError(
            f"Unknown session slot {name!r}; add it to {SESSION_SLOT_IDS_PATH.name}"
        ) from e


def recording_from_slot(slot: str) -> str:
    """``S1_session2`` → ``S1``."""
    name = str(slot)
    if "_session" in name:
        return name.split("_session", 1)[0]
    return name


def merged_subject(recording: str) -> str:
    """Map recording folder id to Brain2Qwerty V1 participant id."""
    rec = str(recording)
    return RECORDING_MERGE.get(rec, rec)


def merged_subject_from_slot(slot: str) -> str:
    return merged_subject(recording_from_slot(slot))


def _subject_sort_key(name: str) -> int:
    return int(str(name)[1:])


def merged_subject_ids(slot_names: list[str] | None = None) -> list[str]:
    """Sorted unique merged participant names (default: full cohort slots)."""
    names = slot_names if slot_names is not None else SESSION_SLOT_NAMES
    merged = {merged_subject_from_slot(s) for s in names}
    return sorted(merged, key=_subject_sort_key)


MERGED_SUBJECT_IDS: list[str] = merged_subject_ids()
MERGED_SUBJECT_TO_ID: dict[str, int] = {s: i for i, s in enumerate(MERGED_SUBJECT_IDS)}
N_MERGED_SUBJECTS: int = len(MERGED_SUBJECT_IDS)
N_SESSIONS: int = 2  # visit index within a recording (session_id 1 or 2)


def merged_subject_index(recording: str) -> int:
    """0-based subject_id for SubjectMap / CE (after RECORDING_MERGE)."""
    return int(MERGED_SUBJECT_TO_ID[merged_subject(recording)])


def session_index(session_id: int) -> int:
    """Map visit number 1|2 → 0-based session index for CE heads."""
    sid = int(session_id)
    if sid in (1, 2):
        return sid - 1
    raise ValueError(f"Unexpected session_id={session_id!r}; expected 1 or 2")


def slot_id_map_from_label_maps(maps: dict) -> dict[str, int]:
    """Resolve name→id from label maps, falling back to this constants file."""
    raw = maps.get("session_slot_to_id") if isinstance(maps, dict) else None
    if isinstance(raw, dict) and raw:
        return {str(k): int(v) for k, v in raw.items()}
    slots = [str(s) for s in (maps.get("session_slots") or [])] if maps else []
    if slots and slots == SESSION_SLOT_NAMES:
        return dict(SLOT_NAME_TO_ID)
    # Legacy caches: list index was the id (0-based).
    if slots:
        return {name: i for i, name in enumerate(slots)}
    return dict(SLOT_NAME_TO_ID)
