#!/usr/bin/env python3
"""Download the public SpanishBCBL MEG set into data/SpanishBCBL.

Default subject is S1. Files land in the HiLa data folder for this repo.

Dataset: https://huggingface.co/datasets/bcbl190626/SpanishBCBL

Examples
--------
  python scripts/download_spanishbcbl.py --subject S1
  python scripts/download_spanishbcbl.py --subject S1 --build-cache
  python scripts/download_spanishbcbl.py --all --build-cache
  python scripts/download_spanishbcbl.py --subject S1 --session 220404
  python scripts/download_spanishbcbl.py --subject S1 --logs-only
  python scripts/download_spanishbcbl.py --list
  python scripts/download_spanishbcbl.py --list-sessions S1

--build-cache writes data/SpanishBCBL/processed/brain2qwerty_v1_window.npz
from the subjects in this run. FIF files stay on disk.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ID = "bcbl190626/SpanishBCBL"
REPO_TYPE = "dataset"
# HiLa data root for this repo, relative to the working directory.
ROOT = Path(os.path.relpath(Path(__file__).resolve().parents[1] / "data" / "SpanishBCBL"))

# Brain2Qwerty-style mapping (folder prefix -> S#). Duplicate / mislabeled
# folders are omitted (02__2810, 04_3660, 14_9876).
SUBJECT_TO_FIF_DIRS: dict[str, list[str]] = {
    "S1": ["01_9228"],
    "S2": ["02_2810"],
    "S3": ["03_11123"],
    "S4": ["04_9876"],
    "S5": ["05_3660"],
    "S6": ["06_10216"],
    "S7": ["07_10038"],
    "S8": ["08_11374", "8_11374"],
    "S9": ["09_11482"],
    "S10": ["10_3660"],
    "S11": ["11_11787"],
    "S12": ["12_11937"],
    "S13": ["13_8233"],
    "S14": ["14_9875"],
    "S15": ["15_9337"],
    "S16": ["16_11878"],
    "S17": ["17_11721"],
    "S18": ["18_9228"],
    "S19": ["19_9696"],
    "S20": ["20_11966"],
    "S21": ["21_3660"],
    "S22": ["22_9788"],
    "S23": ["23_9948"],
    "S24": ["24_7010"],
    "S25": ["25_12032"],
}

# Match Brain2Qwerty exclusions: S13 left-handed (no MEG logs), S23 metallic implant.
SKIP_SUBJECTS: set[str] = {"S13", "S23"}

SUBJECT_NAMES: list[str] = list(SUBJECT_TO_FIF_DIRS.keys())
COHORT_SUBJECTS: list[str] = [s for s in SUBJECT_NAMES if s not in SKIP_SUBJECTS]


def _normalize_subject(s: str) -> str:
    s = s.strip().upper()
    if s.startswith("S") and s[1:].isdigit():
        return f"S{int(s[1:])}"
    if s.isdigit():
        return f"S{int(s)}"
    raise ValueError(f"Expected subject like S1 / 1, got {s!r}")


def _require_hub():
    try:
        from huggingface_hub import snapshot_download  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            "huggingface_hub is required. Install with:\n"
            "  pip install -U huggingface_hub"
        ) from e


def _patterns_for_subject(sid: str) -> list[str]:
    fif_dirs = SUBJECT_TO_FIF_DIRS.get(sid)
    if not fif_dirs:
        raise KeyError(
            f"Unknown subject {sid}. Known: {', '.join(SUBJECT_TO_FIF_DIRS)}"
        )
    patterns = [f"MEG/FIF/{d}/**" for d in fif_dirs]
    patterns.append(f"MEG/logs/{sid}-*")
    patterns.append("README.md")
    return patterns


def _patterns_for_logs(sid: str) -> list[str]:
    if sid not in SUBJECT_TO_FIF_DIRS:
        raise KeyError(
            f"Unknown subject {sid}. Known: {', '.join(SUBJECT_TO_FIF_DIRS)}"
        )
    return [f"MEG/logs/{sid}-*", "README.md"]


def _patterns_for_session(sid: str, session: str) -> list[str]:
    """Allow-patterns for one FIF session folder + subject logs."""
    fif_dirs = SUBJECT_TO_FIF_DIRS.get(sid)
    if not fif_dirs:
        raise KeyError(
            f"Unknown subject {sid}. Known: {', '.join(SUBJECT_TO_FIF_DIRS)}"
        )
    session = str(session).strip()
    patterns = [f"MEG/FIF/{d}/{session}/**" for d in fif_dirs]
    patterns.extend(_patterns_for_logs(sid))
    return patterns


def _dedupe(patterns: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for p in patterns:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _snapshot(allow: list[str], local_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading from {REPO_ID}")
    print(f"  local_dir: {local_dir}")
    print(f"  patterns:  {allow}")
    path = snapshot_download(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        local_dir=str(local_dir),
        allow_patterns=allow,
    )
    print(f"Done: {path}")
    return Path(path)


def download_subjects(subjects: list[str], local_dir: Path) -> Path:
    _require_hub()
    patterns: list[str] = []
    for sid in subjects:
        patterns.extend(_patterns_for_subject(sid))
    return _snapshot(_dedupe(patterns), local_dir)


def download_logs(subject: str, local_dir: Path) -> Path:
    _require_hub()
    sid = _normalize_subject(subject)
    return _snapshot(_patterns_for_logs(sid), local_dir)


def download_session(subject: str, session: str, local_dir: Path) -> Path:
    """Download one session FIF tree + subject logs."""
    _require_hub()
    sid = _normalize_subject(subject)
    return _snapshot(_patterns_for_session(sid, session), local_dir)


def list_hub_sessions(subject: str) -> list[tuple[str, str]]:
    """Return ``(fif_dir, session_folder)`` pairs for a subject from the Hub.

    Falls back to local ``MEG/FIF`` listing if the Hub listing fails.
    """
    sid = _normalize_subject(subject)
    fif_dirs = SUBJECT_TO_FIF_DIRS[sid]
    found: list[tuple[str, str]] = []

    try:
        from huggingface_hub import HfApi

        api = HfApi()
        files = api.list_repo_files(REPO_ID, repo_type=REPO_TYPE)
        sessions: set[tuple[str, str]] = set()
        for f in files:
            if not f.startswith("MEG/FIF/"):
                continue
            parts = f.split("/")
            # MEG/FIF/<fif_dir>/<session>/...
            if len(parts) < 5:
                continue
            d, sess = parts[2], parts[3]
            if d in fif_dirs:
                sessions.add((d, sess))
        found = sorted(sessions)
    except Exception as e:
        print(f"warning: Hub session listing failed ({e}); trying local", flush=True)

    if found:
        return found

    # Local fallback
    for d in fif_dirs:
        base = ROOT / "MEG" / "FIF" / d
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            if child.is_dir():
                found.append((d, child.name))
    return found


def local_session_dir(fif_dir: str, session: str) -> Path:
    return ROOT / "MEG" / "FIF" / fif_dir / session


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subject",
        "-s",
        nargs="+",
        help="Subject id(s), e.g. S1 or 1",
    )
    parser.add_argument(
        "--session",
        type=str,
        default=None,
        help="FIF session folder name (e.g. 220404). Requires single --subject.",
    )
    parser.add_argument(
        "--logs-only",
        action="store_true",
        help="Download only MEG/logs for the given subject(s).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Use the Brain2Qwerty cohort (all subjects except S13 and S23).",
    )
    parser.add_argument(
        "--build-cache",
        action="store_true",
        help=(
            "After download, build the HiLa window cache at "
            "data/SpanishBCBL/processed/brain2qwerty_v1_window.npz. "
            "Needs mne and scipy."
        ),
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=ROOT,
        help=f"Dataset root (default: {ROOT})",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print subject -> FIF directory mapping and exit",
    )
    parser.add_argument(
        "--list-sessions",
        metavar="SUBJECT",
        default=None,
        help="List Hub/local session folders for one subject and exit",
    )
    args = parser.parse_args(argv)

    if args.list:
        for sid, dirs in SUBJECT_TO_FIF_DIRS.items():
            print(f"{sid:4s}  {' '.join(dirs)}")
        return 0

    if args.list_sessions is not None:
        sid = _normalize_subject(args.list_sessions)
        for d, sess in list_hub_sessions(sid):
            print(f"{sid}\t{d}\t{sess}")
        return 0

    if args.all and args.subject:
        parser.error("Use either --all or --subject, not both")
    if args.all:
        subjects = list(COHORT_SUBJECTS)
    elif args.subject:
        subjects = [_normalize_subject(s) for s in args.subject]
    else:
        subjects = ["S1"]
    local_dir = Path(args.local_dir).expanduser()
    if local_dir.is_absolute():
        local_dir = Path(os.path.relpath(local_dir))

    if args.build_cache and args.logs_only:
        parser.error("--build-cache needs FIF files; do not pass --logs-only")
    if args.build_cache and args.session is not None:
        parser.error("--build-cache uses every session for the subject; do not pass --session")

    if args.session is not None:
        if len(subjects) != 1:
            parser.error("--session requires exactly one --subject")
        download_session(subjects[0], args.session, local_dir)
        return 0

    if args.logs_only:
        for sid in subjects:
            download_logs(sid, local_dir)
        return 0

    if args.build_cache:
        # build_hila_cache downloads each session, then writes the npz.
        from create_cache_windows import DEFAULT_HILA_OUT, build_hila_cache

        build_hila_cache(subjects, local_dir=local_dir, hila_out=DEFAULT_HILA_OUT)
        return 0

    download_subjects(subjects, local_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
