"""
Base configuration class with nested YAML support.

# Load from YAML
config = Config.from_yaml("config.yaml")

# Access nested values
print(config.paths.experiment_name)

# Update values
config.update({"encoder.dropout": 0.2})

# Save to YAML
config.to_yaml("output.yaml")
"""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Union

import yaml

_PATHS_ROOT_ENV = "HILA_ROOT"
_DEFAULT_PATHS_ROOT = "."
_LOCAL_PATHS_FILENAME = "local_paths.yaml"


def as_relative(path: Any) -> Path:
    """Return ``path`` relative to the current working directory."""
    text = os.path.expandvars(os.path.expanduser(str(path).strip()))
    p = Path(text)
    if p.is_absolute():
        return Path(os.path.relpath(p))
    return p


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return as_relative(parent)
    return as_relative(here.parents[2])


def _expand_path_str(value: Any) -> str:
    return os.path.expandvars(os.path.expanduser(str(value).strip()))


def _load_local_paths() -> Dict[str, Any]:
    """Load gitignored ``local_paths.yaml`` from the repo root, if present."""
    path = _repo_root() / _LOCAL_PATHS_FILENAME
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a mapping, got {type(loaded)}")
    return loaded


def _paths_root_from_env_local_or_yaml(root: Any, local_root: Any = None) -> str:
    """
    Resolve ``paths.root``.

    Precedence: ``HILA_ROOT`` env > ``local_paths.yaml`` > experiment YAML > default.
    """
    env_root = os.environ.get(_PATHS_ROOT_ENV)
    if env_root is not None and env_root.strip():
        selected = env_root
    elif local_root is not None and str(local_root).strip():
        selected = local_root
    elif root is not None and str(root).strip():
        selected = root
    else:
        selected = _DEFAULT_PATHS_ROOT
    return _expand_path_str(selected)


def _norm_prefix(prefix: str) -> str:
    return os.path.normpath(_expand_path_str(prefix)).rstrip(os.sep)


def _rewrite_absolute_path_strings(
    node: Any,
    *,
    from_prefixes: list[str],
    to_root: str,
) -> Any:
    """Remap absolute path strings that start with any ``from_prefixes`` onto ``to_root``."""
    prefixes = [_norm_prefix(p) for p in from_prefixes if p and str(p).strip()]
    prefixes = [p for p in prefixes if p]
    to_root_n = _norm_prefix(to_root)
    if not prefixes or not to_root_n:
        return node

    def _rewrite_str(s: str) -> str:
        expanded = _expand_path_str(s)
        if not os.path.isabs(expanded):
            return s
        normed = os.path.normpath(expanded)
        for prefix in prefixes:
            if normed == prefix:
                return to_root_n
            if normed.startswith(prefix + os.sep):
                return os.path.normpath(to_root_n + normed[len(prefix) :])
        return s

    if isinstance(node, dict):
        return {
            k: _rewrite_absolute_path_strings(v, from_prefixes=prefixes, to_root=to_root_n)
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [
            _rewrite_absolute_path_strings(v, from_prefixes=prefixes, to_root=to_root_n)
            for v in node
        ]
    if isinstance(node, str):
        return _rewrite_str(node)
    return node


def _apply_local_cache_override(out: Dict[str, Any], local: Dict[str, Any]) -> None:
    local_data = local.get("data")
    if not isinstance(local_data, dict):
        return
    local_window = local_data.get("window")
    if not isinstance(local_window, dict) or "cache_npz" not in local_window:
        return
    data = out.setdefault("data", {})
    if not isinstance(data, dict):
        return
    window = data.setdefault("window", {})
    if not isinstance(window, dict):
        return
    window["cache_npz"] = local_window["cache_npz"]


def merge_raw_with_constants(raw: Union[Dict[str, Any], "Config"]) -> Dict[str, Any]:
    """
    Return a new plain dict. Require ``data.subject_ids``, ``data.area``, and ``data.freq``.
    Join relative ``meg_dir`` / ``emg_dir`` with ``paths.root``. Drop legacy ``data.no_trials``.

    Also applies gitignored ``local_paths.yaml`` / ``HILA_ROOT`` for ``paths.root``,
    and remaps stale absolute path strings onto the effective root.
    """
    if isinstance(raw, Config):
        raw = raw.to_dict()
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping or Config, got {type(raw)}")

    local = _load_local_paths()
    local_paths = local.get("paths") if isinstance(local.get("paths"), dict) else {}
    local_root = local_paths.get("root")

    out = deepcopy(raw)
    paths = out.get("paths") if isinstance(out.get("paths"), dict) else {}
    out["paths"] = dict(paths)
    yaml_root = out["paths"].get("root")
    out["paths"]["root"] = _paths_root_from_env_local_or_yaml(yaml_root, local_root=local_root)

    rewrite_prefixes: list[str] = []
    raw_prefixes = local.get("rewrite_prefixes")
    if isinstance(raw_prefixes, (list, tuple)):
        rewrite_prefixes.extend(str(p) for p in raw_prefixes if p is not None and str(p).strip())
    for candidate in (yaml_root, _DEFAULT_PATHS_ROOT):
        if candidate is not None and str(candidate).strip():
            rewrite_prefixes.append(str(candidate))
    effective_root = str(out["paths"]["root"])
    if _norm_prefix(effective_root) not in {_norm_prefix(p) for p in rewrite_prefixes}:
        out = _rewrite_absolute_path_strings(
            out, from_prefixes=rewrite_prefixes, to_root=effective_root
        )
        out["paths"]["root"] = effective_root

    _apply_local_cache_override(out, local)

    data = out.get("data") if isinstance(out.get("data"), dict) else {}
    out["data"] = data

    raw_subj = data.get("subject_ids")
    if raw_subj is None:
        raise KeyError("Missing required config.data.subject_ids")
    if not isinstance(raw_subj, (list, tuple)):
        data["subject_ids"] = [str(raw_subj)]

    if data.get("area") is None:
        raise KeyError("Missing required config.data.area")

    freq = data.get("freq")
    if freq is None:
        raise KeyError("Missing required config.data.freq")
    data["freq"] = int(freq)

    data.pop("no_trials", None)

    paths_out = out["paths"]
    root = paths_out.get("root")
    if root is None:
        exp = out.get("experiment")
        if isinstance(exp, dict):
            root = exp.get("root")
    root_s = "" if root is None else str(root)

    def _layout_path(p: Any) -> str:
        if p is None:
            return ""
        s = os.path.normpath(str(p))
        if not os.path.isabs(s) and root_s:
            s = os.path.normpath(os.path.join(root_s, s))
        return str(as_relative(s))

    for key in ("meg_dir", "emg_dir"):
        if key in paths_out and paths_out[key] is not None:
            paths_out[key] = _layout_path(paths_out[key])

    return out


class Config:
    """Nested config from dict/YAML; dot access."""

    def __init__(self, data: Dict[str, Any] = None, **kwargs):
        data = {**(data or {}), **kwargs}
        for key, value in data.items():
            if isinstance(value, dict):
                object.__setattr__(self, key, Config(value))
            else:
                object.__setattr__(self, key, value)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        raise AttributeError(
            f"Config key '{name}' not found. "
            f"Make sure it is defined in your YAML config file."
        )

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Config":
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")

        with open(yaml_path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}

        if not isinstance(loaded, dict):
            raise ValueError(f"YAML file must contain a dictionary, got {type(loaded)}")

        return cls(merge_raw_with_constants(loaded))

    def to_yaml(self, path: str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if key.startswith("_"):
                continue
            result[key] = value.to_dict() if isinstance(value, Config) else value
        return result

    def update(self, updates: Dict[str, Any]) -> None:
        for key, value in updates.items():
            if "." in key:
                parts = key.split(".")
                obj = self
                for part in parts[:-1]:
                    next_obj = getattr(obj, part, None)
                    if next_obj is None:
                        next_obj = Config()
                        setattr(obj, part, next_obj)
                    obj = next_obj
                setattr(obj, parts[-1], value)
            elif isinstance(value, dict):
                existing = getattr(self, key, None)
                if isinstance(existing, Config):
                    existing.update(value)
                else:
                    setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    def copy(self) -> "Config":
        return self.__class__(self.to_dict())

    def effective_root(self) -> str:
        r = getattr(self.paths, "root", None) if hasattr(self, "paths") else None
        if r is None and hasattr(self, "experiment"):
            r = getattr(self.experiment, "root", None)
        return "" if r is None else str(r)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.to_dict()})"

    @classmethod
    def check_config(cls, raw: Union[Dict[str, Any], "Config"]) -> "Config":
        """Validate *raw* and return a new :class:`Config` tree."""
        return cls(merge_raw_with_constants(raw))

    @classmethod
    def merge_experiment_with_constants(cls, raw: Union[Dict[str, Any], "Config"]) -> Dict[str, Any]:
        return merge_raw_with_constants(raw)
