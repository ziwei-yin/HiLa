"""Experiment management utilities."""

import json
import logging
from typing import Any, Dict

import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from HiLa.base.config import Config, as_relative


def resolve_paths_root(root_dir: Any) -> Path:
    """Return ``config.paths.root`` relative to the current working directory."""
    if root_dir is None:
        raise ValueError("Experiment root directory not specified in config.")
    s = str(root_dir).strip()
    if not s:
        raise ValueError("Experiment root directory not specified in config.")
    return as_relative(s)


def create_experiment_dir(
    config: Config,
    create_subdirs: bool = True,
) -> Config:
    """
    Create experiment directory under ``config.paths.root`` / ``config.paths.output_dir``.

    Folder name is ``{experiment.name}_{timestamp}``. If ``config.data.seed`` is set (int),
    uses ``{experiment.name}_seed{N}_{timestamp}`` so multi-seed sweeps are easy to browse.

    Sets ``config.paths.exp_dir``, ``checkpoints``, and ``results``. Mutates and returns
    the same ``Config`` instance.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root_dir = getattr(config.paths, "root", None)
    root_path = resolve_paths_root(root_dir)
    setattr(config.paths, "root", str(root_path))
    output_dir = getattr(config.paths, "output_dir", None)
    if output_dir is None:
        raise ValueError("paths.output_dir not specified in config.")
    exp_name = str(getattr(config.experiment, "name", "") or "").strip() or "experiment"
    seed_slug: str | None = None
    data_obj = getattr(config, "data", None)
    if data_obj is not None:
        sv = getattr(data_obj, "seed", None)
        if sv is not None:
            try:
                seed_slug = str(int(sv))
            except (TypeError, ValueError):
                seed_slug = None
    if seed_slug is not None:
        run_dir_name = f"{exp_name}_seed{seed_slug}_{timestamp}"
    else:
        run_dir_name = f"{exp_name}_{timestamp}"
    exp_dir = as_relative(root_path / str(output_dir).strip() / run_dir_name)
    config.paths.exp_dir = str(exp_dir)
    config.paths.checkpoints = str(as_relative(exp_dir / "checkpoints"))
    config.paths.results = str(as_relative(exp_dir / "results"))
    if create_subdirs:
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (exp_dir / "results").mkdir(parents=True, exist_ok=True)
    
    return config



def setup_logging(exp_dir: Path, log_file: str = "train.log", level: int = logging.INFO) -> logging.Logger:
    """
    Setup logging to file and console.
    
    Args:
        log_dir: Directory to save log file
        log_file: Name of log file (default: "train.log")
        level: Logging level (default: logging.INFO)
        
    Returns:
        logging.Logger: Configured logger instance
    """
    log_file_path = Path(exp_dir) / log_file
    
    # Root logger so all module loggers propagate here.
    logger = logging.getLogger()
    logger.setLevel(level)
    
    # Remove existing handlers to avoid duplicates
    logger.handlers = []
    
    # File handler
    file_handler = logging.FileHandler(log_file_path)
    file_handler.setLevel(level)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    
    # Formatter: second resolution, no level prefix (message carries intent).
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def set_seed(seed: int):
    """Set numpy and PyTorch RNG seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_to_device(data: Any, device: torch.device) -> Any:
    """Recursively move tensors in dict/list/tuple to device."""
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, dict):
        return {k: move_to_device(v, device) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return type(data)(move_to_device(v, device) for v in data)
    return data


def save_metrics(metrics: Dict[str, Any], output_path: Path) -> None:
    """
    Save training metrics to JSON file.
    
    Automatically converts numpy/PyTorch types to native Python types
    for JSON serialization.
    
    Args:
        metrics: Dictionary of metrics to save
        output_path: Path to save metrics JSON file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    def convert_to_native(obj):
        """Recursively convert numpy / torch types to JSON-serializable Python values."""
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert_to_native(item) for item in obj]
        if hasattr(obj, "item") and hasattr(obj, "dim"):
            if obj.dim() == 0:
                return obj.item()
            return obj.cpu().detach().tolist()
        return obj
    
    metrics_serializable = convert_to_native(metrics)
    
    with open(output_path, 'w') as f:
        json.dump(metrics_serializable, f, indent=2)
