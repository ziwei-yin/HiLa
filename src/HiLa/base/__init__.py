"""Core abstractions for models, configs, and trainers."""
from .config import Config
from .trainer import StepOutput, Trainer

__all__ = ["Config", "StepOutput", "Trainer"]
