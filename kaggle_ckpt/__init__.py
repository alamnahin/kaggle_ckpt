"""
kaggle-ckpt: Production checkpoint management for Kaggle and ephemeral environments.

Features:
    - Automatic /kaggle/temp (fast ephemeral) → /kaggle/working (persistent) promotion
    - Atomic saves with PID-scoped temp files (crash-safe)
    - Configurable retention policies (keep_last_n, save_every_n)
    - EMA state serialization
    - Automatic artifact bundling (weights, metrics, logs, figures)
    - Kaggle environment auto-detection with local fallback
    - Framework-agnostic: works with raw PyTorch, Lightning, HF, etc.

Quickstart:
    >>> from kaggle_ckpt import CheckpointManager, CheckpointConfig
    >>> ckpt = CheckpointManager(CheckpointConfig("my_experiment"))
    >>> ckpt.save_epoch(epoch, state_dict, is_best=True)
    >>> ckpt.copy_final_artifacts(metrics=test_metrics)
"""

__version__ = "0.1.0"
__author__ = "Md. Nahin Alam"

from .atomic_io import atomic_save, atomic_torch_load, safe_csv_dump, safe_json_dump
from .config import CheckpointConfig
from .ema import EMA
from .manager import CheckpointManager
from .paths import get_kaggle_paths, get_paths, is_kaggle
from .state_dict import add_module_prefix, load_state_dict_robust, strip_module_prefix

__all__ = [
    # Core
    "CheckpointConfig",
    "CheckpointManager",
    # Paths
    "get_kaggle_paths",
    "is_kaggle",
    "get_paths",
    # I/O
    "atomic_save",
    "atomic_torch_load",
    "safe_json_dump",
    "safe_csv_dump",
    # State dict helpers
    "load_state_dict_robust",
    "strip_module_prefix",
    "add_module_prefix",
    # EMA
    "EMA",
]
