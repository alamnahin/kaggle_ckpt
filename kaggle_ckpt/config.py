"""Declarative checkpoint configuration."""

import re
from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class CheckpointConfig:
    """
    Configuration for checkpoint management behavior.

    All parameters have sensible defaults for Kaggle environments.
    """

    # Identity
    experiment_name: str
    """Unique experiment identifier (used for directory naming)."""

    # Path layout
    working_subdir: str = "experiments"
    """Root directory under /kaggle/working."""

    temp_subdir: Optional[str] = None
    """Root directory under /kaggle/temp (defaults to experiment_name)."""

    # Retention policy
    save_best: bool = True
    """Keep best checkpoint (by monitored metric)."""

    save_last: bool = True
    """Keep most recent checkpoint."""

    save_epoch_checkpoints: bool = False
    """Save checkpoints at regular intervals."""

    save_epoch_every: int = 5
    """Save epoch checkpoint every N epochs (if save_epoch_checkpoints=True)."""

    keep_last_n_checkpoints: int = 3
    """Maximum number of epoch checkpoints to retain (oldest deleted)."""

    # What to include in checkpoint
    save_optimizer: bool = True
    save_scheduler: bool = True
    save_scaler: bool = True
    save_train_log: bool = True

    # EMA
    use_ema: bool = False
    ema_decay: float = 0.9998

    # Monitoring
    monitor: str = "val_macro_f1"
    """Metric name to track for 'best' checkpoint selection."""

    mode: str = "max"
    """'max' or 'min' for monitor metric."""

    # Safety
    validate_experiment_name: bool = True
    """Reject experiment names with path traversal characters."""

    disk_quota_warn_gb: float = 15.0
    """Warn when temp directory exceeds this size (GB)."""

    # Final artifacts
    copy_config: bool = True
    copy_logs: bool = True
    copy_metrics: bool = True
    copy_figures: bool = True

    def __post_init__(self):
        if self.validate_experiment_name:
            invalid = ["/", "\\", "..", " "]
            if any(c in self.experiment_name for c in invalid):
                raise ValueError(
                    f"Invalid experiment_name: {self.experiment_name}. "
                    f"Cannot contain: {invalid}"
                )

        if self.mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {self.mode}")

        if not 0.0 <= self.ema_decay <= 1.0:
            raise ValueError(f"ema_decay must be in [0, 1], got {self.ema_decay}")

        if self.keep_last_n_checkpoints < 0:
            raise ValueError("keep_last_n_checkpoints must be >= 0")

    @property
    def is_better(self):
        """Return comparison operator for current mode."""
        if self.mode == "max":
            return lambda new, old: new > old
        return lambda new, old: new < old

    def __repr__(self) -> str:
        return (
            f"CheckpointConfig("
            f"experiment='{self.experiment_name}', "
            f"monitor='{self.monitor}', "
            f"mode='{self.mode}', "
            f"keep_last_n={self.keep_last_n_checkpoints}"
            f")"
        )
