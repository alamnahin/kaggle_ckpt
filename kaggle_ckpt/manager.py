"""Core checkpoint manager for Kaggle and ephemeral environments."""

import os
import re
import shutil
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Union

import numpy as np
import torch
import torch.nn as nn

from .config import CheckpointConfig
from .paths import get_paths, check_disk_quota, format_bytes
from .atomic_io import (
    atomic_save,
    atomic_torch_load,
    safe_json_dump,
    safe_csv_dump,
    copy_artifacts,
)
from .metrics import MetricsTracker, json_safe_scalar, safe_metrics_dict
from .state_dict import load_state_dict_robust, extract_model_state, merge_ema_into_state


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------

class ArtifactSaver(Protocol):
    """Protocol for custom artifact savers (plots, reports, etc.)."""
    def __call__(self, out_dir: Path, **kwargs: Any) -> None: ...


class Logger(Protocol):
    """Protocol for optional external loggers (W&B, TensorBoard, etc.)."""
    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None: ...


# ---------------------------------------------------------------------------
# CheckpointManager
# ---------------------------------------------------------------------------

class CheckpointManager:
    """
    Production checkpoint manager for Kaggle and ephemeral environments.

    Handles the full lifecycle:
        1. Save checkpoints to fast ephemeral storage during training
        2. Track best/last with configurable retention
        3. Copy final artifacts to persistent storage on completion

    Framework-agnostic: works with raw PyTorch, Lightning, HuggingFace, etc.

    Example:
        >>> from kaggle_ckpt import CheckpointManager, CheckpointConfig
        >>> cfg = CheckpointConfig("swin_baseline", monitor="val_macro_f1", mode="max")
        >>> ckpt = CheckpointManager(cfg)
        >>>
        >>> for epoch in range(1, epochs + 1):
        ...     train_metrics = train_one_epoch(...)
        ...     val_metrics = validate(...)
        ...     state = {
        ...         "epoch": epoch,
        ...         "model": model.state_dict(),
        ...         "optimizer": optimizer.state_dict(),
        ...     }
        ...     ckpt.save_epoch(epoch, state, metrics=val_metrics)
        ...
        >>> ckpt.copy_final_artifacts(metrics=test_metrics, train_log=history)
    """

    def __init__(
        self,
        config: CheckpointConfig,
        external_logger: Optional[Logger] = None,
    ):
        self.cfg = config
        self.logger = external_logger
        self.metrics = MetricsTracker()

        # Resolve paths
        self.paths = get_paths(
            experiment_name=config.experiment_name,
            working_subdir=config.working_subdir,
            temp_subdir=config.temp_subdir,
        )

        self.temp_dir = self.paths["experiment_temp"]
        self.working_dir = self.paths["experiment_working"]

        # State
        self.best_score: Optional[float] = None
        self.best_epoch: int = -1
        self._epoch_checkpoints: List[Path] = []

        # Print info
        self._print_setup()

    def _print_setup(self) -> None:
        """Print directory layout on initialization."""
        print("📁 CheckpointManager initialized:")
        print(f"   Experiment:    {self.cfg.experiment_name}")
        print(f"   Temp dir:      {self.temp_dir}")
        print(f"   Working dir:   {self.working_dir}")
        print(f"   Monitor:       {self.cfg.monitor} ({self.cfg.mode})")
        print(f"   Retention:     keep_last_n={self.cfg.keep_last_n_checkpoints}")
        if self.cfg.use_ema:
            print(f"   EMA:           decay={self.cfg.ema_decay}")

    # -----------------------------------------------------------------------
    # Properties
    # -----------------------------------------------------------------------

    @property
    def best_model_path(self) -> Path:
        return self.temp_dir / "best_model.pth"

    @property
    def last_model_path(self) -> Path:
        return self.temp_dir / "last_checkpoint.pth"

    @property
    def model_dir(self) -> Path:
        return self.working_dir / "model"

    @property
    def config_dir(self) -> Path:
        return self.working_dir / "config"

    @property
    def logs_dir(self) -> Path:
        return self.working_dir / "logs"

    @property
    def metrics_dir(self) -> Path:
        return self.working_dir / "metrics"

    @property
    def raw_dir(self) -> Path:
        return self.working_dir / "raw_outputs"

    @property
    def figures_dir(self) -> Path:
        return self.working_dir / "figures"

    # -----------------------------------------------------------------------
    # Core save/load
    # -----------------------------------------------------------------------

    def save_epoch(
        self,
        epoch: int,
        state_dict: Dict[str, Any],
        metrics: Optional[Dict[str, Any]] = None,
        is_best: Optional[bool] = None,
    ) -> Dict[str, bool]:
        """
        Save checkpoint for current epoch.

        Args:
            epoch: Current epoch number
            state_dict: Full checkpoint state (model, optimizer, etc.)
            metrics: Validation metrics for this epoch
            is_best: Override auto-detection of best checkpoint

        Returns:
            Dict of save operation statuses {"last": bool, "best": bool, "epoch": bool}
        """
        results = {}

        # Track metrics
        if metrics is not None:
            self.metrics.log_epoch(epoch, **metrics)

        # Determine if best
        if is_best is None and metrics is not None:
            score = metrics.get(self.cfg.monitor)
            if score is not None:
                if self.best_score is None:
                    is_best = True
                else:
                    is_best = self.cfg.is_better(score, self.best_score)

        # Save last
        if self.cfg.save_last:
            results["last"] = atomic_save(
                state_dict, self.last_model_path, verbose=False
            )

        # Save best
        if is_best and self.cfg.save_best:
            results["best"] = atomic_save(
                state_dict, self.best_model_path, verbose=False
            )
            if metrics is not None:
                self.best_score = metrics.get(self.cfg.monitor)
            self.best_epoch = epoch
            print(f"  🌟 New best at epoch {epoch}: {self.cfg.monitor}={self.best_score:.4f}")

        # Periodic epoch checkpoints
        if (
            self.cfg.save_epoch_checkpoints
            and not is_best
            and epoch % max(1, self.cfg.save_epoch_every) == 0
        ):
            ckpt_path = self.temp_dir / f"checkpoint_epoch_{epoch}.pth"
            success = atomic_save(state_dict, ckpt_path, verbose=False)
            if success:
                self._epoch_checkpoints.append(ckpt_path)
                self._cleanup_old_epochs()
            results["epoch"] = success

        # Disk quota check
        if epoch % 5 == 0:  # Check every 5 epochs
            check_disk_quota(self.temp_dir, self.cfg.disk_quota_warn_gb)

        # External logging
        if self.logger is not None and metrics is not None:
            self.logger.log(metrics, step=epoch)

        return results

    def _cleanup_old_epochs(self) -> None:
        """Remove oldest epoch checkpoints beyond keep_last_n."""
        epoch_ckpts = sorted(
            self.temp_dir.glob("checkpoint_epoch_*.pth"),
            key=lambda p: int(re.search(r"checkpoint_epoch_(\d+)", p.name).group(1))
            if re.search(r"checkpoint_epoch_(\d+)", p.name) else 0
        )

        if len(epoch_ckpts) <= self.cfg.keep_last_n_checkpoints:
            return

        n_to_remove = len(epoch_ckpts) - self.cfg.keep_last_n_checkpoints
        for old in epoch_ckpts[:n_to_remove]:
            try:
                old.unlink()
                if old in self._epoch_checkpoints:
                    self._epoch_checkpoints.remove(old)
            except Exception:
                pass

    def load_best(
        self,
        map_location: str = "cpu",
        weights_only: bool = False,
    ) -> Dict[str, Any]:
        """Load best checkpoint. Raises FileNotFoundError if missing."""
        if not self.best_model_path.exists():
            raise FileNotFoundError(
                f"No best model found at {self.best_model_path}. "
                f"Has training produced a best checkpoint yet?"
            )
        return atomic_torch_load(self.best_model_path, map_location, weights_only)

    def load_last(
        self,
        map_location: str = "cpu",
        weights_only: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Load last checkpoint, or None if not found."""
        if not self.last_model_path.exists():
            return None
        return atomic_torch_load(self.last_model_path, map_location, weights_only)

    def load_checkpoint(
        self,
        path: Union[str, Path],
        map_location: str = "cpu",
        weights_only: bool = False,
    ) -> Dict[str, Any]:
        """Load arbitrary checkpoint path."""
        return atomic_torch_load(path, map_location, weights_only)

    # -----------------------------------------------------------------------
    # Model state helpers
    # -----------------------------------------------------------------------

    def load_model_weights(
        self,
        model: nn.Module,
        checkpoint: Optional[Dict[str, Any]] = None,
        strict: bool = True,
        use_ema: bool = False,
    ) -> None:
        """
        Load model weights from checkpoint with automatic EMA handling.

        Args:
            model: Target model
            checkpoint: Full checkpoint dict (loads best if None)
            strict: Require exact key matching
            use_ema: Prefer EMA weights if available in checkpoint
        """
        if checkpoint is None:
            checkpoint = self.load_best()

        state = extract_model_state(checkpoint)

        if use_ema and "ema_shadow" in checkpoint:
            state = merge_ema_into_state(state, checkpoint["ema_shadow"])
            print("✅ Loaded EMA weights")
        elif use_ema:
            warnings.warn("EMA requested but 'ema_shadow' not found in checkpoint")

        load_state_dict_robust(model, state, strict=strict, verbose=True)

    # -----------------------------------------------------------------------
    # Final artifact bundling
    # -----------------------------------------------------------------------

    def copy_final_artifacts(
        self,
        checkpoint: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
        train_log: Optional[List[Dict[str, Any]]] = None,
        class_names: Optional[List[str]] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
        config_dict: Optional[Dict[str, Any]] = None,
        custom_savers: Optional[List[ArtifactSaver]] = None,
        extra_files: Optional[Dict[str, Union[str, Path]]] = None,
    ) -> Path:
        """
        Copy final artifacts from temp to persistent working directory.

        This is the **critical** step for Kaggle: it ensures your best model
        survives the session end by promoting from /kaggle/temp to /kaggle/working.

        Args:
            checkpoint: Full checkpoint to save as final_model.pth (loads best if None)
            metrics: Final test/validation metrics dict
            train_log: List of per-epoch metric dicts (auto-saved as CSV)
            class_names: List of class names (saved as JSON)
            class_to_idx: Class name to index mapping (saved as JSON)
            config_dict: Training configuration dict (saved as JSON)
            custom_savers: List of custom ArtifactSaver callables
            extra_files: Dict of {relative_path: source_path} to copy

        Returns:
            Path to final working directory
        """
        print("\n" + "=" * 60)
        print("COPYING FINAL ARTIFACTS")
        print("=" * 60)

        # 1. Model weights
        if checkpoint is not None:
            atomic_save(checkpoint, self.model_dir / "final_model.pth")
        elif self.best_model_path.exists():
            shutil.copy2(self.best_model_path, self.model_dir / "best_model.pth")

        # Also save weights-only version
        if self.best_model_path.exists():
            best_ckpt = atomic_torch_load(self.best_model_path)
            if "model" in best_ckpt:
                atomic_save(best_ckpt["model"], self.model_dir / "model_weights_only.pth")
            if "ema_shadow" in best_ckpt:
                ema_state = merge_ema_into_state(
                    dict(best_ckpt["model"]), best_ckpt["ema_shadow"], strict=False
                )
                atomic_save(ema_state, self.model_dir / "ema_model_weights_only.pth")

        # 2. Configuration
        if config_dict is not None and self.cfg.copy_config:
            safe_json_dump(config_dict, self.config_dir / "config.json")

        if class_names is not None:
            safe_json_dump(class_names, self.config_dir / "classes.json")

        if class_to_idx is not None:
            safe_json_dump(class_to_idx, self.config_dir / "class_to_idx.json")

        # 3. Training log
        if train_log is not None and self.cfg.copy_logs:
            safe_csv_dump(train_log, self.logs_dir / "train_log.csv")

        # Also save metrics tracker history if available
        if self.metrics.get_history():
            safe_csv_dump(
                self.metrics.get_history(),
                self.logs_dir / "metrics_history.csv"
            )

        # 4. Metrics
        if metrics is not None and self.cfg.copy_metrics:
            safe_metrics = safe_metrics_dict(metrics)
            safe_metrics["best_epoch"] = self.best_epoch
            safe_metrics["best_score"] = json_safe_scalar(self.best_score)
            safe_metrics["model_selection"] = {
                "monitor": self.cfg.monitor,
                "mode": self.cfg.mode,
                "best_epoch": self.best_epoch,
                "best_score": json_safe_scalar(self.best_score),
            }
            safe_json_dump(safe_metrics, self.metrics_dir / "test_results.json")

        # 5. Custom artifact savers
        if custom_savers is not None and self.cfg.copy_figures:
            for i, saver in enumerate(custom_savers):
                try:
                    saver(self.figures_dir)
                except Exception as e:
                    warnings.warn(f"Custom saver {i} failed: {e}")

        # 6. Extra files
        if extra_files is not None:
            for rel_path, src_path in extra_files.items():
                dst = self.working_dir / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_path, dst)

        # 7. Summary
        total_size = sum(
            f.stat().st_size for f in self.working_dir.rglob("*") if f.is_file()
        )
        print(f"✅ Final bundle: {self.working_dir}")
        print(f"   Total size: {format_bytes(total_size)}")
        print(f"   Best epoch: {self.best_epoch} ({self.cfg.monitor}={self.best_score:.4f})")

        return self.working_dir

    # -----------------------------------------------------------------------
    # Utilities
    # -----------------------------------------------------------------------

    def get_summary(self) -> str:
        """Human-readable summary of checkpoint status."""
        lines = [
            f"CheckpointManager: {self.cfg.experiment_name}",
            f"  Best epoch: {self.best_epoch}",
            f"  Best score: {self.best_score}",
            f"  History: {len(self.metrics)} epochs",
        ]

        # Check what files exist
        if self.best_model_path.exists():
            size = self.best_model_path.stat().st_size
            lines.append(f"  Best model: {format_bytes(size)}")
        if self.last_model_path.exists():
            size = self.last_model_path.stat().st_size
            lines.append(f"  Last model: {format_bytes(size)}")

        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"CheckpointManager("
            f"experiment='{self.cfg.experiment_name}', "
            f"best_epoch={self.best_epoch}, "
            f"best_score={self.best_score:.4f}"
            f")"
        )
