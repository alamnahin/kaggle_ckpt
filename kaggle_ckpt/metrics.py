"""Metric tracking, serialization, and safe conversion."""

import warnings
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch


def json_safe_scalar(x: Any) -> Any:
    """
    Convert arbitrary value to JSON-safe Python type.

    Handles: None, primitives, numpy scalars, torch tensors, numpy arrays.
    NaN/Inf → None.
    """
    if x is None:
        return None
    if isinstance(x, (int, float, str, bool)):
        return x
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        val = float(x)
        if np.isnan(val) or np.isinf(val):
            return None
        return val
    if isinstance(x, torch.Tensor):
        if x.ndim == 0:
            return json_safe_scalar(x.item())
        return x.detach().cpu().numpy().tolist()
    if isinstance(x, np.ndarray):
        if x.ndim == 0:
            return json_safe_scalar(x.item())
        return x.tolist()
    return str(x)


def safe_metrics_dict(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Convert entire metrics dict to JSON-safe form."""
    return {k: json_safe_scalar(v) for k, v in metrics.items()}


class MetricsTracker:
    """
    Track metrics across epochs with automatic history logging.

    Usage:
        >>> tracker = MetricsTracker()
        >>> tracker.log_epoch(epoch=1, train_loss=0.5, val_f1=0.82)
        >>> tracker.get_history()  # List[Dict] for CSV export
        >>> tracker.get_best("val_f1", mode="max")  # Best epoch info
    """

    def __init__(self):
        self.history: List[Dict[str, Any]] = []
        self._current: Dict[str, Any] = {}

    def log_epoch(self, epoch: int, **kwargs) -> None:
        """Log metrics for one epoch."""
        entry = {"epoch": int(epoch)}
        entry.update({k: json_safe_scalar(v) for k, v in kwargs.items()})
        self.history.append(entry)

    def get_history(self) -> List[Dict[str, Any]]:
        """Return full training history."""
        return self.history

    def get_best(
        self,
        metric: str,
        mode: str = "max",
    ) -> Optional[Dict[str, Any]]:
        """
        Find best epoch by given metric.

        Returns:
            Best epoch dict, or None if history is empty
        """
        if not self.history:
            return None

        valid = [e for e in self.history if metric in e and e[metric] is not None]
        if not valid:
            return None

        if mode == "max":
            best = max(valid, key=lambda e: e[metric])
        else:
            best = min(valid, key=lambda e: e[metric])

        return best

    def get_last(self, n: int = 1) -> List[Dict[str, Any]]:
        """Return last N epoch entries."""
        return self.history[-n:] if self.history else []

    def summary(self) -> str:
        """Human-readable summary of tracked metrics."""
        if not self.history:
            return "No metrics tracked yet."

        lines = ["Metrics Summary:", "-" * 40]
        epochs = len(self.history)
        lines.append(f"Epochs tracked: {epochs}")

        # Find best for common metrics
        for metric in ["val_macro_f1", "val_loss", "val_acc1"]:
            best = self.get_best(metric, mode="max" if "f1" in metric or "acc" in metric else "min")
            if best:
                lines.append(f"  Best {metric}: {best[metric]:.4f} (epoch {best['epoch']})")

        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self.history)

    def __repr__(self) -> str:
        return f"MetricsTracker(epochs={len(self.history)})"
