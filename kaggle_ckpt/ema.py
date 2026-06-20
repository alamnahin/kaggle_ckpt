"""Exponential Moving Average (EMA) for model parameters."""

import warnings
from typing import Dict, Optional

import torch
import torch.nn as nn


class EMA:
    """
    Exponential Moving Average of model parameters.

    Maintains shadow copies of parameters that are updated with:
        shadow = decay * shadow + (1 - decay) * param

    Usage:
        >>> ema = EMA(model, decay=0.9998)
        >>> # During training:
        >>> ema.update()  # after optimizer.step()
        >>> # For validation:
        >>> ema.apply_shadow()
        >>> validate(model)
        >>> ema.restore()  # restore training weights
    """

    def __init__(self, model: nn.Module, decay: float = 0.9998):
        """
        Args:
            model: Model to track
            decay: EMA decay rate (0 = no memory, 1 = never update)
        """
        if not 0.0 <= decay <= 1.0:
            raise ValueError(f"decay must be in [0, 1], got {decay}")

        self.model = model
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}

        # Initialize shadow copies
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self) -> None:
        """Update EMA shadow parameters with current model values."""
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue

            if name not in self.shadow:
                # Handle dynamically added parameters
                self.shadow[name] = param.data.clone()
            else:
                self.shadow[name] = (
                    self.decay * self.shadow[name]
                    + (1.0 - self.decay) * param.data
                )

    def apply_shadow(self) -> None:
        """
        Replace model parameters with EMA shadow values.
        Call before validation. Must call restore() after.
        """
        self.backup = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name].clone()

    def restore(self) -> None:
        """Restore original model parameters from backup."""
        if not self.backup:
            warnings.warn(
                "EMA.restore() called but backup is empty. "
                "Did you call apply_shadow()?",
                UserWarning,
                stacklevel=2,
            )
            return

        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name].clone()

        self.backup = {}

    def state_dict(self) -> Dict[str, torch.Tensor]:
        """Return EMA shadow state for serialization."""
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Load EMA shadow state."""
        self.shadow = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in state_dict:
                self.shadow[name] = state_dict[name].clone()

    def __repr__(self) -> str:
        n_params = len(self.shadow)
        return f"EMA(decay={self.decay}, tracked_params={n_params})"
