"""Robust PyTorch state dict loading with automatic prefix handling."""

import warnings
from typing import Dict, Callable, List, Any

import torch
import torch.nn as nn


def strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Remove 'module.' prefix from state dict keys (DataParallel unwrap)."""
    return {
        k[7:] if k.startswith("module.") else k: v
        for k, v in state_dict.items()
    }


def add_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Add 'module.' prefix to state dict keys (DataParallel wrap)."""
    return {
        k if k.startswith("module.") else f"module.{k}": v
        for k, v in state_dict.items()
    }


def load_state_dict_robust(
    model: nn.Module,
    state_dict: Dict[str, torch.Tensor],
    strict: bool = True,
    verbose: bool = False,
) -> None:
    """
    Load state dict with automatic prefix correction.

    Tries strategies in order:
        1. Load as-is (strict=True)
        2. Strip "module." prefix (strict=True)
        3. Add "module." prefix (strict=True)
        4. Load as-is (strict=False) with warnings
        5. Strip prefix (strict=False) with warnings
        6. Add prefix (strict=False) with warnings

    Args:
        model: Target model
        state_dict: Source state dict
        strict: Whether to require exact key matching
        verbose: Print loading details

    Raises:
        RuntimeError: If all strategies fail
    """
    prefix_fns: List[Callable] = [
        lambda x: x,           # as-is
        strip_module_prefix,   # unwrap DataParallel
        add_module_prefix,     # wrap DataParallel
    ]

    # Phase 1: strict=True
    for fn in prefix_fns:
        try:
            model.load_state_dict(fn(state_dict), strict=True)
            if verbose:
                print(f"✅ Loaded with {fn.__name__}, strict=True")
            return
        except RuntimeError:
            pass

    if strict:
        # If user requested strict and it failed, don't fall back
        raise RuntimeError(
            "Could not load state dict with strict=True using any prefix strategy. "
            "Try strict=False to allow partial loading."
        )

    # Phase 2: strict=False with warnings
    for fn in prefix_fns:
        try:
            result = model.load_state_dict(fn(state_dict), strict=False)
            missing = getattr(result, "missing_keys", [])
            unexpected = getattr(result, "unexpected_keys", [])

            if missing or unexpected:
                warnings.warn(
                    f"Loaded with {fn.__name__}, strict=False:\n"
                    f"  Missing keys ({len(missing)}): {missing[:5]}{'...' if len(missing) > 5 else ''}\n"
                    f"  Unexpected keys ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}"
                )
            if verbose:
                print(f"⚠️ Loaded with {fn.__name__}, strict=False")
            return
        except RuntimeError:
            pass

    raise RuntimeError("Could not load state dict with any strategy.")


def extract_model_state(
    checkpoint: Dict[str, Any],
    key_priority: List[str] = ["model", "state_dict", "model_state_dict"],
) -> Dict[str, torch.Tensor]:
    """
    Extract model state dict from checkpoint with common key name variations.

    Args:
        checkpoint: Full checkpoint dict
        key_priority: Ordered list of keys to try

    Returns:
        State dict tensor mapping

    Raises:
        KeyError: If no recognized key found
    """
    for key in key_priority:
        if key in checkpoint:
            return checkpoint[key]
    raise KeyError(
        f"No model state found in checkpoint. Tried keys: {key_priority}. "
        f"Available keys: {list(checkpoint.keys())}"
    )


def merge_ema_into_state(
    model_state: Dict[str, torch.Tensor],
    ema_state: Dict[str, torch.Tensor],
    strict: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Merge EMA shadow weights into a model state dict.

    Args:
        model_state: Base model state dict
        ema_state: EMA shadow state dict
        strict: If True, require all EMA keys exist in model_state

    Returns:
        New state dict with EMA weights overlaid
    """
    merged = dict(model_state)
    missing = []

    for k, v in ema_state.items():
        if k in merged:
            merged[k] = v
        else:
            missing.append(k)

    if missing and strict:
        raise KeyError(f"EMA keys not in model state: {missing}")
    elif missing:
        warnings.warn(f"EMA keys skipped (not in model): {missing}")

    return merged
