"""Atomic file I/O utilities with PID-scoped temp files."""

import os
import json
import csv
import pickle
import warnings
from pathlib import Path
from typing import Any, Callable, Optional, Union, Dict, List

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Core atomic save
# ---------------------------------------------------------------------------

def atomic_save(
    obj: Any,
    final_path: Union[str, Path],
    saver: Optional[Callable[[Any, Path], None]] = None,
    verbose: bool = False,
) -> bool:
    """
    Save object atomically using a PID-scoped temporary file.

    Pattern: write to "{final_path}.{pid}.tmp", then os.replace() to final.
    This ensures readers never see a partially-written file, even if
    the process crashes mid-write.

    Args:
        obj: Object to serialize
        final_path: Destination path
        saver: Custom save function(obj, path). Defaults to torch.save.
        verbose: Print success/failure messages

    Returns:
        True if save succeeded, False otherwise
    """
    final_path = Path(final_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)

    pid = os.getpid()
    tmp_path = final_path.with_suffix(f".{pid}.tmp")

    if saver is None:
        saver = torch.save

    try:
        saver(obj, tmp_path)
        # Atomic rename (POSIX: atomic; Windows: best-effort atomic)
        tmp_path.replace(final_path)
        if verbose:
            print(f"✅ Saved: {final_path}")
        return True
    except Exception as e:
        # Cleanup temp file on failure
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
        if verbose:
            print(f"⚠️ Save failed ({final_path.name}): {e}")
        return False


# ---------------------------------------------------------------------------
# Load helpers
# ---------------------------------------------------------------------------

def atomic_torch_load(
    path: Union[str, Path],
    map_location: str = "cpu",
    weights_only: bool = False,
) -> Any:
    """
    Load PyTorch checkpoint with graceful error handling.

    Args:
        path: Checkpoint path
        map_location: Device mapping
        weights_only: If True, only load tensors (safer, faster)

    Returns:
        Loaded checkpoint dict

    Raises:
        FileNotFoundError: If path doesn't exist
        RuntimeError: If file is corrupted
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        return torch.load(path, map_location=map_location, weights_only=weights_only)
    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint from {path}: {e}") from e


def safe_json_load(path: Union[str, Path]) -> Any:
    """Load JSON with existence check."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSON not found: {path}")
    with open(path, "r") as f:
        return json.load(f)


def safe_csv_load(path: Union[str, Path]) -> List[Dict]:
    """Load CSV as list of dicts."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Format-specific atomic savers
# ---------------------------------------------------------------------------

def safe_json_dump(
    obj: Any,
    path: Union[str, Path],
    indent: int = 2,
    default: Optional[Callable] = None,
    verbose: bool = False,
) -> bool:
    """Atomically save JSON with numpy/torch tensor serialization."""
    def _default(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().tolist()
        if isinstance(x, (np.integer, np.floating)):
            return x.item()
        if default is not None:
            return default(x)
        raise TypeError(f"Object of type {type(x).__name__} is not JSON serializable")

    return atomic_save(
        obj, path,
        saver=lambda o, p: json.dump(o, open(p, "w"), indent=indent, default=_default),
        verbose=verbose,
    )


def safe_csv_dump(
    rows: List[Dict[str, Any]],
    path: Union[str, Path],
    fieldnames: Optional[List[str]] = None,
    verbose: bool = False,
) -> bool:
    """Atomically save list of dicts as CSV."""
    if not rows:
        warnings.warn("save_csv_dump called with empty rows", UserWarning)
        return False

    if fieldnames is None:
        fieldnames = list(rows[0].keys())

    def _saver(data, p):
        with open(p, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)

    return atomic_save(rows, path, saver=_saver, verbose=verbose)


def safe_pickle_dump(
    obj: Any,
    path: Union[str, Path],
    protocol: int = pickle.HIGHEST_PROTOCOL,
    verbose: bool = False,
) -> bool:
    """Atomically save with pickle."""
    return atomic_save(
        obj, path,
        saver=lambda o, p: pickle.dump(o, open(p, "wb"), protocol=protocol),
        verbose=verbose,
    )


def safe_numpy_dump(
    arr: np.ndarray,
    path: Union[str, Path],
    verbose: bool = False,
) -> bool:
    """Atomically save numpy array."""
    return atomic_save(
        arr, path,
        saver=lambda a, p: np.save(p, a),
        verbose=verbose,
    )


# ---------------------------------------------------------------------------
# Batch operations
# ---------------------------------------------------------------------------

def copy_artifacts(
    src_dir: Union[str, Path],
    dst_dir: Union[str, Path],
    patterns: List[str] = ["*.pth", "*.ckpt", "*.json", "*.csv", "*.npy"],
    verbose: bool = False,
) -> List[Path]:
    """
    Copy matching files from src to dst, preserving directory structure.

    Returns:
        List of copied file paths
    """
    import shutil
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    copied = []

    for pattern in patterns:
        for src_file in src_dir.rglob(pattern):
            rel = src_file.relative_to(src_dir)
            dst_file = dst_dir / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
            copied.append(dst_file)
            if verbose:
                print(f"  📋 {rel} → {dst_file}")

    return copied
