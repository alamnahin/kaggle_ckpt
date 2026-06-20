"""Kaggle environment detection and path resolution."""

import os
import warnings
from pathlib import Path
from typing import Optional, Dict


# ---------------------------------------------------------------------------
# Environment detection
# ---------------------------------------------------------------------------

def is_kaggle() -> bool:
    """Detect if running inside a Kaggle notebook environment."""
    return os.environ.get("KAGGLE_KERNEL_RUN_TYPE") is not None


def is_kaggle_notebook() -> bool:
    """Detect if running in interactive Kaggle notebook (vs script)."""
    return os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Interactive"


def is_colab() -> bool:
    """Detect Google Colab environment."""
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def get_env_name() -> str:
    """Return current environment identifier."""
    if is_kaggle():
        return "kaggle"
    if is_colab():
        return "colab"
    return "local"


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

def get_kaggle_paths(
    input_subdir: Optional[str] = None,
    working_subdir: str = "experiments",
    temp_subdir: Optional[str] = None,
    create: bool = True,
) -> Dict[str, Path]:
    """
    Resolve Kaggle-standard paths with local fallback.

    Kaggle layout:
        input   → /kaggle/input/{input_subdir}
        working → /kaggle/working/{working_subdir}
        temp    → /kaggle/temp/{temp_subdir or working_subdir}

    Local fallback (when not on Kaggle):
        All under ./kaggle_local/{working_subdir}

    Args:
        input_subdir: Subdirectory under /kaggle/input (e.g., dataset name)
        working_subdir: Root for persistent outputs
        temp_subdir: Root for ephemeral checkpoints (defaults to working_subdir)
        create: Whether to mkdir parents automatically

    Returns:
        Dict with keys: "input", "working", "temp"
    """
    env = get_env_name()

    if env == "kaggle":
        base_input = Path("/kaggle/input")
        base_working = Path("/kaggle/working")
        base_temp = Path("/kaggle/temp")
    elif env == "colab":
        base_input = Path("/content/input")
        base_working = Path("/content/drive/MyDrive/kaggle_working") if Path("/content/drive").exists() else Path("/content/working")
        base_temp = Path("/content/temp")
    else:
        # Local development
        local_root = Path("./kaggle_local").resolve()
        base_input = local_root / "input"
        base_working = local_root / "working"
        base_temp = local_root / "temp"
        if create:
            base_input.mkdir(parents=True, exist_ok=True)

    paths = {
        "input": base_input / input_subdir if input_subdir else base_input,
        "working": base_working / working_subdir,
        "temp": base_temp / (temp_subdir or working_subdir),
    }

    if create:
        for p in paths.values():
            p.mkdir(parents=True, exist_ok=True)

    return paths


def get_paths(
    experiment_name: str,
    input_subdir: Optional[str] = None,
    working_subdir: str = "experiments",
    temp_subdir: Optional[str] = None,
    create: bool = True,
) -> Dict[str, Path]:
    """
    Higher-level path resolver that includes experiment-scoped directories.

    Returns:
        Dict with keys: "input", "working", "temp", "experiment_working", "experiment_temp"
    """
    base = get_kaggle_paths(
        input_subdir=input_subdir,
        working_subdir=working_subdir,
        temp_subdir=temp_subdir,
        create=create,
    )

    experiment_working = base["working"] / experiment_name
    experiment_temp = base["temp"] / experiment_name

    if create:
        for sub in ["model", "config", "logs", "metrics", "raw_outputs", "figures"]:
            (experiment_working / sub).mkdir(parents=True, exist_ok=True)

    return {
        **base,
        "experiment_working": experiment_working,
        "experiment_temp": experiment_temp,
    }


# ---------------------------------------------------------------------------
# Disk quota helpers
# ---------------------------------------------------------------------------

def get_disk_usage(path: Path) -> Dict[str, int]:
    """Return disk usage in bytes for a directory tree."""
    total = 0
    for entry in os.scandir(path):
        if entry.is_file():
            total += entry.stat().st_size
        elif entry.is_dir():
            total += get_disk_usage(Path(entry.path))["total_bytes"]
    return {"total_bytes": total}


def format_bytes(n: int) -> str:
    """Human-readable byte string."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(n) < 1024.0:
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def check_disk_quota(path: Path, warn_threshold_gb: float = 15.0) -> None:
    """Warn if directory approaches Kaggle's ~20GB working limit."""
    usage = get_disk_usage(path)["total_bytes"]
    gb = usage / (1024 ** 3)
    if gb > warn_threshold_gb:
        warnings.warn(
            f"Disk usage high: {gb:.1f} GB in {path}. "
            f"Kaggle working directory limit is ~20 GB. "
            f"Consider enabling retention policies or cleaning old checkpoints.",
            ResourceWarning,
            stacklevel=2,
        )
