"""Environment helpers: reproducible seeds, device selection, run-mode handling."""
from __future__ import annotations

import os
import platform
import random
import sys
import time
from contextlib import contextmanager
from typing import Optional

import numpy as np

# Run modes used across all programs:
#   smoke  - a few seconds per section; only proves the code path runs.
#   demo   - the configuration actually executed for the reported results.
#   full   - larger / longer configuration for a full-scale experiment.
VALID_MODES = ("smoke", "demo", "full")


def get_run_mode(default: str = "demo") -> str:
    mode = os.environ.get("DL_RUN_MODE", default).strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(f"DL_RUN_MODE must be one of {VALID_MODES}, got {mode!r}")
    return mode


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and (if available) PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


def get_device(verbose: bool = True):
    """Return CUDA device when available, otherwise CPU (CPU fallback)."""
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        name = torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor() or "CPU"
        print(f"Using device: {dev} ({name})")
    return dev


def print_environment() -> None:
    """Print the software / hardware environment used for an experiment run."""
    print(f"Python      : {sys.version.split()[0]} ({platform.system()} {platform.release()})")
    print(f"NumPy       : {np.__version__}")
    try:
        import torch
        print(f"PyTorch     : {torch.__version__}  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU         : {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("PyTorch     : not installed")
    print(f"Run mode    : {get_run_mode()}")


def project_root() -> str:
    """Absolute path of the repository root (directory that contains 'shared')."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data_dir() -> str:
    """Cache directory for downloaded datasets: $DL_DATA_DIR if set, else <repo>/data (git-ignored)."""
    d = os.environ.get("DL_DATA_DIR") or os.path.join(project_root(), "data")
    os.makedirs(d, exist_ok=True)
    return d


@contextmanager
def timer(label: str = "", store: Optional[dict] = None):
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    if store is not None:
        store[label] = elapsed
    print(f"[time] {label}: {elapsed:.2f} s")
