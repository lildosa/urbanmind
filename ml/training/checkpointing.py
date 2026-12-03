"""Resumable checkpoint serialization, RNG state capture, and git provenance."""

from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def get_git_commit_hash(repo_root: Path | None = None) -> str:
    """Return the current git commit SHA if available, else 'unknown'."""
    git_exe = shutil.which("git")
    if git_exe is None:
        return "unknown"
    try:
        result = subprocess.run(  # noqa: S603
            [git_exe, "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def capture_rng_states() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    states: dict[str, Any] = {
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["cuda_rng"] = torch.cuda.get_rng_state_all()
    return states


def restore_rng_states(states: dict[str, Any]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and CUDA RNG states from checkpoint."""
    if "python_rng" in states:
        random.setstate(states["python_rng"])
    if "numpy_rng" in states:
        np.random.set_state(states["numpy_rng"])
    if "torch_rng" in states:
        torch.set_rng_state(states["torch_rng"])
    if "cuda_rng" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda_rng"])


def save_last_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_val_f1: float,
    best_threshold: float,
    epochs_without_improvement: int,
    config_dict: dict[str, Any],
    git_commit: str,
) -> None:
    """Save complete resumable training state to last.pt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict(),
        "best_val_f1": best_val_f1,
        "best_threshold": best_threshold,
        "epochs_without_improvement": epochs_without_improvement,
        "rng_states": capture_rng_states(),
        "config": config_dict,
        "git_commit": git_commit,
    }
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def save_best_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    epoch: int,
    best_val_f1: float,
    best_threshold: float,
    config_dict: dict[str, Any],
    git_commit: str,
) -> None:
    """Save best model weights and validation threshold to best.pt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "best_val_f1": best_val_f1,
        "best_threshold": best_threshold,
        "config": config_dict,
        "git_commit": git_commit,
    }
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def load_last_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load resumable checkpoint state from last.pt."""
    return torch.load(path, map_location=map_location, weights_only=False)
