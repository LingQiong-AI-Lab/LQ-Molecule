# Copyright (c) 2026 LingQiong AI Lab. All rights reserved.
# Licensed under the LQ-molecule Non-Commercial Academic Research License (see LICENSE).
"""LQ-molecule: All-Atom Biomolecular Dynamics, State Bridging, and Force-Field Guided Inference."""
from __future__ import annotations

from typing import TYPE_CHECKING

from .hub import DEFAULT_HF_REPO_ID, resolve_physics_dir, resolve_pretrained_dir, resolve_repo_root, resolve_weights_and_ccd

__version__ = "1.0.0"

if TYPE_CHECKING:
    from .model import (
        LQMoleculeModel,
        UnifiedWorldModel,
        apply_micro_lag_coldstart,
        install_fast_slow_rollout_hook,
        load_pretrained_model,
        load_unified_model,
    )
    from .predictor import LQMoleculePredictor


def load_guided_trajectory(trajectory_npz_path):
    """Validate a `trajectory_guided.npz` archive using `trajectory_scoring.load_trajectory` (NumPy-only, no GPU/PyTorch required)."""
    import sys
    from pathlib import Path

    phys_dir = str(resolve_physics_dir().resolve())
    if phys_dir not in sys.path:
        sys.path.insert(0, phys_dir)
    from trajectory_scoring import load_trajectory

    return load_trajectory(Path(trajectory_npz_path).resolve())



def __getattr__(name: str):
    if name == "LQMoleculePredictor":
        from .predictor import LQMoleculePredictor

        return LQMoleculePredictor
    if name in {
        "LQMoleculeModel",
        "UnifiedWorldModel",
        "apply_micro_lag_coldstart",
        "install_fast_slow_rollout_hook",
        "load_pretrained_model",
        "load_unified_model",
    }:
        from . import model as _m

        return getattr(_m, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_HF_REPO_ID",
    "LQMoleculePredictor",
    "LQMoleculeModel",
    "UnifiedWorldModel",
    "apply_micro_lag_coldstart",
    "install_fast_slow_rollout_hook",
    "load_pretrained_model",
    "load_unified_model",
    "load_guided_trajectory",
    "resolve_pretrained_dir",
    "resolve_weights_and_ccd",
]
