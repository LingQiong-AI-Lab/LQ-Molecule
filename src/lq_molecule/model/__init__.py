# Copyright (c) 2026 LingQiong AI Lab. All rights reserved.
# Licensed under the LQ-molecule Non-Commercial Academic Research License (see LICENSE).
"""LQ-molecule all-atom biomolecular dynamics model components."""
from __future__ import annotations

from .assembler import (
    _ensure_vendor_path,
    load_pretrained_model,
    load_unified_model,
    resolve_release_root,
)

_ensure_vendor_path(resolve_release_root() / "assets/ccd")

from .core import ObservedBatch, TargetSpec, UnifiedWorldModel, target_from_features
from .fast_slow_memory import (
    MICRO_LAGS_NS,
    FastSlowHorizonGate,
    apply_micro_lag_coldstart,
    build_fast_slow_history_tensors,
    compute_fast_slow_lags,
    install_fast_slow_rollout_hook,
)

LQMoleculeModel = UnifiedWorldModel

__all__ = [
    "FastSlowHorizonGate",
    "LQMoleculeModel",
    "MICRO_LAGS_NS",
    "ObservedBatch",
    "TargetSpec",
    "UnifiedWorldModel",
    "apply_micro_lag_coldstart",
    "build_fast_slow_history_tensors",
    "compute_fast_slow_lags",
    "install_fast_slow_rollout_hook",
    "load_pretrained_model",
    "load_unified_model",
    "resolve_release_root",
    "target_from_features",
]
