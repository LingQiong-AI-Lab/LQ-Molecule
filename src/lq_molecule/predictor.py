# Copyright (c) 2026 LingQiong AI Lab. All rights reserved.
# Licensed under the LQ-molecule Non-Commercial Academic Research License (see LICENSE).
"""High-level Python SDK for LQ-molecule trajectory forecasting, state bridging, and force-field guided simulation."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

from .hub import resolve_physics_dir, resolve_repo_root
from .model.assembler import load_pretrained_model
from .sampler_schedules import prepare_static_features
from .guided_runtime import run_guided_rollout, run_interpolation_rollout, run_neural_rollout


def _move_features_to_device(features: dict[str, Any], device: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in features.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        elif isinstance(v, dict):
            out[k] = _move_features_to_device(v, device)
        else:
            out[k] = v
    return out


class LQMoleculePredictor:
    """End-to-end inference SDK for LQ-molecule across proteins, protein-ligand complexes, and RNA."""

    def __init__(self, model, config: dict[str, Any], device: str = "cuda:0") -> None:
        self.model = model
        self.config = config
        self.device = device
        self.repo_root = resolve_repo_root()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path | None = None,
        device: str = "cuda:0",
        deterministic: bool = True,
        verify_sha256: bool = True,
    ) -> LQMoleculePredictor:
        model, cfg = load_pretrained_model(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            device=device,
            deterministic=deterministic,
            verify_sha256=verify_sha256,
        )
        return cls(model=model, config=cfg, device=device)

    def _load_and_prepare_features(
        self,
        features_or_path: dict[str, Any] | str | Path,
    ) -> dict[str, Any]:
        if isinstance(features_or_path, (str, Path)):
            raw_pack = torch.load(Path(features_or_path), map_location="cpu", weights_only=True)
        else:
            raw_pack = copy.deepcopy(features_or_path)

        if isinstance(raw_pack, dict) and "features" in raw_pack:
            pack = raw_pack
            features = _move_features_to_device(raw_pack["features"], self.device)
        else:
            pack = {}
            features = _move_features_to_device(raw_pack, self.device)

        features.pop("core_cache_metadata", None)
        return prepare_static_features(self.model, pack, features)

    def predict_rollout(
        self,
        features_or_path: dict[str, Any] | str | Path,
        out_dir: str | Path,
        future_frames: int = 40,
        dt_ns: float = 1.0,
        direction: str = "forward",
        bundle_dir: str | Path | None = None,
        parameter_path: str | Path | None = None,
        repair_mapping_path: str | Path | None = None,
        anchor_npz_path: str | Path | None = None,
        physics_python: str | None = None,
        workers: int = 8,
        seed: int = 101,
        coldstart_mode: str = "micro_lag",
    ) -> dict[str, Any]:
        """Run multi-window trajectory rollout (force-field guided when bundle/parameters are provided, else pure neural)."""
        out_p = Path(out_dir).resolve()
        features = self._load_and_prepare_features(features_or_path)
        if bundle_dir is not None and direction == "forward":
            if parameter_path is None or repair_mapping_path is None:
                raise ValueError("Force-field guided rollout requires `bundle_dir`, `parameter_path`, and `repair_mapping_path`.")
            return run_guided_rollout(
                model=self.model,
                features=features,
                future_frames=int(future_frames),
                dt_ns=float(dt_ns),
                out_dir=out_p,
                bundle_dir=Path(bundle_dir),
                parameter_path=Path(parameter_path),
                repair_mapping_path=Path(repair_mapping_path),
                anchor_npz_path=Path(anchor_npz_path) if anchor_npz_path else None,
                release_root=self.repo_root,
                physics_python=physics_python,
                workers=int(workers),
                seed=int(seed),
                coldstart_mode=coldstart_mode,
            )
        return run_neural_rollout(
            model=self.model,
            features=features,
            future_frames=int(future_frames),
            dt_ns=float(dt_ns),
            out_dir=out_p,
            seed=int(seed),
            coldstart_mode=coldstart_mode,
            direction=direction,
        )

    def predict_interpolation(
        self,
        start_features_or_path: dict[str, Any] | str | Path,
        end_xyz: np.ndarray | torch.Tensor,
        out_dir: str | Path,
        dt_ns: float = 0.5,
        seed: int = 101,
        coldstart_mode: str = "micro_lag",
    ) -> dict[str, Any]:
        """Generate a 21-frame two-state transition pathway (`19` inner frames anchored at both endpoints)."""
        out_p = Path(out_dir).resolve()
        features = self._load_and_prepare_features(start_features_or_path)
        return run_interpolation_rollout(
            model=self.model,
            features=features,
            end_xyz=end_xyz,
            dt_ns=float(dt_ns),
            out_dir=out_p,
            seed=int(seed),
            coldstart_mode=coldstart_mode,
        )

    @staticmethod
    def load_guided_trajectory(trajectory_npz_path: str | Path) -> dict[str, Any]:
        """Validate a `trajectory_guided.npz` archive and return valid geometry indices & contiguous dynamics segments."""
        phys_dir = str(resolve_physics_dir().resolve())
        if phys_dir not in sys.path:
            sys.path.insert(0, phys_dir)
        from trajectory_scoring import load_trajectory

        return load_trajectory(Path(trajectory_npz_path).resolve())

